#!/usr/bin/env python3
"""Driver for steps 4 (training), 5 (inference) and 6 (scoring): runs the commands of REGISTRY.csv, which are the commands of the paper's runs
as the scheduler recorded them. Nothing is derived or rebuilt here: a row is run as it stands.

  python steps/run_registry.py --kind training [--experiment 1] [--run r1g_rot0] [--id R005,R006] [--model videollama2|gemma] --list
  python steps/run_registry.py --kind training --experiment 1 --submit        # sbatch, one job per row (needs a scheduler; edit jobs/*.sbatch for your site)
  python steps/run_registry.py --kind inference --run r1g_rot0_eval --local   # run the wrapper as a shell script on this machine, one row after the other

--list prints the selected rows with their commands and measured GPU hours and runs nothing (the default).
--short runs a short version of each selected row on a handful of moments, with the options that the paper's own test runs used
        (SHORT below); outputs get the suffix _short or _smoke, so that nothing of a full run is overwritten. A short scoring run reads the
        answers of a full inference run if they exist and otherwise those of the short inference run of the same name.
Rows whose command was not logged (CPU scripts run by hand) are listed with the command that was confirmed by a re-run, where one exists.

What this driver changes in a recorded command, and nothing else: `--parsable` and `--dependency=...` are dropped (they chained the jobs of one
submission by job numbers of the author's cluster), the wrapper is addressed as jobs/<name>, and a folder of extra packages named in PYTHONPATH (env_vl3_extra) is addressed under SI_ENVS. Chain your own jobs with --after. New for the release (a thin driver; not part of the runs of the paper)."""
from __future__ import annotations
import argparse, csv, os, re, shlex, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("SI_ROOT") or REPO)
KINDS = {"training": ["training"], "inference": ["inference"], "scoring": ["cue parse of the answers", "text reader", "judge (events, judge scores)", "scoring", "analysis"], "data": ["data preparation"]}
# options of the short test runs of the paper (smoke runs in the scheduler record): script -> (extra options, option that names the output)
SHORT = {"train_vl2.py": ("--limit 64 --epochs 1 --bs 2 --accum 2", "--tag"), "train_gemma.py": ("--limit 64 --epochs 1", "--tag"), "eval_vl2.py": ("--limit 30", "--out-tag"),
         "eval_gemma.py": ("--limit 8", "--out-tag"), "gen_bench.py": ("--limit 8", None), "parse_gen_cues.py": ("--limit 20", None), "judge_vl2.py": ("--limit 24", None),
         "gap_closure_vl2.py": ("--limit 20", None), "letter_start_gemma.py": ("--limit 8", None), "state_match_nli.py": ("--limit 24 --boot 200", None)}


def command(row: dict, short: bool) -> list[str] | None:
    c = row["command"].strip()
    if not c.startswith("sbatch"):
        return None
    a = [x for x in shlex.split(c)[1:] if x != "--parsable" and not x.startswith("--dependency")]
    i = next(k for k, x in enumerate(a) if x.endswith(".sbatch"))
    a[i] = "jobs/" + Path(a[i]).name
    # the author's jobs started in the project folder, where the overlays of extra packages (env_vl3_extra, ...) lie; here they are under SI_ENVS
    envs = os.environ.get("SI_ENVS") or str(ROOT / "envs")
    a = [re.sub(r"PYTHONPATH=(env_[A-Za-z0-9_]+)", lambda m: f"PYTHONPATH={envs}/{m.group(1)}", x) if x.startswith("--export=") else x for x in a]
    if short:
        script = next((x for x in a[i + 1:] if x.endswith(".py")), None)
        if script not in SHORT:
            return None
        extra, name = SHORT[script]
        if name and name in a:
            a[a.index(name) + 1] += "_short"
        row_bs = a[a.index("--bs") + 1] if "--bs" in a else None
        a += extra.split()
        if row_bs == "1" and "--bs" in extra:      # a run recorded with batch size 1 (two visual streams) keeps it: the short options must not need more memory than the run
            k = len(a) - 1 - a[::-1].index("--bs"); a[k + 1] = "1"
        # a short run works on the outputs of other short runs where the full ones do not exist: the answers of a short inference run
        # (<tag>_short) for the scoring scripts, and the adapter of a short training run (<name>_short) for inference
        res, mod = ROOT / "pipeline/results/vl2", ROOT / "models/facedyn"
        if "--tags" in a:
            k = a.index("--tags") + 1
            tags = [t + "_short" if not (res / t / "gen.csv").exists() and (res / (t + "_short") / "gen.csv").exists() else t for t in a[k].split(",")]
            have = [t for t in tags if (res / t / "gen.csv").exists()]      # a recorded row can name several runs: the short version takes those that exist here
            if not have: return []
            a[k] = ",".join(have)
        if "--adapter" in a:
            k = a.index("--adapter") + 1
            if a[k] != "none" and not (mod / a[k]).exists():      # a recorded row names the adapter of an epoch (<name>_ep2); a short training run writes <name>_short
                for cand in (a[k] + "_short", re.sub(r"_ep\d+$", "", a[k]) + "_short"):
                    if (mod / cand).exists(): a[k] = cand; break
        a = [x for x in a if not x.startswith("--time=")]; a.insert(0, "--time=00:40:00")      # a short run needs minutes; a short limit helps the scheduler
    return a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=list(KINDS))
    ap.add_argument("--experiment", help="number 1 to 7, or a word of the experiment name (selection, diagnostic, parts)")
    ap.add_argument("--run", help="name of a run (substring of the column `run`)")
    ap.add_argument("--id", help="registry ids, separated by commas (R013,R228): exactly these rows")
    ap.add_argument("--model", choices=["videollama2", "gemma"])
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--after", help="with --submit: job ids, separated by colons; every job is submitted with --dependency=afterany:<ids> (for example the inference jobs before their scoring)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", "--dry-run", dest="list", action="store_true")
    g.add_argument("--submit", action="store_true")
    g.add_argument("--local", action="store_true")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(REPO / "REGISTRY.csv")) if r["kind"] in KINDS[a.kind]]
    if a.experiment:
        rows = [r for r in rows if re.search(rf"(^|; ){re.escape(a.experiment)} " if a.experiment.isdigit() else re.escape(a.experiment), r["experiment"])]
    if a.run:
        rows = [r for r in rows if a.run in r["run"]]
    if a.id:
        rows = [r for r in rows if r["id"] in a.id.split(",")]
    if a.model:
        rows = [r for r in rows if ("Gemma" in r["base_model"]) == (a.model == "gemma") and ("Gemma" in r["base_model"] or "VideoLLaMA2" in r["base_model"])]
    if (a.submit or a.local) and ROOT.resolve() == REPO.resolve():
        print("refused: SI_ROOT is not set, so the runs would write into the release folder itself, beside the author's result files.\n"
              "Make a work root (bash steps/new_root.sh <folder> [--share-data <prepared root>]), then  export SI_ROOT=<folder>; source env.sh\n"
              "in the shell that submits. On a cluster with a login node these lines belong into the command that runs there.", file=sys.stderr)
        return 2
    tot = sum(float(r["gpu_hours"] or 0) for r in rows)
    print(f"{len(rows)} rows selected; GPU hours of the paper's runs: {tot:.1f}" + (" (short versions take minutes each)" if a.short else ""))
    bad = 0
    for r in rows:
        cmd = command(r, a.short)
        head = f"{r['id']}  {r['experiment']} | {r['kind']} | {r['run'][:70]} | {r.get('base_model') or '-'} | paper's run: {r['gpu'] or 'no GPU'} {r['elapsed']}"
        if cmd == []:
            print(head + "\n      no answers of these runs in this work root (run the inference first, full or with --short)"); continue
        if cmd is None:
            print(head + "\n      " + ("no short version" if a.short and r["command"].startswith("sbatch") else f"not a scheduler command ({r['command_source']}): {r['command'] or 'see notes: ' + r['notes'][:160]}"))
            continue
        print(head + "\n      sbatch " + " ".join(shlex.quote(x) for x in cmd))
        if (a.submit or a.local) and any(x in ("parse_cues.py", "parse_gen_cues.py") for x in cmd) and "restored from the dataset by steps/restore_note.py" in (REPO / "pipeline/si_moments/parse_cues.py").read_text():
            # the prompt of the cue parser ships with a marker in place of its example from the dataset: restore it first (needs the moment table of step 2)
            if subprocess.run([sys.executable, str(REPO / "steps/restore_note.py")], env={**os.environ, "SI_ROOT": str(ROOT)}).returncode != 0:
                print("      refused: the cue parser's prompt is not restored (python steps/restore_note.py)", file=sys.stderr); bad += 1; continue
        if a.submit:
            bad += subprocess.run(["sbatch"] + (["--dependency=afterany:" + a.after] if a.after else []) + cmd, cwd=ROOT).returncode != 0
        elif a.local:
            i = next(k for k, x in enumerate(cmd) if x.endswith(".sbatch"))
            bad += subprocess.run(["bash"] + cmd[i:], cwd=ROOT).returncode != 0
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
