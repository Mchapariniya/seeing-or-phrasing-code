#!/usr/bin/env python3
"""Puts the worked example back into the prompt of the cue parser.

The prompt of the cue parser (pipeline/si_moments/parse_cues.py, also read by parse_gen_cues.py) holds three worked examples. One of them is an
observer's note of the dataset, word for word. The dataset's content is not part of this folder, so the file ships with a marker in its place.
This script takes the note from the moment table that step 2 builds from your download (part `moments`), writes it where the marker stands, and
accepts the result only if the SHA-256 of the file equals that of the file the paper's runs used (pins/restored_files.tsv). The parser must not
run with the marker in its prompt: step 2 calls this script before the cue parse, and steps 4 to 6 refuse the parser's rows until it has run.

    python steps/restore_note.py            # restores; exit 0 if the file is (now) the paper's, 3 if the moment table is not there yet
    python steps/restore_note.py --status   # says whether the file is restored and changes nothing
New for the release (not part of the runs of the paper)."""
import csv, hashlib, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("SI_ROOT") or REPO)
MARK = "restored from the dataset by steps/restore_note.py"


def restored(rel: str, want: str) -> bool:
    return hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == want


def main() -> int:
    rc = 0
    for r in csv.DictReader(open(REPO / "pins/restored_files.tsv"), delimiter="\t"):
        f = REPO / r["file"]
        if restored(r["file"], r["sha256_restored"]):
            print(f"{r['file']}: restored (the file of the paper's runs, by checksum)"); continue
        if "--status" in sys.argv:
            print(f"{r['file']}: NOT restored (it holds the marker in place of the note of moment {r['moment']})"); rc = 3; continue
        table = ROOT / "pipeline/manifests/moment_table.parquet"
        if not table.exists():
            print(f"{r['file']}: cannot restore yet: {table} is missing. Run the part `moments` of step 2 (after step 1) in this work root first.", file=sys.stderr); rc = 3; continue
        import pandas as pd
        m = pd.read_parquet(table, columns=["event_id", r["field"]]); m = m[m.event_id == r["moment"]]
        notes = [str(x) for v in m[r["field"]].tolist() for x in (list(v) if not isinstance(v, str) else [v])]
        txt = f.read_text(); i, j = txt.find(r["marker_start"]), txt.find(MARK)
        if i < 0 or j < 0:
            print(f"{r['file']}: neither the paper's file nor the shipped file with the marker; it was changed. Take it again from the release.", file=sys.stderr); rc = 1; continue
        j = txt.index(">", j) + 1
        for n in notes:
            for cand in dict.fromkeys((n, n.strip(), n.strip().rstrip("."), " ".join(n.split()), " ".join(n.split()).rstrip("."))):
                new = txt[:i] + cand + txt[j:]
                if hashlib.sha256(new.encode()).hexdigest() == r["sha256_restored"]:
                    f.write_text(new); print(f"{r['file']}: note of moment {r['moment']} restored; the file is now the one the paper's runs used (checksum equal)"); break
            else: continue
            break
        else:
            print(f"{r['file']}: the note of moment {r['moment']} in your moment table does not give the paper's file (checksum differs). The dataset's annotation of this "
                  "moment may have changed; the cue parse would then not use the paper's prompt.", file=sys.stderr); rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
