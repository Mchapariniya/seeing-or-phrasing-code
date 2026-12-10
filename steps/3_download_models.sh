#!/usr/bin/env bash
# Step 3: download every model that a result of the paper depends on, at the pinned revision, into the Hugging Face cache; set up the third-party code.
#
# STATUS: NEW CODE, NOT YET RUN. The project never ran this script: the models were downloaded by hand over several weeks (2026-10-30 to 2026-11-25) with
# huggingface_hub.snapshot_download (jobs 25_download_ming.sbatch, 26_download_hf.sbatch) and never with a revision argument; the revision pinned here is the snapshot that was
# on disk when the results were made (pins/models.tsv). It was only run with --dry-run and --expected-from-pins (no download) so far.
#
#   bash steps/3_download_models.sh [--dry-run] [--check [--quick]] [--only <part>[,<part>...]]
#
# --only   a part is `third_party`, `models`, or any text that occurs in the role or the repository id of pins/models.tsv, e.g.
#          --only gemma   --only "second judge"   --only Qwen/Qwen2.5-7B-Instruct   --only third_party. Default: all models, then third_party.
# --dry-run  print the repositories, sizes, which of them need terms to be accepted on the hub (pins/models.tsv, column hub_requires_accepting_terms), what is
#          already complete in the cache, the disk space and time needed; download nothing, clone nothing.
# --check  (this is the check mode) verify the cache against pins/model_files.sha256 (sha256 of every file; reads all selected files: hours for all models),
#          with --quick only that every file exists and the total size of each snapshot is that of pins/models.tsv. Writes manifests_out/3_download_models.json and
#          compares it with expected/3_download_models.json (the author's cache). Exit code 1 if anything differs.
# Resumable: snapshot_download skips complete files and continues partial ones; a part that is complete is not downloaded again.
# After a download the cache's refs/main of the model is set to the pinned revision, because the scripts load the models by name, offline.
# OmniHead: the paper's runs used a version of the OmniHead code, from its authors' own repository, that had not been published. That version is not public and is
#          not part of this release; how it was used is described in pins/omnihead.md. By default this step fetches nothing of OmniHead.
#          --omnihead-public fetches the version that the OmniHead authors have published (github.com/idiap/omnihead, commit b7050e53) and the public weights.
#          That is ANOTHER VERSION of the code, and NOTHING OF THE PAPER WAS RUN WITH IT; the weights are identical, by checksum, to the files the paper used.
# Needs: network access to huggingface.co, github.com, dl.fbaipublicfiles.com (not in --check); git, patch, sha256sum, curl; the shared environment of step 0
# (huggingface_hub). A hub token, if a repository asks for one, goes in the variable HF_TOKEN (never in a file). Variables: SI_ROOT, SI_ENVS, HF_HOME (default <SI_ROOT>/models/hf).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SI_REPO=$(cd "$HERE/.." && pwd)
if [ -f "$SI_REPO/env.sh" ]; then _args=("$@"); set --; . "$SI_REPO/env.sh" >/dev/null; set -- "${_args[@]+"${_args[@]}"}"; fi   # sourced without this script's arguments
: "${SI_ROOT:=$SI_REPO}"; : "${SI_ENVS:=$SI_ROOT}"; : "${HF_HOME:=$SI_ROOT/models/hf}"
export SI_REPO SI_ROOT SI_ENVS HF_HOME PYTHONNOUSERSITE=1
PY="$SI_ENVS/env/bin/python"; [ -x "$PY" ] || PY=$(command -v python3)
DRY=0; CHECK=0; QUICK=0; ONLY=""; FROMPINS=0; OH_PUBLIC=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;; --check) CHECK=1 ;; --quick) QUICK=1 ;; --expected-from-pins) FROMPINS=1 ;; --omnihead-public) OH_PUBLIC=1 ;;
    --only) shift; ONLY="$1" ;;
    -h|--help) sed -n 2,26p "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac; shift
done
WANT_TP=0; WANT_MODELS=0; MODELSEL=""
if [ -z "$ONLY" ]; then WANT_TP=1; WANT_MODELS=1
else IFS=',' read -ra TOK <<< "$ONLY"
  for t in "${TOK[@]}"; do case "$t" in third_party) WANT_TP=1 ;; models) WANT_MODELS=1; MODELSEL="" ;; *) WANT_MODELS=1; MODELSEL="${MODELSEL:+$MODELSEL,}$t" ;; esac; done
  # a selection made only of "models" tokens means all models; a selection of text tokens means just those
fi

# ---------------------------------------------------------------- third-party code: name | url | folder (below SI_ROOT) | commit | patch | how recorded
TP=(
"videollama2|https://github.com/DAMO-NLP-SG/VideoLLaMA2.git|code/videollama2_src/VideoLLaMA2-main|c0bb03abf6b8a6b9a8dccac006fb4db5d4d9e414|videollama2_encoder.patch|COMMIT NOT RECORDED when the code was downloaded (no .git, no note); identified on 2026-12-08 because the author's copy is identical, file by file, to this commit apart from the patched file"
"facexformer|https://github.com/Kartik-3004/facexformer.git|code/facexformer_src/repo|10fe8291f8a64e2ca1daf938e3e0007bd860303b||recorded: git HEAD of the author's clone (reference only: no script imports it)"
"omnihead|https://github.com/idiap/omnihead.git|omnihead|b7050e53d5939936b718fce4afa58b305c1ab6a8||ONLY WITH --omnihead-public: the version published by the OmniHead authors, which is NOT the version of the paper's runs (that version is not public; pins/omnihead.md)"
"omnivore|https://github.com/facebookresearch/omnivore.git|models/torch_home/hub/facebookresearch_omnivore_main|1d55abdc8dfc7bd5cbf69316841ab804d0acf1ca||recorded: git HEAD of the folder that torch.hub made; the code that torch.hub fetches by the name facebookresearch/omnivore is the default branch, not this commit"
"seamless_interaction|https://github.com/facebookresearch/seamless_interaction.git|code/seamless_interaction|b61b0324461f05221659cc38a1130f854fdd2855||COMMIT NOT RECORDED in the author's copy (no .git); the commit is named by the earlier export and was confirmed on 2026-12-08: every file of the author's copy is identical to this commit (the copy holds a subset). Only the csv files of assets/ are used"
)
# weights and assets whose sha256 is the one of the files the paper used: relative path below SI_ROOT | sha256 | where they come from
CK=(
"omnihead/checkpoints/omnihead_finetuned.pt|5fb01ca71bb3940ec8dded1434052f5e6df1fb23b4b31c0226116c25504438a2"
"omnihead/checkpoints/models_head_tracks/yolo11m_merged.torchscript|2dea3a8c2bab4084d09cb3a475b89f8345a5d2ae310bdc855e597db2f7900b1f"
"omnihead/checkpoints/models_head_tracks/config/botsort_custom.yaml|47bd9f19c70920eb59b941734aa009c32ff4f395c41d64b1ce57c394891b2ea8"
"code/videollama2_src/VideoLLaMA2-main/videollama2/model/encoder.py|d91de48662ad22dd182ac3f66b783249fca04b5d89aa6905945b486d221785ea"
"models/torch_home/hub/checkpoints/swinT_checkpoint.torch|e1c8100ea9aa2d9b1a816d6edc92d59d9b9ee4c9a5f656bc2bc0dde2846794d4"
"code/seamless_interaction/assets/filelist.csv|e8ecdfd690286502193489b638208b70d1834dc3e25e2145050618e14dd568dc"
"code/seamless_interaction/assets/interactions.csv|af692f173b346fb3c0985ecce64eb0f6602d7958d3fdd9139bc0a65971485318"
"code/seamless_interaction/assets/relationships.csv|aa5b272864a55cbddb51da1e5b5467c2f1353fdf897fed78ef7e6684310a6841"
"code/seamless_interaction/assets/participants.csv|99c418c97e768092e128b96978bf8656b1e599c1c4950cd93b12744d8b11a38d" )
# OmniHead weights and tracker files: path below SI_ROOT | public source at a fixed revision (found on 2026-12-08: the hub files have the checksums of the author's files)
OHW=(
"omnihead/checkpoints/omnihead_finetuned.pt|https://huggingface.co/Idiap/OmniHead/resolve/b8d3d6868148ffdba3a41c44210dd124ca5ba953/omnihead_finetuned.pt"
"omnihead/checkpoints/models_head_tracks/yolo11m_merged.torchscript|https://huggingface.co/Idiap/HeadTracking/resolve/d30913475b327cb6f08165ce070213730eedcf55/yolo11m_merged.torchscript"
"omnihead/checkpoints/models_head_tracks/config/botsort_custom.yaml|https://huggingface.co/Idiap/HeadTracking/resolve/d30913475b327cb6f08165ce070213730eedcf55/config/botsort_custom.yaml" )
# the version of the paper's runs, for the record (expected manifest): not public
OH_PAPER_COMMIT="7def0774619ea5b062f5ca6d76fc9e9dcb81063f"; export OH_PAPER_COMMIT
OMNIVORE_URL="https://dl.fbaipublicfiles.com/omnivore/models/swinT_checkpoint.torch"   # from omnivore/models/omnivore_model.py of the Omnivore commit above

# ---------------------------------------------------------------- the helper for the models (reads pins/models.tsv and pins/model_files.sha256)
pym() {  # pym <mode> <selection> [<spec file>]
"$PY" - "$@" <<'PY'
import os, sys, csv, json, hashlib, shutil, concurrent.futures as cf
mode, sel = sys.argv[1], [s for s in sys.argv[2].split(",") if s]
spec_out = sys.argv[3] if len(sys.argv) > 3 else None
repo, hub = os.environ["SI_REPO"], os.path.join(os.environ["HF_HOME"], "hub")
rows = list(csv.DictReader(open(f"{repo}/pins/models.tsv"), delimiter="\t"))
pick = [r for r in rows if not sel or any(s.lower() in (r["repo_id"] + " " + r["role"]).lower() for s in sel)]
exp = {}
for l in open(f"{repo}/pins/model_files.sha256"):
    h, n = l.rstrip("\n").split("  ", 1); exp.setdefault(n.split("/")[0], []).append((h, n))
snap = lambda r: f"models--{r['repo_id'].replace('/', '--')}"
def present(r):
    fs = exp[snap(r)]; return sum(os.path.exists(os.path.join(hub, n)) for _, n in fs), len(fs)
def digest(pairs, prefix):  # sha256 of the "sha256  name-below-the-snapshot" lines sorted by name, joined by newlines, no final newline (the digest recorded for the author's snapshot)
    return hashlib.sha256("\n".join(f"{h}  {n[len(prefix):]}" for h, n in sorted(pairs, key=lambda p: p[1])).encode()).hexdigest()
def entry(r, pairs):
    return {"revision": r["revision"], "n_files": int(r["n_files"]), "size_bytes": int(r["size_bytes"]), "digest": digest(pairs, f"{snap(r)}/snapshots/{r['revision']}/")}
if mode == "plan":
    tot = need = 0; terms = []
    print(f"{'repository':<56}{'GB':>7}  {'terms on hub':<13} state in the cache (<HF_HOME>/hub)")
    for r in pick:
        a, b = present(r); gb = int(r["size_bytes"]) / 1e9; tot += gb
        st = "complete" if a == b else f"{a} of {b} files present"
        if a != b: need += gb
        print(f"{r['repo_id']:<56}{gb:7.1f}  {r['hub_requires_accepting_terms']:<13} {st}   [{r['role']}]")
        if r["hub_requires_accepting_terms"] != "no": terms.append(r["repo_id"])
    print(f"{len(pick)} repositories, {tot:.1f} GB in all (decimal GB); to download now: {need:.1f} GB; about {need * 1e3 / 100 / 3600:.1f} h at 100 MB/s (an assumption, not a measurement).")
    d = hub if os.path.isdir(hub) else os.path.dirname(hub.rstrip("/")) if os.path.isdir(os.path.dirname(hub.rstrip("/"))) else "."
    print(f"free disk space where the cache goes: {shutil.disk_usage(d).free / 1e9:.0f} GB")
    if terms: print("Terms to accept on the hub page BEFORE the download (yes, or 'not verified' = it could not be confirmed that none are asked): " + ", ".join(terms))
    print("If a repository asks for a login: set HF_TOKEN in the environment of the shell (not in a file).")
elif mode == "download":
    from huggingface_hub import snapshot_download
    os.environ["HF_HUB_OFFLINE"] = "0"; bad = 0
    def ref_main(r):
        # The scripts load every model by its name, without a revision, and offline: the cache then needs refs/main, which a download by commit does
        # not write. It is set to the pinned revision, as it was in the author's cache (never moved if it already names another revision).
        d = os.path.join(hub, snap(r), "refs"); f = os.path.join(d, "main")
        if os.path.exists(f):
            if open(f).read().strip() != r["revision"]: print(f"[{r['repo_id']}] WARNING: refs/main names {open(f).read().strip()}, not the pinned revision; left as it is", file=sys.stderr)
            return
        os.makedirs(d, exist_ok=True); open(f, "w").write(r["revision"])
    for r in pick:
        a, b = present(r)
        if a == b: print(f"[{r['repo_id']}] complete, skipped"); ref_main(r); continue
        kw = {"ignore_patterns": r["ignore_patterns"].split(",")} if r["ignore_patterns"] else {}
        try: print(f"[{r['repo_id']}] ->", snapshot_download(r["repo_id"], revision=r["revision"], max_workers=4, **kw)); ref_main(r)
        except Exception as e: bad += 1; print(f"[{r['repo_id']}] FAILED: {type(e).__name__}: {str(e)[:300]}", file=sys.stderr)
    sys.exit(1 if bad else 0)
elif mode in ("verify", "manifest"):
    full = mode == "verify" and os.environ.get("SI_QUICK") != "1"; spec = {}; bad = 0
    def sha256(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
        return h.hexdigest()
    for r in pick:
        pairs = exp[snap(r)]; miss = [n for _, n in pairs if not os.path.exists(os.path.join(hub, n))]; wrong = []
        if not miss and full:
            with cf.ThreadPoolExecutor(8) as ex: got = list(ex.map(lambda p: sha256(os.path.join(hub, p[1])), pairs))
            wrong = [n for (h, n), g in zip(pairs, got) if g != h]
        size = sum(os.path.getsize(os.path.join(hub, n)) for _, n in pairs if os.path.exists(os.path.join(hub, n)))
        okk = not miss and not wrong and size == int(r["size_bytes"]); bad += not okk
        print(f"{'OK  ' if okk else 'FAIL'} {r['repo_id']}: {len(pairs) - len(miss)} of {len(pairs)} files, {size} of {r['size_bytes']} bytes" + (", sha256 checked" if full and not miss else ", sha256 NOT checked") + (f"; missing: {miss[:3]}" if miss else "") + (f"; wrong sha256: {wrong[:3]}" if wrong else ""))
        spec["model:" + r["repo_id"]] = {"kind": "value", "value": entry(r, pairs) if (okk and (full or mode == "manifest")) else {"state": "not verified"}}
    if spec_out: json.dump(spec, open(spec_out, "w"))
    sys.exit(1 if bad and mode == "verify" else 0)
elif mode == "expected":   # the manifest of the author's cache, taken from the pins (no file is read)
    json.dump({"model:" + r["repo_id"]: {"kind": "value", "value": entry(r, exp[snap(r)])} for r in pick}, open(spec_out, "w"))
PY
}

# ---------------------------------------------------------------- third-party code
tp_field() { echo "$1" | cut -d'|' -f"$2"; }
tp_plan() {
  echo "Third-party code (cloned into SI_ROOT at the commit named; small, no weights except the OmniHead files and the Omnivore trunk):"
  for t in "${TP[@]}"; do printf '  %-20s %s @ %s\n    %s\n' "$(tp_field "$t" 1)" "$(tp_field "$t" 2)" "$(tp_field "$t" 4)" "$(tp_field "$t" 6)"; done
  echo "  OmniHead code: the version of the paper's runs is not public (pins/omnihead.md); nothing is fetched unless --omnihead-public is given (another version, see the header)."
  echo "  OmniHead weights and tracker files: from the public hub repositories Idiap/OmniHead and Idiap/HeadTracking at fixed revisions; their sha256 is checked afterwards"
  echo "    (only with --omnihead-public; the hub files have the checksums of the author's files; the tracker configuration gets one added line, pins/patches)."
  echo "  Omnivore trunk weights: $OMNIVORE_URL"
}
tp_run() {
  local rc=0 t name url dir commit patch how
  for t in "${TP[@]}"; do
    name=$(tp_field "$t" 1); url=$(tp_field "$t" 2); dir="$SI_ROOT/$(tp_field "$t" 3)"; commit=$(tp_field "$t" 4); patch=$(tp_field "$t" 5); how=$(tp_field "$t" 6)
    if [ "$name" = omnihead ] && [ "$OH_PUBLIC" != 1 ] && [ ! -d "$dir" ]; then echo "[omnihead] not fetched: the version of the paper's runs is not public (pins/omnihead.md); --omnihead-public fetches the published version"; continue; fi
    echo "[$name] $how"
    if [ -d "$dir/.git" ]; then git -C "$dir" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$dir" fetch --quiet origin || rc=1
    elif [ -d "$dir" ]; then echo "[$name] folder exists without .git: left as it is (the commit cannot be checked here)"
    else mkdir -p "$(dirname "$dir")"
      GIT_TERMINAL_PROMPT=0 git clone --quiet "$url" "$dir" || { echo "[$name] clone FAILED" >&2; rc=1; continue; }; fi
    [ -d "$dir/.git" ] && { git -C "$dir" -c advice.detachedHead=false checkout --quiet "$commit" || { echo "[$name] checkout FAILED" >&2; rc=1; }; }
    if [ -n "$patch" ] && [ -d "$dir" ]; then
      case "$name" in
        videollama2) f="$dir/videollama2/model/encoder.py"
          if grep -q "local patch 2026-11-16" "$f" 2>/dev/null; then echo "[$name] patch already applied"; else patch -s -o "$f.si_patched" "$f" < "$SI_REPO/pins/patches/$patch" && cat "$f.si_patched" > "$f" && rm -f "$f.si_patched" && echo "[$name] patch applied: $patch" || { echo "[$name] patch FAILED" >&2; rc=1; }; fi ;;
      esac
    fi
  done
  # OmniHead weights and tracker files (only into an existing checkout, so that a later clone does not find a folder in its way)
  if [ -d "$SI_ROOT/omnihead/src" ]; then
    for w in "${OHW[@]}"; do f="$SI_ROOT/${w%%|*}"; mkdir -p "$(dirname "$f")"
      [ -f "$f" ] || curl -fL --retry 3 -o "$f" "${w##*|}" || { echo "[omnihead] download FAILED: ${w%%|*}" >&2; rc=1; }; done
    f="$SI_ROOT/omnihead/checkpoints/models_head_tracks/config/botsort_custom.yaml"   # one line added in the author's copy (needed by ultralytics >= 8.3)
    if [ -f "$f" ] && ! grep -q "^model: auto" "$f"; then patch -s -o "$f.si_patched" "$f" < "$SI_REPO/pins/patches/botsort_custom_yaml.patch" && cat "$f.si_patched" > "$f" && rm -f "$f.si_patched" && echo "[omnihead] patch applied: botsort_custom_yaml.patch" || { echo "[omnihead] patch FAILED: botsort_custom_yaml.patch" >&2; rc=1; }; fi
  fi
  # Omnivore trunk weights (torch.hub fetches them by name when the code first runs; the compute nodes have no internet, so fetch here)
  d="$SI_ROOT/models/torch_home/hub/checkpoints"; mkdir -p "$d"
  [ -f "$d/swinT_checkpoint.torch" ] || curl -fL --retry 3 -C - -o "$d/swinT_checkpoint.torch" "$OMNIVORE_URL" || { echo "[omnivore] weights download FAILED" >&2; rc=1; }
  echo "Checksums of the files that the paper used (a difference means the file is not the one of the author's runs):"
  for c in "${CK[@]}"; do f="$SI_ROOT/${c%%|*}"; h="${c##*|}"
    if [ ! -d "$SI_ROOT/omnihead" ] && [ "${c#omnihead/}" != "$c" ]; then echo "  not fetched  ${c%%|*}"
    elif [ ! -f "$f" ]; then echo "  MISSING  ${c%%|*}"; rc=1
    elif [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$h" ]; then echo "  OK       ${c%%|*}"; else echo "  DIFFERENT ${c%%|*}"; rc=1; fi; done
  return $rc
}
tp_spec() {  # tp_spec <out.json> : the manifest entries of the third-party part (commit read from the clone; checksums of the files)
  "$PY" - "$1" <<'PY'
import os, sys, json, subprocess, hashlib
out = {}; root = os.environ["SI_ROOT"]
for t in os.environ["TP_LINES"].split("\n"):
    n, url, d, c, p, how = t.split("|"); path = os.path.join(root, d)
    try: head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    except Exception: head = None
    out["third_party:" + n] = {"kind": "value", "value": {"url": url, "commit": head if os.path.isdir(path) else None}}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else "missing"
ck = [c.split("|")[0] for c in os.environ["CK_LINES"].split("\n")]
out["third_party:files"] = {"kind": "value", "value": {c: sha(os.path.join(root, c)) for c in ck if not c.startswith("omnihead/")}}
out["third_party:omnihead_files"] = {"kind": "value", "value": {c: sha(os.path.join(root, c)) for c in ck if c.startswith("omnihead/")}}
json.dump(out, open(sys.argv[1], "w"))
PY
}
tp_expected() {  # the entries for the author's checkouts, from the constants of this script
  "$PY" - "$1" <<'PY'
import os, sys, json
out = {}
for t in os.environ["TP_LINES"].split("\n"):
    n, url, d, c, p, how = t.split("|")
    if n == "omnihead": url, c = "not public (a version from the OmniHead authors' own repository that had not been published; pins/omnihead.md)", os.environ["OH_PAPER_COMMIT"]
    out["third_party:" + n] = {"kind": "value", "value": {"url": url, "commit": c}}
ck = dict(c.split("|") for c in os.environ["CK_LINES"].split("\n"))
out["third_party:files"] = {"kind": "value", "value": {c: h for c, h in ck.items() if not c.startswith("omnihead/")}}
out["third_party:omnihead_files"] = {"kind": "value", "value": {c: h for c, h in ck.items() if c.startswith("omnihead/")}}
json.dump(out, open(sys.argv[1], "w"))
PY
}
export TP_LINES=$(printf '%s\n' "${TP[@]}"); export CK_LINES=$(printf '%s\n' "${CK[@]}")

# ---------------------------------------------------------------- run
if [ "$DRY" = 1 ]; then
  echo "Step 3 (dry run): nothing is downloaded or cloned. Cache: <HF_HOME>/hub"
  [ "$WANT_MODELS" = 1 ] && pym plan "$MODELSEL"
  [ "$WANT_TP" = 1 ] && tp_plan
  exit 0
fi
SPEC=$(mktemp) || exit 1; SPEC2=$(mktemp) || exit 1; rc=0
if [ "$FROMPINS" = 1 ]; then   # produce expected/3_download_models.json from the pins
  pym expected "" "$SPEC"; tp_expected "$SPEC2"
  "$PY" -c 'import json,sys; a=json.load(open(sys.argv[1])); a.update(json.load(open(sys.argv[2]))); json.dump(a, open(sys.argv[1],"w"))' "$SPEC" "$SPEC2"
  python3 "$HERE/manifest.py" write 3_download_models "$SPEC"; rm -f "$SPEC" "$SPEC2"; exit 0
fi
if [ "$CHECK" = 0 ]; then
  [ "$WANT_MODELS" = 1 ] && { pym download "$MODELSEL" || rc=1; }
  # Ming-Lite-Omni is run from a real folder (its code resolves sibling files through realpath, which points into the cache's blobs/): the copy
  # <SI_ROOT>/models/ming_lite_omni, made by materialize_ming.py as in the author's run (small files copied, weight files linked).
  if [ "$WANT_MODELS" = 1 ] && [ -d "$HF_HOME/hub/models--inclusionAI--Ming-Lite-Omni/snapshots" ] && [ ! -f "$SI_ROOT/models/ming_lite_omni/config.json" ]; then
    ( cd "$SI_REPO/pipeline/si_moments" && "$PY" materialize_ming.py ) || { echo "[Ming-Lite-Omni] working copy FAILED" >&2; rc=1; }
  fi
  [ "$WANT_TP" = 1 ] && { tp_run || rc=1; }
fi
echo '{}' > "$SPEC"; echo '{}' > "$SPEC2"
if [ "$WANT_MODELS" = 1 ]; then export SI_QUICK=$QUICK; if [ "$CHECK" = 1 ]; then pym verify "$MODELSEL" "$SPEC" || rc=1; else pym manifest "$MODELSEL" "$SPEC"; fi; fi
[ "$WANT_TP" = 1 ] && tp_spec "$SPEC2"
"$PY" -c 'import json,sys; a=json.load(open(sys.argv[1])); a.update(json.load(open(sys.argv[2]))); json.dump(a, open(sys.argv[1],"w"))' "$SPEC" "$SPEC2"
python3 "$HERE/manifest.py" write 3_download_models "$SPEC" || rc=1; rm -f "$SPEC" "$SPEC2"
if [ "$CHECK" = 1 ]; then
  "$PY" - "$SI_REPO" "$ONLY" "${SI_MANIFESTS:-$SI_ROOT/manifests_out}" <<'PY' || rc=1
import json, sys
repo, only, mdir = sys.argv[1], sys.argv[2], sys.argv[3]
a = json.load(open(f"{mdir}/3_download_models.json")); b = json.load(open(f"{repo}/expected/3_download_models.json"))
names = sorted(n for n in set(a) | set(b) if n in a or not only)   # with --only, compare what was written
skip = [n for n in names if "state" in ((a.get(n) or {}).get("value") or {})]   # quick check: sizes and file names were verified, not the checksums
bad = [n for n in names if n not in skip and a.get(n) != b.get(n)]
for n in skip: print(f"not compared (sha256 not checked): {n}")
for n in bad: print(f"DIFFERENT  {n}\n   here:     {json.dumps(a.get(n), sort_keys=True)}\n   expected: {json.dumps(b.get(n), sort_keys=True)}")
print(f"3_download_models: {len(names) - len(bad) - len(skip)} entries equal, {len(bad)} different, {len(skip)} not compared")
if any(n.startswith("third_party:omnihead") for n in bad): print("note: the OmniHead entries differ unless the version of the paper's runs is present; it is not public (pins/omnihead.md)")
sys.exit(1 if bad else 0)
PY
fi
exit $rc
