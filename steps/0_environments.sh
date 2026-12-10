#!/usr/bin/env bash
# Step 0: build the software environments from the lock files in envs/, one part per environment, and write/check the manifest.
#
# STATUS: NEW CODE, NOT YET RUN. The paper's environments were built by hand over weeks (conda create, then pip installs; see the headers of envs/*.lock.txt).
# This script is a thin layer that rebuilds them from the exact package lists: for each conda environment the conda packages (envs/<name>.conda.txt,
# conda list --explicit) and then the pip packages on top (envs/<name>.pip.txt); overlays and PyMuPDF from their own lists. It was only run with --dry-run and --manifest (read-only) so far.
#
#   bash steps/0_environments.sh [--dry-run] [--only <part>[,<part>...]] [--check] [--manifest]
#
# Parts (default: all, in this order):
#   env           shared environment (Python 3.12.16, torch 2.6.0+cu124): Qwen2.5 models, instruments, scoring, tables, figures
#   env_vl2       VideoLLaMA2 (Python 3.10.22, torch 2.2.0+cu121, transformers 4.40.0)
#   env_ming      Ming-Lite-Omni and (with env_vl3_extra) VideoLLaMA3 (Python 3.10.22, torch 2.1.2+cu121, transformers 4.45.0, flash-attn 2.3.6)
#   env_vl3_extra overlay of env_ming (4 packages, pip --target)
#   env_vllm      Gemma 4 31B and Nemotron 3.5 Super VL through vLLM (Python 3.12.16, torch 2.13.0, CUDA 13.0, transformers 5.19.0, vllm 0.32.0)
#   env_vllm_extra overlay of env_vllm (peft, accelerate; pip --target): Gemma 4 tuning and evaluation
#   omnihead      OmniHead pixi environment `cu124`, built by OmniHead's own project file in an OmniHead checkout (steps/3_download_models.sh --omnihead-public);
#                 needs pixi. NOT the environment of the paper's runs as locked: the author's had Python 3.10.14 and torch 2.5.1 (envs/omnihead_pixi_cu124.lock.txt
#                 lists its packages); OmniHead's project files of the version used for the paper are not public and not part of this release (pins/omnihead.md)
#   env_oh_extra  overlay of the OmniHead environment (pandas, pyarrow; pip --target)
#   env_tex       tectonic 0.17.0 (LaTeX engine for the manuscript)
#   pymupdf       PyMuPDF 2.2 (manuscript check), in a plain folder
# --dry-run   print what would be created, with the disk space, and exit; nothing is installed or written.
# --manifest  only write manifests_out/0_environments.json from the environments that exist (read-only on the environments).
# --check     write the manifest, then compare it with expected/0_environments.json (the environments of the author's runs); exit 1 if different.
# A part that is complete (stamp file with the checksum of its lock file) is skipped, so the step can be resumed.
# Needs: conda (or mamba) for env, env_vl2, env_ming, env_vllm, env_tex; pixi for omnihead; network access to PyPI, download.pytorch.org (torch builds),
# conda-forge and, for flash-attn, github.com. Variables: SI_ENVS (where the environments are made; default SI_ROOT), SI_CONDA (conda command),
# SI_PYMUPDF_DIR (default <release>/paper/_work/pymupdf, the place check_numbers.py expects it relative to its own folder).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SI_REPO=$(cd "$HERE/.." && pwd)
if [ -f "$SI_REPO/env.sh" ]; then _args=("$@"); set --; . "$SI_REPO/env.sh" >/dev/null; set -- "${_args[@]+"${_args[@]}"}"; fi   # sourced without this script's arguments
export SI_REPO; : "${SI_ROOT:=$SI_REPO}"; : "${SI_ENVS:=$SI_ROOT}"; export SI_ROOT SI_ENVS PYTHONNOUSERSITE=1
: "${SI_PYMUPDF_DIR:=$SI_REPO/paper/_work/pymupdf}"
LOCKS="$SI_REPO/envs"
ALL="env env_vl2 env_ming env_vl3_extra env_vllm env_vllm_extra omnihead env_oh_extra env_tex pymupdf"
DRY=0; CHECK=0; MANIFEST_ONLY=0; ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;; --check) CHECK=1 ;; --manifest) MANIFEST_ONLY=1 ;;
    --only) shift; ONLY="${1//,/ }" ;;
    -h|--help) sed -n 2,35p "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac; shift
done
PARTS="${ONLY:-$ALL}"
for p in $PARTS; do case " $ALL " in *" $p "*) ;; *) echo "unknown part: $p (parts: $ALL)" >&2; exit 2 ;; esac; done

# ---- what each part is: directory, lock file, number of packages, disk space of the author's environment (MB), how it is built
dir_of()  { case "$1" in omnihead) echo "$SI_ROOT/omnihead/.pixi/envs/cu124" ;; pymupdf) echo "$SI_PYMUPDF_DIR" ;; *) echo "$SI_ENVS/$1" ;; esac; }
lock_of() { case "$1" in omnihead) echo "$LOCKS/omnihead_pixi_cu124.lock.txt" ;; env|env_vl2|env_ming|env_vllm) echo "$LOCKS/$1.pip.txt" ;; *) echo "$LOCKS/$1.lock.txt" ;; esac; }
conda_of() { echo "$LOCKS/$1.conda.txt"; }      # the conda part of an environment: exact packages (conda list --explicit)
mb_of()   { case "$1" in env) echo 8300 ;; env_vl2) echo 6450 ;; env_ming) echo 5970 ;; env_vl3_extra) echo 140 ;; env_vllm) echo 8970 ;; env_vllm_extra) echo 10 ;;
                         omnihead) echo 7130 ;; env_oh_extra) echo 190 ;; env_tex) echo 250 ;; pymupdf) echo 120 ;; esac; }
recipe_of() { case "$1" in
  env)           echo "conda create --file envs/env.conda.txt (exact conda packages); pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 -r envs/env.pip.txt" ;;
  env_vl2)       echo "conda create --file envs/env_vl2.conda.txt; pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu121 -r envs/env_vl2.pip.txt" ;;
  env_ming)      echo "conda create --file envs/env_ming.conda.txt; pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu121 -r envs/env_ming.pip.txt; openai-whisper built from source without build isolation; flash-attn 2.3.6 from its release wheel" ;;
  env_vl3_extra) echo "pip install --no-deps --target env_vl3_extra -r envs/env_vl3_extra.lock.txt (with the python of env_ming)" ;;
  env_vllm)      echo "conda create --file envs/env_vllm.conda.txt; pip install --no-deps -r envs/env_vllm.pip.txt; links env_vllm/cuda_link/libcudart.so and libcuda.so" ;;
  env_vllm_extra) echo "pip install --no-deps --target env_vllm_extra -r envs/env_vllm_extra.lock.txt (with the python of env_vllm)" ;;
  omnihead)      echo "pixi install -e cu124 in <SI_ROOT>/omnihead, with the project file of that checkout (needs pixi and an OmniHead checkout; versions are resolved anew: compare with envs/omnihead_pixi_cu124.lock.txt)" ;;
  env_oh_extra)  echo "pip install --no-deps --target env_oh_extra -r envs/env_oh_extra.lock.txt (with a Python 3.10: the OmniHead environment, else env_ming)" ;;
  env_tex)       echo "conda create -c conda-forge tectonic=0.17.0" ;;
  pymupdf)       echo "pip install --no-deps --target <folder> -r envs/pymupdf.lock.txt (with the python of env)" ;; esac; }
npkg_of() { local l; l=$(lock_of "$1"); case "$1" in omnihead) echo "(resolved by pixi)" ;; env_tex) echo 1 ;; *) grep -cE '^[A-Za-z0-9]' "$l" ;; esac; }

conda_cmd() { if [ -n "${SI_CONDA:-}" ]; then echo "$SI_CONDA"; elif command -v conda >/dev/null 2>&1; then echo conda; elif command -v mamba >/dev/null 2>&1; then echo mamba; fi; }
lock_sha() { sha256sum "$1" | cut -d' ' -f1; }
stamp_ok() { [ -f "$(dir_of "$1")/.si_lock_sha256" ] && [ "$(cat "$(dir_of "$1")/.si_lock_sha256")" = "$(lock_sha "$(lock_of "$1")")" ]; }
stamp()    { lock_sha "$(lock_of "$1")" > "$(dir_of "$1")/.si_lock_sha256"; }

if [ "$DRY" = 1 ]; then
  echo "Step 0 (dry run): nothing is installed or written. Environments go to: <SI_ENVS> (OmniHead: <SI_ROOT>/omnihead/.pixi, PyMuPDF: <release>/paper/_work/pymupdf)"
  total=0
  printf '%-14s %-8s %-12s %s\n' part "disk(MB)" "packages" "state / how"
  for p in $PARTS; do
    d=$(dir_of "$p"); mb=$(mb_of "$p"); total=$((total + mb))
    if stamp_ok "$p" 2>/dev/null; then st="complete (stamp matches the lock file): would be skipped"
    elif [ -e "$d" ]; then st="exists, not stamped by this step: would be (re)checked and completed"
    else st="would be created"; fi
    printf '%-14s %-8s %-12s %s\n' "$p" "$mb" "$(npkg_of "$p")" "$st"
    printf '%-14s %s\n' "" "-> $(recipe_of "$p")"
  done
  echo "Total disk space of the environments (measured on the author's environments): about $(awk -v m=$total 'BEGIN{printf "%.1f", m/1000}') GB, plus the pip and conda download caches (about the same again, can be cleaned afterwards)."
  c=$(conda_cmd); echo "conda: ${c:-NOT FOUND (needed for env, env_vl2, env_ming, env_vllm, env_tex)}; pixi: $(command -v pixi >/dev/null 2>&1 && echo found || echo 'NOT FOUND (needed for omnihead)')"
  exit 0
fi

# ---- building
pip_lock() {  # pip_lock <python> <lock> [extra pip args...]
  local py="$1" lock="$2"; shift 2
  # env_vl2 and env_ming: pip was upgraded with pip in the author's environments, so it is in the pip list and not in the conda list
  "$py" -m pip --version >/dev/null 2>&1 || "$py" -m ensurepip || return 1
  "$py" -m pip install --no-deps "$@" -r "$lock"
}
pyof() { echo "$SI_ENVS/$1/bin/python"; }
need_conda() { CONDA=$(conda_cmd); [ -n "$CONDA" ] || { echo "conda (or mamba) not found; set SI_CONDA" >&2; return 1; }; }
build_part() {
  local p="$1" d; d=$(dir_of "$p")
  if stamp_ok "$p" 2>/dev/null; then echo "[$p] complete, skipped"; return 0; fi
  echo "[$p] building in $d"
  case "$p" in
    env)      need_conda || return 1; [ -x "$d/bin/python" ] || "$CONDA" create -y -q -p "$d" --file "$(conda_of env)" || return 1
              pip_lock "$d/bin/python" "$(lock_of env)" --extra-index-url https://download.pytorch.org/whl/cu124 || return 1 ;;
    env_vl2)  need_conda || return 1; [ -x "$d/bin/python" ] || "$CONDA" create -y -q -p "$d" --file "$(conda_of env_vl2)" || return 1
              pip_lock "$d/bin/python" "$(lock_of env_vl2)" --extra-index-url https://download.pytorch.org/whl/cu121 || return 1 ;;
    env_ming) need_conda || return 1; [ -x "$d/bin/python" ] || "$CONDA" create -y -q -p "$d" --file "$(conda_of env_ming)" || return 1
              pip_lock "$d/bin/python" "$(lock_of env_ming)" --extra-index-url https://download.pytorch.org/whl/cu121 || return 1
              # openai-whisper has no wheel: built from source with the setuptools of the list (69.5.1); a newer setuptools in an isolated build fails
              "$d/bin/python" -m pip install --no-deps --no-build-isolation openai-whisper==20240930 || return 1
              "$d/bin/python" -m pip install --no-deps "https://github.com/Dao-AILab/flash-attention/releases/download/v2.3.6/flash_attn-2.3.6+cu122torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" \
                || echo "[env_ming] flash-attn wheel not installed (the job script treated it as optional)" ;;
    env_vllm) need_conda || return 1; [ -x "$d/bin/python" ] || "$CONDA" create -y -q -p "$d" --file "$(conda_of env_vllm)" || return 1
              pip_lock "$d/bin/python" "$(lock_of env_vllm)" || return 1
              mkdir -p "$d/cuda_link"
              ln -sfn "$d/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13" "$d/cuda_link/libcudart.so"
              drv=$(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 /{print $NF; exit}')
              if [ -n "$drv" ]; then ln -sfn "$drv" "$d/cuda_link/libcuda.so"; else echo "[env_vllm] no NVIDIA driver library found here (login node?): make cuda_link/libcuda.so on the GPU node" >&2; fi ;;
    env_tex)  need_conda || return 1; [ -x "$d/bin/tectonic" ] || "$CONDA" create -y -p "$d" -c conda-forge tectonic=0.17.0 || return 1 ;;
    env_vl3_extra) [ -x "$(pyof env_ming)" ] || { echo "[$p] build env_ming first" >&2; return 1; }
              pip_lock "$(pyof env_ming)" "$(lock_of "$p")" --target "$d" || return 1 ;;
    env_vllm_extra) [ -x "$(pyof env_vllm)" ] || { echo "[$p] build env_vllm first" >&2; return 1; }
              pip_lock "$(pyof env_vllm)" "$(lock_of "$p")" --target "$d" || return 1 ;;
    env_oh_extra)
              py=""; for c in "$SI_ROOT/omnihead/.pixi/envs/cu124/bin/python" "$(pyof env_ming)" "$(pyof env_vl2)"; do [ -x "$c" ] && { py="$c"; break; }; done
              [ -n "$py" ] || { echo "[$p] needs a Python 3.10 (build omnihead or env_ming first)" >&2; return 1; }
              pip_lock "$py" "$(lock_of "$p")" --target "$d" || return 1 ;;
    pymupdf)  py="$(pyof env)"; [ -x "$py" ] || py=$(command -v python3); [ -n "$py" ] || { echo "[$p] no python found" >&2; return 1; }
              pip_lock "$py" "$(lock_of "$p")" --target "$d" || return 1 ;;
    omnihead) command -v pixi >/dev/null 2>&1 || { echo "[omnihead] pixi not found (https://pixi.sh)" >&2; return 1; }
              oh="$SI_ROOT/omnihead"; [ -f "$oh/pixi.toml" ] || { echo "[omnihead] no checkout in <SI_ROOT>/omnihead (steps/3_download_models.sh --only third_party --omnihead-public fetches the published version; pins/omnihead.md)" >&2; return 1; }
              echo "[omnihead] versions are resolved by pixi from the project file of the checkout; the packages of the author's environment are listed in envs/omnihead_pixi_cu124.lock.txt" >&2
              (cd "$oh" && pixi install -e cu124) || return 1 ;;
  esac
  stamp "$p"
}

if [ "$MANIFEST_ONLY" = 0 ] && [ "$CHECK" = 0 ]; then
  for p in $PARTS; do build_part "$p" || { echo "[$p] FAILED" >&2; rc=1; }; done
fi

# ---- manifest: python and key package versions of every part that exists
SNIP='
import sys, json, hashlib, importlib.metadata as md, re
extra = sys.argv[1]; keys = sys.argv[2:]
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
dists = md.distributions(path=[extra]) if extra != "-" else md.distributions()
pk = {}
for d in dists:
    n = d.metadata["Name"]
    if n: pk[norm(n)] = d.version
out = {"python": ".".join(map(str, sys.version_info[:3])), "n_packages": len(pk),
       "packages_sha256": hashlib.sha256("\n".join(f"{k}=={v}" for k, v in sorted(pk.items())).encode()).hexdigest(),
       "key": {k: pk.get(norm(k)) for k in keys}}
if extra == "-":
    try:
        import torch; out["torch_cuda"] = torch.version.cuda
    except Exception: out["torch_cuda"] = None
print(json.dumps(out, sort_keys=True))'
KEYS_env="torch torchvision torchaudio transformers tokenizers safetensors peft accelerate sentence-transformers huggingface_hub numpy pandas pyarrow scipy scikit-learn matplotlib av opencv-python qwen-omni-utils marlin-pytorch"
KEYS_env_vl2="torch torchvision transformers tokenizers peft accelerate decord numpy timm opencv-python-headless imageio"
KEYS_env_ming="torch torchvision transformers tokenizers peft accelerate decord flash-attn numpy librosa"
KEYS_env_vllm="torch torchvision transformers tokenizers safetensors vllm flashinfer-python triton av numpy openai huggingface_hub"
KEYS_omnihead="torch torchvision ultralytics timm av opencv-python lmdb numpy omnihead"
partjson() {  # partjson <part> -> JSON on stdout, or nothing when the part is absent
  local p="$1" d py k; d=$(dir_of "$p")
  case "$p" in
    env|env_vl2|env_ming|env_vllm) py="$d/bin/python"; [ -x "$py" ] || return 0; eval "k=\$KEYS_$p"
        j=$("$py" -s -c "$SNIP" - $k) || return 0
        f=$([ -x "$d/bin/ffmpeg" ] && "$d/bin/ffmpeg" -version 2>/dev/null | head -1 | cut -d' ' -f3)
        "$py" -c 'import json,sys; o=json.loads(sys.argv[1]); o["ffmpeg"]=sys.argv[2] or None; print(json.dumps(o, sort_keys=True))' "$j" "$f" ;;
    omnihead) py="$d/bin/python"; [ -x "$py" ] || return 0
        j=$("$py" -s -c "$SNIP" - $KEYS_omnihead) || return 0
        f=$([ -x "$d/bin/ffmpeg" ] && "$d/bin/ffmpeg" -version 2>/dev/null | head -1 | cut -d' ' -f3)
        "$py" -c 'import json,sys; o=json.loads(sys.argv[1]); o["ffmpeg"]=sys.argv[2] or None; print(json.dumps(o, sort_keys=True))' "$j" "$f" ;;
    env_vl3_extra|env_vllm_extra|env_oh_extra|pymupdf)
        [ -d "$d" ] || return 0
        py=$(command -v python3); [ -n "$py" ] || return 0
        "$py" -s -c "$SNIP" "$d" | python3 -c 'import json,sys; o=json.load(sys.stdin); o.pop("python"); o.pop("key"); print(json.dumps(o, sort_keys=True))' ;;   # a folder has no Python of its own
    env_tex) [ -x "$d/bin/tectonic" ] || return 0
        v=$("$d/bin/tectonic" --version 2>/dev/null | head -1)
        printf '{"tectonic": "%s"}\n' "$v" ;;
  esac
}
write_manifest() {
  local spec; spec=$(mktemp) || return 1
  {
    echo "{"; local first=1 p j
    for p in $PARTS; do
      j=$(partjson "$p"); [ -n "$j" ] || { echo "[$p] not found: left out of the manifest" >&2; continue; }
      [ $first = 1 ] || echo ","; first=0
      # two entries per part: the versions that matter, and the count and checksum of the whole package list
      python3 -c 'import json,sys; o=json.loads(sys.argv[2]); n=sys.argv[1]
pk={k:o.pop(k) for k in ("n_packages","packages_sha256") if k in o}
e=([(n,o)] if o else [])+([(n+".packages",pk)] if pk else [])
print(",\n".join(json.dumps(k)+": "+json.dumps({"kind":"value","value":v}, sort_keys=True) for k,v in e))' "$p" "$j"
    done
    echo "}"
  } > "$spec"
  python3 "$HERE/manifest.py" write 0_environments "$spec"; local rc=$?
  rm -f "$spec"; return $rc
}
write_manifest || exit 1
if [ "$CHECK" = 1 ]; then
  if [ -n "$ONLY" ]; then   # compare only the selected parts
    python3 - "$SI_REPO" "${SI_MANIFESTS:-$SI_ROOT/manifests_out}" $PARTS <<'PY'
import json, sys
repo, mdir, parts = sys.argv[1], sys.argv[2], sys.argv[3:]
a = json.load(open(f"{mdir}/0_environments.json")); b = json.load(open(f"{repo}/expected/0_environments.json"))
names = sorted(n for n in set(a) | set(b) if n.split(".")[0] in parts)
bad = [n for n in names if a.get(n) != b.get(n)]
for n in bad: print(f"DIFFERENT  {n}\n   here:     {json.dumps(a.get(n), sort_keys=True)}\n   expected: {json.dumps(b.get(n), sort_keys=True)}")
print(f"0_environments (parts {' '.join(parts)}): {len(names) - len(bad)} entries equal, {len(bad)} different")
sys.exit(1 if bad else 0)
PY
    exit $?
  fi
  python3 "$HERE/manifest.py" check 0_environments; exit $?
fi
exit "${rc:-0}"
