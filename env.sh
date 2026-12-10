# Source once per shell, from anywhere:   source /path/to/this/folder/env.sh        (for a work root: export SI_ROOT=/path/to/work_root first)
#
# SI_REPO  this folder (code, steps, the author's result files, the manuscript).
# SI_ROOT  the project root that every script reads and writes below (data/, models/, code/, pipeline/manifests, pipeline/results).
#          Default: this folder, which holds the author's result files; step 7 then rebuilds the paper from them.
#          To run the pipeline yourself (data preparation, training, inference, scoring) use a work root, so that the author's files stay as they
#          are and can be compared with yours:   bash steps/new_root.sh /path/to/work_root   and then   export SI_ROOT=/path/to/work_root; source env.sh
# SI_ENVS  where the environments built by step 0 live (env, env_vl2, env_vllm, ...). Default: this folder.
export SI_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SI_ROOT="${SI_ROOT:-$SI_REPO}"      # arguments are not read: this file is also sourced from inside the steps
export SI_ENVS="${SI_ENVS:-$SI_REPO}"
export HF_HOME="${HF_HOME:-$SI_ROOT/models/hf}"
export PYTHONNOUSERSITE=1
if [ -x "$SI_ENVS/env/bin/python" ]; then export PY="$SI_ENVS/env/bin/python"; export PATH="$SI_ENVS/env/bin:$PATH"; else export PY="${PY:-python3}"; fi
echo "SI_REPO=$SI_REPO  SI_ROOT=$SI_ROOT  SI_ENVS=$SI_ENVS  python=$PY"
