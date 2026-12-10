#!/bin/bash
#SBATCH --job-name=sm_nemo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=jobs/logs/%x_%j.out
# NVIDIA Nemotron 3.5 Super VL (NVFP4, 75 GB) on one H200: starts a LOCAL vLLM server (flags of the model card for 2x H100 / 1x H200, tensor
# parallel size 1), waits until it answers, runs the client script, stops the server. The server listens on 127.0.0.1 only.
#   sbatch 36_run_nemotron.sbatch <script.py> [args...]      (the script receives --port <port>)
set -uo pipefail
SI_REPO="${SI_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"; SI_ROOT="${SI_ROOT:-$SI_REPO}"; SI_ENVS="${SI_ENVS:-$SI_ROOT}"; ROOT=$SI_ROOT
export PYTHONNOUSERSITE=1 HF_HOME=$ROOT/models/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PATH=$SI_ENVS/env_vllm/bin:$SI_ENVS/env/bin:$PATH
# the CUDA toolkit pieces that come with the pip packages (nvcc, nvrtc): the kernel compilers of vLLM look for them through CUDA_HOME and the library path
export CUDA_HOME=$SI_ENVS/env_vllm/lib/python3.12/site-packages/nvidia/cu13; export CUDA_PATH=$CUDA_HOME PATH=$CUDA_HOME/bin:$CUDA_HOME/nvvm/bin:$PATH LD_LIBRARY_PATH=$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
# link-time names of the CUDA runtime and driver libraries (the pip packages ship only the versioned files): env_vllm/cuda_link holds libcudart.so and libcuda.so
export LIBRARY_PATH=$SI_ENVS/env_vllm/cuda_link:${LIBRARY_PATH:-}
which nvcc ninja gcc g++ 2>&1 | tr '\n' ' '; echo
MODEL=nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4; PORT=$((20000 + SLURM_JOB_ID % 10000)); SLOG=$ROOT/jobs/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.server.log
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$SI_ENVS/env_vllm/bin/vllm serve $MODEL --served-model-name nemotron-3.5-super-vl --host 127.0.0.1 --port $PORT --tensor-parallel-size 1 --max-num-seqs 8 --trust-remote-code \
  --gpu-memory-utilization 0.89 --max-num-batched-tokens 16384 --block-size 64 --prefix-match-unit 64 --compilation_config.max_cudagraph_capture_size 256 \
  --mamba-backend flashinfer --mamba-ssm-cache-dtype float16 --enable-mamba-cache-stochastic-rounding --mamba-cache-philox-rounds 5 --enable-mamba-shared-prefix-checkpoint --mamba-cache-mode align \
  --speculative-config.method mtp --speculative-config.num_speculative_tokens 3 --video-pruning-rate 0.5 --media-io-kwargs '{"video": {"fps": 2, "num_frames": 256}}' \
  --reasoning-parser nemotron_v3 > $SLOG 2>&1 &
SP=$!
for i in $(seq 1 360); do
  if curl -s --fail --noproxy '*' http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1; then echo "server ready after $((i * 10)) s"; break; fi
  if ! kill -0 $SP 2>/dev/null; then echo "SERVER DIED"; tail -40 $SLOG; exit 1; fi
  sleep 10
done
curl -s --fail --noproxy '*' http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1 || { echo "SERVER NOT READY after 60 min"; tail -40 $SLOG; kill $SP; exit 1; }
cd $SI_REPO/pipeline/si_moments
S=$1; shift
no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost $SI_ENVS/env_vllm/bin/python "$S" "$@" --port $PORT; RC=$?
kill $SP 2>/dev/null; wait $SP 2>/dev/null
exit $RC
