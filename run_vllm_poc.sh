#!/bin/bash
#SBATCH -J poc_vllm_arr
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -t 10:00:00
#SBATCH --array=0-19
#SBATCH -o /scratch/qirupan/poc_project/outputs/poc_%A_%a.out
#SBATCH -e /scratch/qirupan/poc_project/outputs/poc_%A_%a.err

set -euo pipefail

echo "=== job info ==="
date
echo "Host: $(hostname)"
echo "JobID: ${SLURM_JOB_ID}  ArrayTaskID: ${SLURM_ARRAY_TASK_ID}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-}"
echo "================="

# threads
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TOKENIZERS_PARALLELISM=true

# ---- caches to scratch ----
export XDG_CACHE_HOME=/scratch/qirupan/.cache
export HF_HOME=/scratch/qirupan/.cache/huggingface
export TRANSFORMERS_CACHE=/scratch/qirupan/.cache/huggingface
export TORCH_HOME=/scratch/qirupan/.cache/torch
export TRITON_CACHE_DIR=/scratch/qirupan/.cache/triton

# ---- micromamba ----
export MAMBA_ROOT_PREFIX=/scratch/qirupan/micromamba
export PATH=/scratch/qirupan/micromamba/bin:$PATH
eval "$(micromamba shell hook -s bash)"
micromamba activate poc_vllm
export LLM_MAX_CONCURRENCY=8

cd /scratch/qirupan/poc_project/code

# ---- shard selection ----
SID=$(printf "%02d" "${SLURM_ARRAY_TASK_ID}")
DATA_PATH="/scratch/qirupan/poc_project/data/primevul_test_shards/shard_${SID}.jsonl"
METRIC_OUT="/scratch/qirupan/poc_project/outputs/metrics_shard_${SID}.json"

if [[ ! -f "${DATA_PATH}" ]]; then
  echo "ERROR: shard file not found: ${DATA_PATH}"
  exit 1
fi

# ---- vLLM server settings ----
HOST=127.0.0.1
# 避免多个 array task 被调度到同一节点时端口冲突
PORT=$((8000 + 10#${SID}))
TP=1

MODEL_PATH="/scratch/qirupan/hf_models/Qwen2-7B-Instruct"
PY_SCRIPT="ollama_run_poc_sol_vllm.py"

export OLLAMA_HOST_URL="http://${HOST}:${PORT}"

cleanup () {
  echo "=== cleanup ==="
  if [[ -n "${GPU_LOG_PID:-}" ]]; then
    kill "${GPU_LOG_PID}" 2>/dev/null || true
  fi
  if [[ -n "${VLLM_PID:-}" ]]; then
    kill "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "=== nvidia-smi ==="
nvidia-smi || true

echo "Starting GPU logging..."
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
  --format=csv -l 1 \
  > "/scratch/qirupan/poc_project/outputs/gpu_${SLURM_JOB_ID}_${SID}.csv" &
GPU_LOG_PID=$!
echo "GPU logging pid=${GPU_LOG_PID}"

echo "Starting vLLM server on ${HOST}:${PORT} (TP=${TP}) ..."
python -m vllm.entrypoints.openai.api_server \
  --host "${HOST}" \
  --port "${PORT}" \
  --model "${MODEL_PATH}" \
  --tensor-parallel-size "${TP}" \
  --gpu-memory-utilization 0.92 \
  --max-model-len 8192 \
  > "/scratch/qirupan/poc_project/outputs/vllm_${SLURM_JOB_ID}_${SID}.log" 2>&1 &
VLLM_PID=$!
echo "vLLM pid=${VLLM_PID}"

# wait until server up
echo "Waiting for vLLM to be ready..."
for i in {1..240}; do
  if curl -s "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "vLLM is up."
    break
  fi
  sleep 1
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM process exited early. Check log: /scratch/qirupan/poc_project/outputs/vllm_${SLURM_JOB_ID}_${SID}.log"
    exit 1
  fi
done

echo "=== sanity check ==="
curl -s "http://${HOST}:${PORT}/v1/models" | head -c 400 || true
echo

echo "Running pipeline: ${PY_SCRIPT}"
echo "  shard: ${SID}"
echo "  data:  ${DATA_PATH}"
echo "  out:   ${METRIC_OUT}"

python "${PY_SCRIPT}" \
  --data_path "${DATA_PATH}" \
  --output_path "${METRIC_OUT}"

echo "Done shard ${SID}."