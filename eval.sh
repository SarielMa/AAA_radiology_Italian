# ---- Load CUDA toolkit (provides nvcc) ----
module purge
module load StdEnv || true
module load CUDA/12.6.0
module load miniconda

# Set CUDA_HOME dynamically
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# ---- Triton cache (avoid NFS warning) ----
export TRITON_CACHE_DIR=/tmp/$USER/triton_cache
mkdir -p "$TRITON_CACHE_DIR"

# ---- Conda ----

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate finben_vllm3

# ---- Debug (optional but useful) ----
echo "CUDA_HOME=$CUDA_HOME"
which nvcc
nvcc --version
python -c "import torch; print('torch cuda:', torch.version.cuda); print('gpus:', torch.cuda.device_count())"


FINBEN_TASKS_PATH="/home/lm2445/project_pi_sjf37/lm2445/finben/FinBen/tasks/radiology_aaa"
TASK="AAAExtraction"
LOG_DIR="finben_logs"
mkdir -p "${LOG_DIR}"
lm_eval --model vllm \
    --model_args "pretrained=meta-llama/Llama-3.1-8B-Instruct,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=8196" \
    --tasks "${TASK}" \
    --num_fewshot 0 \
    --batch_size auto \
    --output_path "results_from_finben" \
    --log_samples \
    --apply_chat_template \
    --include_path "${FINBEN_TASKS_PATH}" \
    2>&1 | tee "${LOG_DIR}/eval_${TASK}.log"