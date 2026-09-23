#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Override either list from the environment, e.g. to skip a gated encoder:
#   ENCODERS="sentence-transformers/sentence-t5-xl" bash scripts/run_pipeline.sh
# google/embeddinggemma-300m is a gated repo: it needs an accepted Hugging Face
# license and `huggingface-cli login`, otherwise its jobs fail with a 401.
read -r -a CATEGORIES <<< "${CATEGORIES:-Beauty_and_Personal_Care Sports_and_Outdoors Toys_and_Games CDs_and_Vinyl Clothing_Shoes_and_Jewelry}"


read -r -a ENCODERS <<< "${ENCODERS:-sentence-transformers/sentence-t5-xl Qwen/Qwen3-Embedding-0.6B google/embeddinggemma-300m}"

GPU_COUNT=8
DATASET_ROOT="${DATASET_ROOT:-dataset/amazon2023}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LOG_DIR="${LOG_DIR:-tmp/embedding_logs}"

# Per-category k-core threshold, shared with scripts/run_tokenizers.sh so both
# stages key their artifacts the same way. See scripts/lib/k_core.sh.
source scripts/lib/k_core.sh

mkdir -p "$LOG_DIR"

echo "EmbeddingGemma requires an accepted Hugging Face license and login."
k_core_policy
echo "Step 1: download data and build catalogs"
for category in "${CATEGORIES[@]}"; do
  k_core="$(k_core_for "$category")"
  echo "[step 1] $category (k-core $k_core)"
  python -m genrec.data.amazon \
    --category "$category" \
    --root "$DATASET_ROOT" \
    --source huggingface \
    --k-core "$k_core"
done

echo "Step 2: generate embeddings on $GPU_COUNT GPUs"
run_worker() {
  local gpu="$1"
  local job_index=0

  for category in "${CATEGORIES[@]}"; do
    local k_core
    k_core="$(k_core_for "$category")"
    for encoder in "${ENCODERS[@]}"; do
      if (( job_index % GPU_COUNT == gpu )); then
        local encoder_name="${encoder##*/}"
        echo "[GPU $gpu] $category with $encoder (k-core $k_core)"
        CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 \
          python scripts/prepare_dataset.py \
            --category "$category" \
            --root "$DATASET_ROOT" \
            --k-core "$k_core" \
            --encoder "$encoder" \
            --batch-size "$BATCH_SIZE" \
          2>&1 | tee "$LOG_DIR/${category}_${encoder_name}.log"
      fi
      job_index=$((job_index + 1))
    done
  done
}

pids=()
for ((gpu = 0; gpu < GPU_COUNT; gpu++)); do
  run_worker "$gpu" &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done

if (( failed )); then
  echo "One or more embedding jobs failed. Check $LOG_DIR." >&2
  exit 1
fi

echo "Done. Embeddings: $DATASET_ROOT/processed; logs: $LOG_DIR"
