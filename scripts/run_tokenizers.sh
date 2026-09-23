#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Override either list from the environment, e.g. to skip a gated encoder:
#   ENCODERS="sentence-transformers/sentence-t5-xl" bash scripts/run_tokenizers.sh
# google/embeddinggemma-300m is a gated repo: it needs an accepted Hugging Face
# license and `huggingface-cli login`, otherwise its jobs fail with a 401.
read -r -a CATEGORIES <<< "${CATEGORIES:-Beauty_and_Personal_Care Sports_and_Outdoors Toys_and_Games CDs_and_Vinyl Clothing_Shoes_and_Jewelry}"
read -r -a ENCODERS <<< "${ENCODERS:-sentence-transformers/sentence-t5-xl Qwen/Qwen3-Embedding-0.6B google/embeddinggemma-300m}"

N_CODEBOOKS=(3 4 5 6)
CODEBOOK_SIZE=256
GPU_COUNT=8
# Concurrent fits per GPU. RQ-VAE here is a small MLP autoencoder (hidden
# [512,256,128,64], embed_dim 32) over 768-dim vectors, and an epoch is only 11-31
# steps at batch 1024, so one fit leaves most of an A100 idle. Packing several per
# device turns the 75-job queue from ~10 rounds into ~2.
GPU_JOBS_PER_DEVICE="${GPU_JOBS_PER_DEVICE:-5}"
GPU_SLOTS=$(( GPU_COUNT * GPU_JOBS_PER_DEVICE ))

# Thread budget. With GPU_SLOTS=40 concurrent fits, unbounded OpenMP (torch's
# default is one thread per core) would have 40 processes each grabbing 96 threads.
# Keep the two pools inside the core count: GPU_SLOTS*GPU_THREADS + CPU_WORKERS*
# CPU_THREADS should not exceed nproc.
GPU_THREADS="${GPU_THREADS:-1}"
# The CPU pool carries the 75 RQ-KMeans fits.
CPU_WORKERS="${CPU_WORKERS:-10}"
CPU_THREADS="${CPU_THREADS:-4}"
# Dataloader workers per RQ-VAE fit. The item embeddings are ~100MB in memory and an
# epoch is a few dozen steps, so worker processes add overhead rather than hiding
# latency; at 40 concurrent fits they would also add 80 processes.
RQVAE_NUM_WORKERS="${RQVAE_NUM_WORKERS:-0}"
DATASET_ROOT="${DATASET_ROOT:-dataset/amazon2023}"
LOG_DIR="${LOG_DIR:-tmp/tokenizer_logs}"
DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"

GPU_TOKENIZERS=(rqvae)
CPU_TOKENIZERS=(rqkmeans)

# Per-category k-core threshold, shared with scripts/run_pipeline.sh so this stage
# looks for exactly the catalogs and embeddings that stage built.
source scripts/lib/k_core.sh

mkdir -p "$LOG_DIR"
k_core_policy
echo "pools: GPU=${GPU_TOKENIZERS[*]} (${GPU_COUNT} GPUs x ${GPU_JOBS_PER_DEVICE} = ${GPU_SLOTS} slots, ${GPU_THREADS} thread(s) each)"
echo "       CPU=${CPU_TOKENIZERS[*]} (${CPU_WORKERS} workers x ${CPU_THREADS} threads)"
echo "       thread budget: $(( GPU_SLOTS * GPU_THREADS + CPU_WORKERS * CPU_THREADS )) of $(nproc) vCPUs"

# Refuse to let parallel tokenizer jobs race to create missing embeddings.
missing=0
for category in "${CATEGORIES[@]}"; do
  k_core="$(k_core_for "$category")"
  catalog="$DATASET_ROOT/processed/$category/catalog_k${k_core}.json.gz"
  [[ -s "$catalog" ]] || { echo "MISSING $catalog" >&2; missing=1; }
  for encoder in "${ENCODERS[@]}"; do
    name="${encoder##*/}"
    cache="$DATASET_ROOT/processed/$category/item_emb_${name}_k${k_core}.parquet"
    [[ -s "$cache" && -s "$cache.meta.json" ]] || {
      echo "MISSING $cache or its sidecar" >&2
      missing=1
    }
  done
done

if (( missing && ! DRY_RUN )); then
  echo "Run 'bash scripts/run_pipeline.sh' first." >&2
  exit 2
fi

run_job() {
  local tokenizer="$1"
  local category="$2"
  local encoder="$3"
  local n_codebook="$4"
  local device="$5"
  local encoder_name="${encoder##*/}"
  local k_core
  k_core="$(k_core_for "$category")"
  local save_dir="out/$tokenizer/$category/$encoder_name/kcore_${k_core}_ncodebook_${n_codebook}_size_${CODEBOOK_SIZE}"
  local log="$LOG_DIR/${tokenizer}_${category}_${encoder_name}_n${n_codebook}.log"
  local fit="fit_${tokenizer}"
  local sentinel

  local cmd=(
    python -m "genrec.trainers.${tokenizer}_trainer"
    "config/tokenizer/${tokenizer}.gin"
    --category "$category"
    --gin "ITEM_ENCODER='$encoder'"
    --gin "K_CORE=$k_core"
    --gin "N_CODEBOOK=$n_codebook"
    --gin "CODEBOOK_SIZE=$CODEBOOK_SIZE"
    --gin "${fit}.save_dir_root='$save_dir'"
  )
  local prefix=(env PYTHONUNBUFFERED=1)

  case "$tokenizer" in
    rqvae)
      prefix+=(
        "CUDA_VISIBLE_DEVICES=$device"
        "OMP_NUM_THREADS=$GPU_THREADS"
        "MKL_NUM_THREADS=$GPU_THREADS"
      )
      cmd+=(--gin "fit_rqvae.num_workers=$RQVAE_NUM_WORKERS")
      sentinel="$save_dir/checkpoint_epoch_4999.pt"
      ;;
    rqkmeans)
      prefix+=(
        "CUDA_VISIBLE_DEVICES="
        "OMP_NUM_THREADS=$CPU_THREADS"
        "MKL_NUM_THREADS=$CPU_THREADS"
        "OPENBLAS_NUM_THREADS=$CPU_THREADS"
      )
      sentinel="$save_dir/rqkmeans.pt"
      ;;
  esac

  if (( DRY_RUN )); then
    local rendered
    printf -v rendered ' %q' "${prefix[@]}" "${cmd[@]}"
    printf 'RUN%s\n' "$rendered"
    return
  fi

  if [[ -s "$sentinel" && "$FORCE" != 1 ]]; then
    echo "SKIP $sentinel"
    return
  fi

  echo "[$tokenizer][$device] $category $encoder_name n_codebook=$n_codebook"
  "${prefix[@]}" "${cmd[@]}" 2>&1 | tee "$log"
}

# One worker per slot; slot i is pinned to GPU (i % GPU_COUNT), so
# GPU_JOBS_PER_DEVICE RQ-VAE fits share each device.
run_gpu_worker() {
  local slot="$1"
  local gpu=$(( slot % GPU_COUNT ))
  local index=0
  for tokenizer in "${GPU_TOKENIZERS[@]}"; do
    for category in "${CATEGORIES[@]}"; do
      for encoder in "${ENCODERS[@]}"; do
        for n_codebook in "${N_CODEBOOKS[@]}"; do
          if (( index % GPU_SLOTS == slot )); then
            run_job "$tokenizer" "$category" "$encoder" "$n_codebook" "$gpu"
          fi
          index=$((index + 1))
        done
      done
    done
  done
}

# RQ-KMeans uses NumPy/scikit-learn, so run it on a small CPU worker pool.
run_cpu_worker() {
  local worker="$1"
  local index=0
  for tokenizer in "${CPU_TOKENIZERS[@]}"; do
    for category in "${CATEGORIES[@]}"; do
      for encoder in "${ENCODERS[@]}"; do
        for n_codebook in "${N_CODEBOOKS[@]}"; do
          if (( index % CPU_WORKERS == worker )); then
            run_job "$tokenizer" "$category" "$encoder" "$n_codebook" cpu
          fi
          index=$((index + 1))
        done
      done
    done
  done
}

pids=()
for ((slot = 0; slot < GPU_SLOTS; slot++)); do
  run_gpu_worker "$slot" &
  pids+=("$!")
done
for ((worker = 0; worker < CPU_WORKERS; worker++)); do
  run_cpu_worker "$worker" &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done

if (( failed )); then
  echo "One or more tokenizer jobs failed. Check $LOG_DIR." >&2
  exit 1
fi

echo "Done. Artifacts: out/{rqvae,rqkmeans}; logs: $LOG_DIR"
