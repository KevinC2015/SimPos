#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

N_CODEBOOK=3
SEM_ID_DIM=$((N_CODEBOOK + 1))
TRAIN_BATCH_SIZE=512
INFER_BATCH_SIZE=128

python -m genrec.trainers.recommender_trainer config/recommender/gpt2.gin \
  --category Beauty_and_Personal_Care \
  --gin "K_CORE=15" \
  --gin "ITEM_ENCODER='sentence-transformers/sentence-t5-xl'" \
  --gin "N_CODEBOOK=$N_CODEBOOK" \
  --gin "CODEBOOK_SIZE=256" \
  --gin "ADD_DISAMBIGUATION=True" \
  --gin "SEM_ID_DIM=$SEM_ID_DIM" \
  --gin "AmazonSeqDataset.tokenizer='rqkmeans'" \
  --gin "AmazonSeqDataset.rqkmeans_path='out/rqkmeans/Beauty_and_Personal_Care/sentence-t5-xl/kcore_15_ncodebook_${N_CODEBOOK}_size_256/rqkmeans.pt'" \
  --gin "train_recommender.position_encoding='simpos'" \
  --gin "train_recommender.simpos_item_slope=0.5" \
  --gin "train_recommender.simpos_depth_slope=0.2" \
  --gin "train_recommender.batch_size=$TRAIN_BATCH_SIZE" \
  --gin "train_recommender.infer_batch_size=$INFER_BATCH_SIZE" \
  --gin "train_recommender.save_dir_root='out/gpt2/Beauty_and_Personal_Care/rqkmeans_sentence-t5-xl_k15_n${N_CODEBOOK}_c256_simpos_i0.5_d0.2'"
