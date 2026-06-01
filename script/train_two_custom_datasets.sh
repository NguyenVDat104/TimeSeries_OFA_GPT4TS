#!/usr/bin/env bash
set -euo pipefail

# Run from OFA root:
#   bash ./script/train_two_custom_datasets.sh
#
# CSV format expected by data_provider.Dataset_Custom_BS:
#   date,<feature_1>,...,<feature_n>,<target>
#
# Update this block for your two datasets.
DATA_NAMES=("dataset1" "dataset2")
ROOT_PATHS=("./datasets/dataset1/" "./datasets/dataset2/")
DATA_PATHS=("dataset1.csv" "dataset2.csv")
TARGETS=("OT" "OT")

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL="GPT4TS"
RUN_FILE="main.py"
GPU_LOC="${GPU_LOC:-0}"
FEATURES="${FEATURES:-M}"
SEQ_LEN="${SEQ_LEN:-336}"
PRED_LENS="${PRED_LENS:-96 192 336 720}"
METHODS="${METHODS:-removeLLM llm_to_attn llm_to_trsf}"
BATCH_SIZE="${BATCH_SIZE:-256}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-10}"
ITR="${ITR:-3}"
PATCH_SIZE="${PATCH_SIZE:-16}"
STRIDE="${STRIDE:-8}"
D_MODEL="${D_MODEL:-768}"
N_HEADS="${N_HEADS:-4}"
D_FF="${D_FF:-768}"
DROPOUT="${DROPOUT:-0.3}"
PERCENT="${PERCENT:-100}"
TMAX="${TMAX:-20}"
LR_ORI="${LR_ORI:-0.0001}"
LR_ABLATION="${LR_ABLATION:-0.001}"
SAVE_FILE_NAME="${SAVE_FILE_NAME:-my_custom_ofa_ablation.txt}"

infer_channels() {
  local root_path="$1"
  local data_path="$2"
  local target="$3"
  local features="$4"

  python - "$root_path" "$data_path" "$target" "$features" <<'PY'
import csv
import os
import sys

root_path, data_path, target, features = sys.argv[1:5]
csv_path = os.path.join(root_path, data_path)

with open(csv_path, newline="", encoding="utf-8-sig") as f:
    header = next(csv.reader(f))

if "date" not in header:
    raise SystemExit(f"{csv_path}: missing required 'date' column")
if target not in header:
    raise SystemExit(f"{csv_path}: missing target column '{target}'")

print(1 if features == "S" else len([c for c in header if c != "date"]))
PY
}

for idx in "${!DATA_NAMES[@]}"; do
  data_name="${DATA_NAMES[$idx]}"
  root_path="${ROOT_PATHS[$idx]}"
  data_path="${DATA_PATHS[$idx]}"
  target="${TARGETS[$idx]}"
  enc_in="$(infer_channels "$root_path" "$data_path" "$target" "$FEATURES")"

  for pred_len in $PRED_LENS; do
    for method in $METHODS; do
      if [[ "$method" == "ori" ]]; then
        lr="$LR_ORI"
        pretrain=1
      else
        lr="$LR_ABLATION"
        pretrain=0
      fi

      echo "dataset=${data_name} pred_len=${pred_len} method=${method} lr=${lr} channels=${enc_in}"
      python "$RUN_FILE" \
        --root_path "$root_path" \
        --data_path "$data_path" \
        --model_id "${data_name}_${SEQ_LEN}_${pred_len}_${method}_ofa" \
        --data custom \
        --features "$FEATURES" \
        --target "$target" \
        --seq_len "$SEQ_LEN" \
        --label_len 0 \
        --pred_len "$pred_len" \
        --batch_size "$BATCH_SIZE" \
        --learning_rate "$lr" \
        --train_epochs "$TRAIN_EPOCHS" \
        --decay_fac 0.5 \
        --d_model "$D_MODEL" \
        --n_heads "$N_HEADS" \
        --d_ff "$D_FF" \
        --dropout "$DROPOUT" \
        --enc_in "$enc_in" \
        --c_out "$enc_in" \
        --freq 0 \
        --lradj type4 \
        --patch_size "$PATCH_SIZE" \
        --stride "$STRIDE" \
        --percent "$PERCENT" \
        --gpt_layers 6 \
        --model "$MODEL" \
        --gpu_loc "$GPU_LOC" \
        --tmax "$TMAX" \
        --cos 1 \
        --is_gpt 1 \
        --pretrain "$pretrain" \
        --itr "$ITR" \
        --save_file_name "$SAVE_FILE_NAME"
    done
  done
done
