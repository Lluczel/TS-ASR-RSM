#!/bin/bash
#SBATCH --job-name=tsasr-select
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# After a training run: pick the epoch with the lowest WER on the 400 selection queries, decode it on
# the full dev set, and score the dev score gap of every epoch. Dev only; never point SPLIT at test.
#   sbatch --export=ALL,NAME=yl_baseline_1k_s1 scripts/farmshare/select_eval.sbatch
set -eu
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/tsasr/bin/activate
DATA=${DATA:-/scratch/users/$USER/tsasr-data}
NAME=${NAME:?set NAME}; SPLIT=${SPLIT:-dev-500}
case "$SPLIT" in test*) echo "select_eval is for dev only" >&2; exit 1;; esac

CKPT=$(python summarize_runs.py --best "exp/$NAME")
echo "selected $CKPT"
python evaluate.py --manifest "$DATA/manifests/$SPLIT.jsonl" \
  --ckpt "exp/$NAME/$CKPT" --out "exp/$NAME/$SPLIT.jsonl"
python score_gap.py --manifest "$DATA/manifests/$SPLIT.jsonl" \
  --ckpts exp/$NAME/epoch*.pt --out "exp/$NAME/${SPLIT}_gap.jsonl"
