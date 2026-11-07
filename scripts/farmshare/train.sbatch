#!/bin/bash
#SBATCH --job-name=tsasr-train
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repo root (mkdir -p logs first). Settings come from env vars, e.g.
#   sbatch --export=ALL,NAME=baseline_1k,LAMBDA=0 scripts/farmshare/train.sbatch
#   sbatch --export=ALL,NAME=rsm_l0.3_m0.5_1k,LAMBDA=0.3,MARGIN=0.5 scripts/farmshare/train.sbatch
# --resume makes resubmitting the same NAME continue from the last finished epoch.
set -eu
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/tsasr/bin/activate
DATA=${DATA:-/scratch/users/$USER/tsasr-data}
NAME=${NAME:-baseline_1k}; LAMBDA=${LAMBDA:-0}; MARGIN=${MARGIN:-0.5}
NTRAIN=${NTRAIN:-1000}; NDEV=${NDEV:-500}; EPOCHS=${EPOCHS:-10}; EXTRA=${EXTRA:-}

nvidia-smi
python train.py \
  --train "$DATA/manifests/train-$NTRAIN.jsonl" \
  --dev "$DATA/manifests/dev-$NDEV.jsonl" --max_dev 400 \
  --exp_dir "exp/$NAME" \
  --rsm_lambda "$LAMBDA" --rsm_margin "$MARGIN" \
  --epochs "$EPOCHS" --num_workers 4 --resume $EXTRA
