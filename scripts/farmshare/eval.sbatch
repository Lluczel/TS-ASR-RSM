#!/bin/bash
#SBATCH --job-name=tsasr-eval
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# sbatch --export=ALL,NAME=baseline_1k,CKPT=epoch9.pt scripts/farmshare/eval.sbatch
set -eu
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/tsasr/bin/activate
DATA=${DATA:-/scratch/users/$USER/tsasr-data}
NAME=${NAME:?set NAME}; CKPT=${CKPT:?set CKPT}; SPLIT=${SPLIT:-test-3000}

python evaluate.py --manifest "$DATA/manifests/$SPLIT.jsonl" \
  --ckpt "exp/$NAME/$CKPT" --out "exp/$NAME/$SPLIT.jsonl"
