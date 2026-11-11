#!/bin/bash
#SBATCH --job-name=tsasr-gap
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Score gap q(y|x,r_i) - q(y|x,r_j) of every epoch checkpoint of one run on dev:
# sbatch --export=ALL,NAME=baseline_1k scripts/farmshare/score_gap.sbatch
set -eu
cd "$SLURM_SUBMIT_DIR"
source ~/venvs/tsasr/bin/activate
DATA=${DATA:-/scratch/users/$USER/tsasr-data}
NAME=${NAME:?set NAME}; SPLIT=${SPLIT:-dev-500}

python score_gap.py --manifest "$DATA/manifests/$SPLIT.jsonl" \
  --ckpts exp/$NAME/epoch*.pt --out "exp/$NAME/${SPLIT}_gap.jsonl" \
  --per_query "exp/$NAME/${SPLIT}_gap_per_query.jsonl"
