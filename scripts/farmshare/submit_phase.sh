#!/bin/bash
# Submit one phase of the post-milestone plan (docs/RESULTS_1k.md 8.2). Each training job is followed
# by select_eval.sbatch (afterok), which selects the epoch on dev and writes full-dev results.
#
#   ./scripts/farmshare/submit_phase.sh seeds  yl          # phase 1: baseline + RSM(0.3, 0.5), seeds 1 and 2
#   ./scripts/farmshare/submit_phase.sh margin yl          # phase 2a: lambda 0.3, m in {1.0, 2.0}
#   M=1.0 ./scripts/farmshare/submit_phase.sh lambda yl    # phase 2b: m = M, lambda in {0.1, 1.0}
#   ./scripts/farmshare/submit_phase.sh random yl          # phase 2c: random-speaker negatives
#   SEEDS=1 ./scripts/farmshare/submit_phase.sh seeds yl   # only seed 1 (split seeds between people)
#   ./scripts/farmshare/submit_phase.sh single yl rsm_l0.3_m1.0 0.3 1.0 2   # one run: system lambda m seed
#   DRY=1 ./scripts/farmshare/submit_phase.sh seeds yl     # print the commands only
#   NTRAIN=5000 ... (any phase)                            # 5k training set instead of 1k
#
# All new runs use bf16 autocast (--amp) on the L40S, like run 2 of the 1k pilot.
# Post in the group chat which phase and owner prefix you submit before running this.
set -eu
PHASE=${1:?phase: seeds|margin|lambda|random|single}; WHO=${2:?owner prefix, e.g. yl}
NTRAIN=${NTRAIN:-1000}; SEED=${SEED:-1}
mkdir -p logs

submit() {  # system lambda margin seed [extra-args]; name ends in _s<seed> so summarize_runs groups seeds
  local name="${WHO}_$1_${NTRAIN/000/k}_s$4" lam=$2 m=$3 extra="--amp --seed $4 ${5:-}"
  local env="ALL,NAME=$name,LAMBDA=$lam,MARGIN=$m,NTRAIN=$NTRAIN,EXTRA=$extra"
  if [ -n "${DRY:-}" ]; then
    echo "sbatch --export=$env scripts/farmshare/train.sbatch  (+ select_eval.sbatch afterok)"; return
  fi
  local jid; jid=$(sbatch --parsable --export="$env" scripts/farmshare/train.sbatch)
  local eid; eid=$(sbatch --parsable --dependency=afterok:$jid --export="ALL,NAME=$name" \
                   scripts/farmshare/select_eval.sbatch)
  echo "$name: train $jid, select/eval $eid"
}

case "$PHASE" in
  seeds)
    for s in ${SEEDS:-1 2}; do
      submit baseline 0 0.5 "$s"
      submit rsm_l0.3_m0.5 0.3 0.5 "$s"
    done ;;
  margin)
    for m in 1.0 2.0; do submit "rsm_l0.3_m$m" 0.3 "$m" "$SEED"; done ;;
  lambda)
    M=${M:?set M to the margin chosen in phase 2a}
    for l in 0.1 1.0; do submit "rsm_l${l}_m$M" "$l" "$M" "$SEED"; done ;;
  random)
    submit rsm_l0.3_m0.5_rand 0.3 0.5 "$SEED" "--negative random" ;;
  single)
    [ $# -ge 6 ] || { echo "usage: $0 single <who> <system> <lambda> <margin> <seed> [extra]" >&2; exit 1; }
    submit "$3" "$4" "$5" "$6" "${7:-}" ;;
  *) echo "unknown phase $PHASE" >&2; exit 1 ;;
esac
