#!/bin/bash
# Run on a FarmShare login node (inside tmux), with the venv active.
# Downloads data into scratch and builds clean Libri2Mix subsets + manifests.
#   NTRAIN=1000 NDEV=500 NTEST=3000 ./scripts/farmshare/prepare_data.sh
set -eu
DATA=${DATA:-/scratch/users/$USER/tsasr-data}
NTRAIN=${NTRAIN:-1000}; NDEV=${NDEV:-500}; NTEST=${NTEST:-3000}

./scripts/download_data.sh "$DATA"
for split in train-clean-100:train:$NTRAIN dev-clean:dev:$NDEV test-clean:test:$NTEST; do
  IFS=: read ls xs n <<< "$split"
  [ -f "$DATA/manifests/$xs-$n.jsonl" ] && continue
  python scripts/make_libri2mix_clean.py \
    --librispeech_dir "$DATA/LibriSpeech" \
    --librimix_metadata "$DATA/LibriMix/metadata/Libri2Mix/libri2mix_$ls.csv" \
    --xvec_dir "$DATA/xvec/$xs/embed" \
    --out_dir "$DATA/Libri2Mix/wav16k/max/$xs/mix_clean" \
    --manifest "$DATA/manifests/$xs-$n.jsonl" --num_mixtures "$n" --seed 0
done

# Cache Whisper weights in ~/.cache/whisper so GPU jobs don't need to download them.
python -c "import whisper; whisper.load_model('small', device='cpu')"
wc -l "$DATA"/manifests/*.jsonl
