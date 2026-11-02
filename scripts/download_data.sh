#!/bin/bash
# Downloads everything needed for the clean Libri2Mix TS-ASR experiments into $1 (default: ./data).
# Disk: ~7 GB of LibriSpeech (train-clean-100, dev-clean, test-clean) + generated mixtures.
set -eu
DATA=${1:-data}
mkdir -p "$DATA"
cd "$DATA"

for split in train-clean-100 dev-clean test-clean; do
  if [ ! -d LibriSpeech/$split ]; then
    wget -c --tries=0 --read-timeout=20 https://www.openslr.org/resources/12/$split.tar.gz
    tar -xzf $split.tar.gz && rm $split.tar.gz
  fi
done

# Official Libri2Mix mixing metadata (which utterances are paired, with which gains).
[ -d LibriMix ] || git clone --depth 1 https://github.com/JorisCos/LibriMix.git

# Pre-extracted 512-dim x-vectors (15 s enrollment) from SSL_for_multitalker (Huang et al.).
if [ ! -d xvec ]; then
  pip install -q gdown
  gdown 1kKVtXTtjwS0V4ZsYzj1863f9AXgLqMvP -O xvec.zip
  unzip -q xvec.zip && rm xvec.zip
fi
echo "Done. Contents of $DATA:"; ls
