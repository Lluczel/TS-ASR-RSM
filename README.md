# TS-ASR-RSM

Target-speaker ASR on Libri2Mix (clean) with a reference-swap margin (RSM) loss on top of a
Whisper-small + LoRA baseline (TS-Whisper, Ma et al. 2024).

- Proposal as submitted for review: [`docs/proposal_submitted.pdf`](docs/proposal_submitted.pdf)
- Detailed proposal (same plan, with fuller motivation, method and related work): [`docs/proposal_detailed.pdf`](docs/proposal_detailed.pdf)
- **Start here:** [`docs/GUIDE.md`](docs/GUIDE.md) — reading list, resources, and step-by-step plan
- Running on FarmShare (Slurm) or Google Colab: [`docs/RUNNING.md`](docs/RUNNING.md)

Quick start (GPU recommended):
```bash
pip install -r requirements.txt
./scripts/download_data.sh data
# build manifests: see docs/GUIDE.md step 2
python train.py --train data/manifests/train-1000.jsonl --dev data/manifests/dev-500.jsonl \
  --exp_dir exp/rsm --rsm_lambda 0.3 --rsm_margin 0.5
python evaluate.py --manifest data/manifests/test-3000.jsonl --ckpt exp/rsm/epoch9.pt --out exp/rsm/test.jsonl
python compare.py exp/baseline/test.jsonl exp/rsm/test.jsonl
```

`tsasr/model.py` is adapted from [TS-Whisper](https://github.com/Aisaka0v0/TS-Whisper) (MIT).
