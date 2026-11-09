# Getting started: TS-ASR with Reference-Swap Margin (RSM) training

This guide turns the proposal into concrete steps. It assumes no prior speech-recognition experience.
[`proposal_submitted.pdf`](proposal_submitted.pdf) is the version submitted for review;
[`proposal_detailed.pdf`](proposal_detailed.pdf) describes the same plan in more detail and is the one this guide follows.

## 1. The task in one paragraph

A recording contains two people talking at once (a *mixture*). You also have a 512-number
"voiceprint" (an *x-vector*) of one of them, computed from a separate 15 s clip. The model
(Whisper-small + a tiny trainable adapter) must output only that person's words. Swap in the
other person's x-vector and it should output the other person's words. The baseline is trained
with ordinary cross-entropy (CE). Your contribution, RSM, adds one more term: run the model a
second time with the *wrong* person's x-vector, and penalize it if the correct transcript is not at
least `m` nats/token more likely under the right x-vector than under the wrong one.

## 2. What to read (in this order, about 1 day)

| # | Material | Why | What to focus on |
|---|---|---|---|
| 1 | Whisper paper, [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) §2 | The base model | Encoder-decoder, log-Mel input, special tokens (`<|startoftranscript|><|en|><|transcribe|><|notimestamps|>`) |
| 2 | [`references/2312.08079v2.pdf`](../references/2312.08079v2.pdf) (Ma et al., TS-Whisper) | **Your baseline** | §2.2 (how the speaker embedding is injected), §3.1–3.2 (data and training setup), Table 2 row "Whisper-small + LoRA" = 19.06% |
| 3 | LoRA, [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) §4 | The adapter you train | Only `W + BA` with rank 4; everything else frozen |
| 4 | LibriMix, [arXiv:2005.11262](https://arxiv.org/abs/2005.11262) §3 | The dataset | How mixtures are built; "max" mode; clean vs. noisy |
| 5 | [`references/2412.05589v1.pdf`](../references/2412.05589v1.pdf) (SQ-Whisper) §III-B | Closest related loss | Their speaker contrastive loss, to write your "Relation to prior work" |
| 6 | Kanda et al. 2019, [arXiv:1906.10876](https://arxiv.org/abs/1906.10876); Zhao et al. 2022, [arXiv:2204.01355](https://arxiv.org/abs/2204.01355) | Related work on speaker confusion | Skim abstract + method figure |
| 7 | Bisani & Ney 2004 (bootstrap CIs for ASR) | Your significance test | Just the idea: resample test mixtures with replacement, recompute WER difference |

Hands-on primers if the terms are new: Hugging Face audio course units 1 and 5
(<https://huggingface.co/learn/audio-course>) cover spectrograms, WER, and Whisper fine-tuning.

## 3. External resources (all verified to download and work)

| Resource | Where | Size | Notes |
|---|---|---|---|
| LibriSpeech `train-clean-100`, `dev-clean`, `test-clean` | <https://www.openslr.org/12> | 6.3 GB + 337 MB + 346 MB | Source audio and transcripts |
| LibriMix metadata | <https://github.com/JorisCos/LibriMix> `metadata/Libri2Mix/` | small | Which two utterances form each mixture and their gains. 13,900 train / 3,000 dev / 3,000 test mixtures |
| x-vectors (15 s enrollment) | SSL_for_multitalker README, [Google Drive](https://drive.google.com/file/d/1kKVtXTtjwS0V4ZsYzj1863f9AXgLqMvP/view) | 2 MB | `xvec/{train,dev,test}/embed/<speaker_id>.npy`, shape (1, 512). Covers all 251/40/40 speakers |
| TS-Whisper official code | <https://github.com/Aisaka0v0/TS-Whisper> | — | `training_lora.py`, `evaluation_lora.py`, `model/prompting.py` (`Prompting_len0`) |
| Whisper-small weights | downloaded automatically by `openai-whisper` | 461 MB | |

You do **not** need WHAM! noise (~17 GB) or the full LibriMix generation (~430 GB):
[`scripts/make_libri2mix_clean.py`](../scripts/make_libri2mix_clean.py) builds the clean 16 kHz
"max" mixtures directly from the metadata (same `source × gain`, zero-pad, sum as LibriMix).

## 4. Code in this repo

| File | What it does |
|---|---|
| `scripts/download_data.sh` | Downloads LibriSpeech splits, LibriMix metadata, x-vectors |
| `scripts/make_libri2mix_clean.py` | Builds N sampled mixtures + a JSONL manifest (2 queries per mixture, with both speakers' text and x-vector paths) |
| `tsasr/model.py` | Whisper + rank-4 LoRA on all attention `query`/`value` + `Linear(512→768)` speaker projection, injected exactly like TS-Whisper. 0.892M trainable params (paper: 0.89M) |
| `tsasr/rsm.py` | `transcript_score` (= q in Eq. 1: mean log-prob over text tokens only) and `rsm_loss` |
| `tsasr/data.py` | Dataset; `--negative same_mixture` (main) or `random` (ablation) |
| `train.py` | Training; `--rsm_lambda 0` = baseline. Logs CE, RSM, and the q-gap per step; evaluates dev after each epoch; records train time |
| `evaluate.py` | Greedy decoding, Whisper normalizer, corpus WER, mean-utterance WER (TS-Whisper's way), speaker-confusion rate; saves per-query outputs |
| `compare.py` | Paired bootstrap over mixtures: ΔWER and Δconfusion with 95% CIs |

Why not use TS-Whisper's scripts directly? They hard-code `.cuda()` and the authors' file paths,
ship no dev manifest, and their data records don't carry the interfering speaker, which RSM and
the confusion metric need. `tsasr/` re-implements the same model in ~60 lines so both baseline and
RSM share one code path (the proposal requires identical setups).

## 5. Step-by-step plan

### Step 0 — Get a GPU (day 1)
Everything was smoke-tested on CPU, but real training needs a CUDA GPU with ≥16 GB (Whisper-small,
batch 1–4; RSM doubles the batch internally). Options: CS230 course cloud credits if provided,
Google Colab Pro, or Stanford's Sherlock/FarmShare clusters. TS-Whisper used one RTX 3090 (24 GB).

### Step 1 — Environment (30 min)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # Linux pip wheels of torch include CUDA
sudo apt-get install -y ffmpeg   # openai-whisper loads audio through ffmpeg
```

### Step 2 — Data (1–2 h, mostly download)
```bash
./scripts/download_data.sh data
for split in train-clean-100:train:1000 dev-clean:dev:500 test-clean:test:3000; do
  IFS=: read ls xs n <<< "$split"
  python scripts/make_libri2mix_clean.py \
    --librispeech_dir data/LibriSpeech \
    --librimix_metadata data/LibriMix/metadata/Libri2Mix/libri2mix_$ls.csv \
    --xvec_dir data/xvec/$xs/embed \
    --out_dir data/Libri2Mix/wav16k/max/$xs/mix_clean \
    --manifest data/manifests/$xs-$n.jsonl --num_mixtures $n --seed 0
done
```
Sanity checks: listen to 2–3 mixtures; confirm each manifest has 2× the number of mixtures.
All Libri2Mix mixtures here are ≤ 28.6 s, so none get cut by Whisper's 30 s window.

### Step 3 — Zero-shot check (15 min)
Run `evaluate.py` without `--ckpt` on ~200 test queries. WER should be high (Ma et al. Table 3:
zero-shot Whisper-small 92.24% on test-clean; an 8-mixture smoke test here gave 65%) and the
confusion rate ≈ 50%: an untrained model outputs the same text for both references, so one of the
two queries is always "confused". This confirms decoding + normalization work.

### Step 4 — Baseline (λ = 0)
```bash
python train.py --train data/manifests/train-1000.jsonl --dev data/manifests/dev-500.jsonl \
  --max_dev 400 --exp_dir exp/baseline_1k --rsm_lambda 0 --epochs 10 --amp
python evaluate.py --manifest data/manifests/test-3000.jsonl --ckpt exp/baseline_1k/epoch9.pt \
  --out exp/baseline_1k/test.jsonl
```
Pick the checkpoint by dev WER, not test. Expect WER worse than 19.06% (you use ~7% of the
paper's training data); the 19.06% is only a ceiling to check you are in the right ballpark.
Note TS-Whisper reports the *mean of per-utterance WERs*; `evaluate.py` prints that too
(`mean_utt_wer`) next to standard `corpus_wer`. State in the report which one you use.

### Step 5 — Pilot: choose λ and m (single GPU, small)
Grid on 500–1,000 train mixtures, a few epochs each, dev only:
`λ ∈ {0.1, 0.3, 1.0}` × `m ∈ {0.25, 0.5, 1.0}` nats/token. Watch `train_log.jsonl`:
- `q_gap` (= q_i − q_j) should grow toward m; once it passes m, `rsm` goes to 0.
- At initialization `q_gap ≈ 0` (the random projection carries no speaker info yet), so RSM
  starts at ≈ m for every example. If this hurts CE early, try enabling RSM only after 1–2 CE-only
  epochs — a small change in `train.py` worth reporting as a design choice.
- If CE gets worse than the baseline at the same epoch, λ is too large.

### Step 6 — Main runs
Scale the best (λ, m) and the baseline to 5,000–10,000 train mixtures with identical seeds,
epochs, and LR schedule. Log GPU time (`train_seconds` in `epochs.jsonl`).

### Step 7 — Evaluation and analysis
```bash
python compare.py exp/baseline/test.jsonl exp/rsm/test.jsonl
```
Report: corpus WER, confusion rate, 95% CIs, GPU time. Then from the per-query JSONL:
- reference-switching examples: same mixture, both queries, both systems;
- error analysis on `confused == true` rows (e.g. same-gender pairs; `SPEAKERS.TXT` has gender);
- ablation: retrain RSM with `--negative random`.
Optional: Libri3Mix; shorter (3–5 s) enrollments (needs extracting new x-vectors — not provided).

## 6. Things to decide or watch

- **Learning rate.** TS-Whisper's LoRA script uses `1e-3` (decayed ×0.1 after 5 epochs);
  the paper text says `1e-4` (that is for prompt tuning). `train.py` defaults to `1e-3`.
- **Both directions.** Each mixture appears twice in the manifest (target = speaker 1, then 2),
  so RSM is applied in both directions over an epoch, as the proposal requires.
- **"Skip when y_i = y_j".** Never happens in Libri2Mix (different utterances), but it is handled.
- **Text format.** Targets are lower-cased LibriSpeech text (same as TS-Whisper); both hypotheses
  and references go through Whisper's `EnglishTextNormalizer` before scoring.
- **Dev/test hygiene.** Tune only on `dev-clean`; run the test set once per final system.

## 7. Suggested timeline

| Week | Goal |
|---|---|
| 1 | Readings, GPU access, data built, zero-shot check |
| 2 | Baseline on 1k mixtures; λ/m pilot |
| 3 | Main runs at 5k–10k; random-negative ablation |
| 4 | Test evaluation, bootstrap, error analysis, write-up |
