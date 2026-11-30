# Work plan after the milestone (for teammates and their Claude sessions)

This file says who runs which GPU job and when it may start. If you are a Claude session helping a
teammate, read this whole file and `CLAUDE.md` before you suggest or run anything. The plan follows
`docs/RESULTS_1k.md` §8. The code it needs is in PR #3 and PR #4.

## Roles
Agreed by the team. Each person uses their own initials as the run-name prefix (`<who>`).

| Role | Person | `<who>` | Focus |
|---|---|---|---|
| A | Joye Zhou | `jz` | 1k seed 1, λ sweep, 5k baseline |
| B | Yufei Liu (owns the shared data) | `yl` | 1k seed 2, random-negative ablation, 5k data, 5k RSM(0.3,0.5) |
| C | Minglang Zhou | `mz` | margin sweep, final candidate on 5k, all test evaluation, analysis code, result tables |

B is Yufei because 5k data must go in the shared directory `/scratch/users/liuyufei/tsasr-data`,
which only Yufei can write. Change the other rows freely, but keep every task below assigned to
exactly one person.

## Rules (from the proposal; do not change without the team)
1. **No duplicates.** Submit only the tasks assigned to your role. Before submitting, post the task ID
   and run names in the group chat. Run names are unique (`<who>_<system>_<1k|5k>_s<seed>`), so if
   `exp/<name>` already exists for someone, do not submit it again.
2. **Dev only for choices.** λ, m, epochs, and the final setting are chosen on dev. Only C runs test
   (T13), once per final system, after T11 is done.
3. **Same pipeline for every run.** Always submit through `scripts/farmshare/submit_phase.sh`. It uses
   `--amp` (bf16) and chains `select_eval.sbatch`, which picks the epoch by WER on the 400 selection
   queries and writes the full-dev results. Do not pass other flags.
4. **GitHub:** code changes go on a branch and then a PR. Never push to `main`.
5. **Report only numbers we ran.** Use the outputs in `exp/`, never estimates.
6. Always `DRY=1` first, check the printed names, then submit for real.

## Setup each person does once (after PR #3 and PR #4 are merged)
```bash
cd ~/TS-ASR-RSM && git checkout main && git pull && mkdir -p logs
export DATA=/scratch/users/liuyufei/tsasr-data     # shared data (read-only for A and C)
ls $DATA/manifests                                 # must list train-1000, dev-500, test-3000
```
`submit_phase.sh` passes `--export=ALL`, so `DATA` reaches the job. If `ls` says "Permission denied",
Yufei runs:
`chmod g+x,o+x /scratch/users/liuyufei && chmod -R g+rX,o+rX /scratch/users/liuyufei/tsasr-data`.

### Sharing results (each person, after each run finishes)
C has to read every run in one place. Each person publishes the small result files (not the `.pt`
checkpoints) to their own scratch, readable by the others:
```bash
R=/scratch/users/$USER/tsasr-results; mkdir -p $R && chmod g+x,o+x /scratch/users/$USER $R
rsync -a --exclude '*.pt' --exclude '*.tmp' ~/TS-ASR-RSM/exp/<run name> $R/ && chmod -R g+rX,o+rX $R
```
C then summarizes, for example:
`python summarize_runs.py /scratch/users/*/tsasr-results/*_1k_s* --baseline baseline_1k`

## Tasks and dependencies
A task can start once every task in its "after" column is done. "Done" means `exp/<run>/dev-500.jsonl`
exists, so `select_eval` finished, and the results were published as above.

| ID | Who | Task | After | GPU | Command |
|---|---|---|---|---|---|
| T0 | all | Review and merge PR #3, then PR #4; setup above | – | – | – |
| T1 | A | 1k seed 1: baseline + RSM(0.3, 0.5) | T0 | ~40 min | `SEEDS=1 ./scripts/farmshare/submit_phase.sh seeds <who>` |
| T2 | B | 1k seed 2: baseline + RSM(0.3, 0.5) | T0 | ~40 min | `SEEDS=2 ./scripts/farmshare/submit_phase.sh seeds yl` |
| T3 | B | 1k random-negative ablation (seed 1) | T0 | ~20 min | `./scripts/farmshare/submit_phase.sh random yl` |
| T4 | C | 1k margin sweep: λ=0.3, m ∈ {1.0, 2.0}, seed 1 | T0 | ~40 min | `./scripts/farmshare/submit_phase.sh margin <who>` |
| T5 | B | Generate 5k training data (login node, CPU, in tmux) | T0 | 0 | `NTRAIN=5000 ./scripts/farmshare/prepare_data.sh` |
| T6 | C | Summarize 1k seeds and margins; post the tables; group picks **M** | T1, T2, T4 | – | `summarize_runs.py ... --baseline baseline_1k` |
| T7 | A | 1k λ=0.1 at m=M, seed 1 | T6 | ~20 min | `./scripts/farmshare/submit_phase.sh single <who> rsm_l0.1_m0.5 0.1 0.5 1` (M = 0.5) |
| T8 | C | 1k λ=1.0 at m=M, seed 1 | T6 | ~20 min | `./scripts/farmshare/submit_phase.sh single <who> rsm_l1.0_m0.5 1.0 0.5 1` (M = 0.5) |
| T9 | C | Summarize all 1k runs; group picks final setting **F** = (λ_F, m_F) and at most one runner-up **G** | T3, T7, T8 | – | as T6 |
| T10a | A | 5k baseline, seed 1 | T5 | ~1.5 h | `NTRAIN=5000 ./scripts/farmshare/submit_phase.sh single <who> baseline 0 0.5 1` |
| T10b | B | 5k RSM(0.3, 0.5), seed 1 | T5 | ~1.5 h | `NTRAIN=5000 ./scripts/farmshare/submit_phase.sh single yl rsm_l0.3_m0.5 0.3 0.5 1` |
| T10c | C | 5k F (and G if chosen), seed 1. Skip F if F = (0.3, 0.5), since T10b covers it | T5, T9 | ~1.5–3 h | `NTRAIN=5000 ./scripts/farmshare/submit_phase.sh single <who> rsm_l<λ_F>_m<m_F> <λ_F> <m_F> 1` |
| T11 | C | Summarize 5k seed 1; group confirms F (or switches to G) | T10a–c | – | `summarize_runs.py ... --baseline baseline_5k` |
| T12a | A | 5k baseline + F, seed 2 | T11 | ~3 h | `single` twice, seed `2` |
| T12b | B | 5k baseline + F, seed 3 | T11 | ~3 h | `single` twice, seed `3` |
| T13 | C | **Test**: evaluate each final 5k run (baseline and F, seeds 1–3) once on `test-3000` | T12a, T12b | ~1 h | below |
| T14 | C | Analysis code: same/different gender, energy gap, length gap; reference-switch examples (branch + PR) | T0 (CPU, any time) | – | – |
| T15 | C | Final tables and figures (dev and test, mean ± std over 3 seeds, bootstrap) | T13, T14 | – | – |
| T16 | all | Final report: A writes method and sweeps, B data and 5k runs, C results and analysis | T15 | – | – |

### Purpose of each task
- **T0**: everyone runs the same merged code and reads the same shared data.
- **T1, T2**: repeat baseline vs RSM(0.3, 0.5) on new seeds, to check that the 1k gain is stable and
  not one lucky run (seed 42 was the milestone pilot).
- **T3**: ablation. Negatives from a random speaker instead of the other speaker in the same mixture,
  to test whether the in-mixture interferer is what makes RSM work.
- **T4**: margin sweep at λ=0.3, to see how sensitive RSM is to m and to choose M.
- **T5**: build the larger 5k training set for the final experiments.
- **T6**: first decision point. Compare seeds and margins on dev and fix M.
- **T7, T8**: λ sweep at m=M (weaker and stronger RSM), to see how sensitive RSM is to λ.
- **T9**: second decision point. Choose the final setting F (and at most one runner-up G) on dev.
- **T10a, T10b**: 5k baseline vs 5k RSM(0.3, 0.5), seed 1. Tests whether the gain holds with 5× more
  training data. Both settings are fixed in advance, so they do not depend on F and may start once T5
  is done.
- **T10c**: 5k run of F (and G), when F is not (0.3, 0.5).
- **T11**: confirm F on 5k dev before spending more GPU on seeds.
- **T12a, T12b**: seeds 2 and 3 of the final 5k baseline and F, for mean ± std over 3 seeds.
- **T13**: the only test-set evaluation, once per final run, with the epoch chosen on dev. Gives the
  unbiased numbers for the report.
- **T14**: analysis code. Where RSM helps (gender pair, loudness gap, length gap) and qualitative
  reference-switch examples.
- **T15**: final tables and figures. **T16**: final report.

T13: for each final run, use the epoch already chosen on dev (`summarize_runs.py --best exp/<run>`):
```bash
sbatch --export=ALL,DATA=$DATA,NAME=<run>,CKPT=$(python summarize_runs.py --best exp/<run>),SPLIT=test-3000 scripts/farmshare/eval.sbatch
```
Run this only from the account that trained `<run>`, or after copying its checkpoint. If C does not
have a run's checkpoints, the owner of the run submits that one line, and C tracks that each final
run is evaluated on test exactly once.

T14/T15: `analyze.py` reports corpus WER and confusion of the baseline (A) and RSM (B) per group of
queries: same or different sex, target-to-interferer energy ratio (TIR), length ratio, and x-vector
similarity of the two speakers. It also shows how each mixture's two outputs change when the reference
is switched (correct, collapse to one speaker, or swapped), and prints reference-switch examples. Give
one results file per seed for each system; seeds are pooled and paired by the `_s<seed>` run name. It
uses CPU only, so run it on a login node:
```bash
R=/scratch/users/*/tsasr-results
python analyze.py --data $DATA --a $R/*_baseline_1k_s*/dev-500.jsonl \
  --b $R/*_rsm_l0.3_m0.5_1k_s*/dev-500.jsonl --examples 3 --out analysis/dev_1k.json
```
`--data` locates `SPEAKERS.TXT`, the source flacs and the LibriMix metadata of the split. A grouping
whose inputs are missing is skipped and the output says `SKIPPED`. The TIR grouping needs the source
flacs, and the dev-clean and test-clean flacs were purged from scratch in November (`SPEAKERS.TXT` may
be too). Before the final analysis, Yufei re-downloads them:
`cd $DATA && rm -rf LibriSpeech/dev-clean LibriSpeech/test-clean && ~/TS-ASR-RSM/scripts/download_data.sh .`
For test (T15), pass the T13 outputs; `--data` then picks `libri2mix_test-clean.csv`.

## Parallel schedule at a glance
```
Round 1 (T0 done):   A: T1        B: T2, T3, T5(CPU)     C: T4, T14(CPU)
Round 2 (T6 done):   A: T7        B: T5 continues        C: T8
Round 3 (T9 done):   A: T10a      B: T10b (both may start after T5)   C: T10c
Round 4 (T11 done):  A: T12a      B: T12b                C: T14/T15 prep
Round 5 (T12 done):  C: T13 → T15 → everyone: T16
```
GPU total is about 15 h, split roughly evenly. Wall time depends mostly on the Slurm queue.

## Status
Update this list in a PR, or in the group chat, when a task is done.
- [x] T0  - [x] T1  - [x] T2  - [x] T3  - [x] T4  - [x] T5  - [x] T6  - [x] T7  - [x] T8
- [x] T9  - [x] T10a - [x] T10b - [x] T10c (skipped) - [x] T11 - [x] T12a - [x] T12b - [x] T13
- [x] T14 - [x] T15 - [ ] T16

### Results so far (dev-500, full dev, epoch picked on the 400 selection queries)
1k source: `summarize_runs.py /scratch/users/*/tsasr-results/*_1k_s* --baseline baseline_1k`; files in
`/scratch/users/liuyufei/tsasr-results` (yl), `/scratch/users/mlzhou/tsasr-results` (mz) and
`/scratch/users/zhoyi/tsasr-results` (jz).
`gap` is the mean dev score gap q(y_i | x, r_i) − q(y_i | x, r_j) at the selected epoch, in nats/token.

| run | epoch | sel. WER | full WER | utt. WER | confusion | gap |
|---|---|---|---|---|---|---|
| jz_baseline_1k_s1 | 8 | 29.26 | 29.83 | 33.70 | 14.10 | 0.51 |
| yl_baseline_1k_s2 | 9 | 23.47 | 24.01 | 27.22 | 9.00 | 0.72 |
| yl_baseline_1k_s3 | 9 | 30.47 | 31.06 | 36.50 | 16.10 | 0.45 |
| jz_rsm_l0.3_m0.5_1k_s1 | 9 | 21.57 | 22.62 | 26.35 | 7.70 | 2.42 |
| yl_rsm_l0.3_m0.5_1k_s2 | 6 | 20.54 | 21.02 | 24.09 | 5.80 | 1.84 |
| yl_rsm_l0.3_m0.5_1k_s3 | 8 | 21.87 | 22.34 | 26.01 | 6.80 | 3.01 |
| yl_rsm_l0.3_m0.5_rand_1k_s1 | 8 | 30.59 | 30.55 | 34.97 | 14.60 | 2.29 |
| mz_rsm_l0.3_m1.0_1k_s1 | 7 | 20.66 | 20.96 | 25.34 | 6.30 | 3.85 |
| yl_rsm_l0.3_m1.0_1k_s2 | 6 | 19.42 | 20.73 | 24.07 | 5.80 | 3.21 |
| yl_rsm_l0.3_m1.0_1k_s3 | 7 | 25.68 | 25.49 | 30.10 | 10.30 | 3.78 |
| mz_rsm_l0.3_m2.0_1k_s1 | 8 | 22.43 | 24.92 | 29.51 | 8.40 | 4.15 |
| mz_rsm_l1.0_m0.5_1k_s1 | 6 | 21.65 | 21.76 | 25.24 | 7.30 | 2.24 |
| yl_rsm_l0.1_m0.5_1k_s1 | 6 | 20.52 | 21.60 | 25.86 | 7.30 | 1.82 |

Mean ± std over seeds (full dev):

| group | runs | WER | utt. WER | confusion | gap |
|---|---|---|---|---|---|
| baseline_1k | 3 | 28.30 ± 3.76 | 32.47 ± 4.76 | 13.07 ± 3.66 | 0.56 ± 0.14 |
| rsm_l0.3_m0.5_1k | 3 | 21.99 ± 0.85 | 25.49 ± 1.22 | 6.77 ± 0.95 | 2.42 ± 0.58 |
| rsm_l0.3_m1.0_1k | 3 | 22.39 ± 2.69 | 26.50 ± 3.18 | 7.47 ± 2.47 | 3.61 ± 0.35 |
| rsm_l0.3_m2.0_1k | 1 | 24.92 | 29.51 | 8.40 | 4.15 |
| rsm_l0.3_m0.5_rand_1k | 1 | 30.55 | 34.97 | 14.60 | 2.29 |
| rsm_l1.0_m0.5_1k | 1 | 21.76 | 25.24 | 7.30 | 2.24 |
| rsm_l0.1_m0.5_1k | 1 | 21.60 | 25.86 | 7.30 | 1.82 |

Paired bootstrap, RSM(0.3, 0.5) minus baseline (points):
- seed 1 (T1): ΔWER −7.21 [−9.50, −4.96], Δconfusion −6.40 [−8.50, −4.30], ΔWER on queries neither
  system confuses +0.02 [−0.66, +0.71].
- seed 2: ΔWER −2.99 [−4.85, −1.16], Δconfusion −3.20 [−4.90, −1.50], ΔWER on queries neither system
  confuses +0.00 [−0.83, +0.87].
- seed 3: ΔWER −8.72 [−11.01, −6.49], Δconfusion −9.30 [−11.40, −7.20], ΔWER on queries neither system
  confuses −0.08 [−0.82, +0.68].

m=1.0 minus m=0.5 (λ=0.3), same seed (points), from `summarize_runs.py ... --baseline rsm_l0.3_m0.5_1k`:

| seed | ΔWER [95% CI] | Δconfusion [95% CI] |
|---|---|---|
| 1 | −1.66 [−3.10, −0.20] | −1.40 [−2.90, +0.10] |
| 2 | −0.29 [−1.86, +1.27] | +0.00 [−1.60, +1.60] |
| 3 | +3.16 [+1.51, +4.88] | +3.50 [+1.90, +5.20] |

m=1.0 is better at seed 1, equal at seed 2, and worse at seed 3, so it has no consistent advantage over
m=0.5; its mean WER is slightly higher and its spread over seeds three times larger (2.69 vs 0.85).
This supports M = 0.5 (T6). m=1.0 has the larger gap (3.61 vs 2.42) without lower WER, like m=2.0 and
the random negatives: a larger mean gap does not by itself mean fewer confusions.

All three seeds favour RSM(0.3, 0.5), and in each the whole gain comes from fewer confusions. RSM lands
at 21–23% WER on every seed, while the baseline varies more (24.01–31.06). The random-negative run (seed 1,
30.55 / 14.60) is no different from the seed-1 baseline (29.83 / 14.10): random negatives minus
baseline, ΔWER +0.72 [−1.49, +2.94], Δconfusion +0.50 [−1.40, +2.40], and +1.16 [+0.36, +2.04] on
queries neither system confuses (`compare.py`). At the same seed,
same-mixture negatives give ΔWER −7.21, so the gain needs the in-mixture interferer as the negative (T3).

1k analysis, baseline vs RSM(0.3, 0.5), seeds 1 and 2 pooled (`analyze.py`, T14; 1,000 queries per
seed; output in `~/TS-ASR-RSM/analysis/dev_1k_s1s2.json` on yl's account). `share` = fraction of the
baseline's confusions in the group. WER / confusion in %, Δ in points with the paired-bootstrap 95% CI.

| group | queries | share | WER A → B | ΔWER [95% CI] | conf. A → B | Δconf. per seed |
|---|---|---|---|---|---|---|
| all queries | 1000 | 100.0 | 26.92 → 21.82 | −5.10 [−6.70, −3.56] | 11.55 → 6.75 | −6.4 / −3.2 |
| same sex | 476 | 92.6 | 40.16 → 28.73 | −11.43 [−14.17, −8.73] | 22.48 → 11.76 | −14.1 / −7.4 |
| different sex | 524 | 7.4 | 15.21 → 15.70 | +0.50 [−0.60, +1.66] | 1.62 → 2.19 | +0.6 / +0.6 |
| target F / interferer M | 262 | 2.6 | 14.27 → 16.78 | +2.51 [+0.89, +4.42] | 1.15 → 4.01 | +4.2 / +1.5 |
| target quieter (< −3 dB) | 244 | 24.2 | 39.17 → 32.20 | −6.97 [−11.47, −2.97] | 11.48 → 5.12 | −7.4 / −5.3 |
| target louder (> +3 dB) | 244 | 24.2 | 18.26 → 14.17 | −4.10 [−7.05, −1.31] | 11.48 → 6.56 | −7.0 / −2.9 |
| x-vector cos, least similar third | 332 | 0.4 | 12.74 → 12.82 | +0.07 [−0.61, +0.74] | 0.15 → 0.00 | −0.3 / +0.0 |
| x-vector cos, most similar third | 332 | 79.2 | 45.30 → 33.25 | −12.05 [−15.55, −8.71] | 27.56 → 16.42 | −13.3 / −9.0 |

Mixture outcomes (both seeds): collapse (both outputs follow one speaker) 21.3% → 13.1% of mixtures,
swapped 0.9% → 0.2%; collapses follow the louder or the longer speaker about half the time in both
systems (48–52%). Runaway outputs (> 2× the reference's words) per seed: 16.5 → 8.5. The F/M row is one
of four gender pairs with 262 queries, so treat it as an observation, not a finding. Rerun on the final
5k runs for T15.

Margin sweep (T4, seed 1), m=2.0 minus m=1.0 (`compare.py`, points): ΔWER +3.97 [+1.37, +7.16],
Δconfusion +2.10 [+0.60, +3.60], ΔWER on queries neither run confuses +0.02 [−0.83, +0.89]; only
m=1.0 confused 23 queries, only m=2.0 44, both 40. At seed 1, m=2.0 is worse than m=1.0, and the whole
difference comes from confusions. A larger mean gap did not mean fewer confusions (m=2.0 has the largest
gap). With T1 done, all seed-1 runs are in the table above (m=0.5: 22.62 / 7.70); M is chosen in T6.

T6 (done): **M = 0.5**, the margin for T7 and T8. Basis: the per-seed m=1.0 vs m=0.5 comparison above,
and m=2.0 minus m=0.5 at seed 1 (`compare.py`, points): ΔWER +2.31 [−0.36, +5.58], Δconfusion +0.70
[−0.80, +2.20], ΔWER on queries neither run confuses +0.02 [−0.82, +0.92]; only m=0.5 confused 30
queries, only m=2.0 37, both 47. m=2.0 is not better than m=0.5 and is worse than m=1.0 at seed 1, so it was not
run on more seeds. For T9: T7 and T8 have one seed each, so compare them with `jz_rsm_l0.3_m0.5_1k_s1`
(same seed). The m=1.0 runs show that a significant one-seed difference can reverse at another seed
(−1.66 at seed 1, +3.16 at seed 3), because the bootstrap CI covers dev sampling but not training seeds.

T8 (done): λ=1.0 at m=0.5, seed 1 (`mz_rsm_l1.0_m0.5_1k_s1`, points). Minus the seed-1 baseline: ΔWER
−8.07 [−10.30, −5.88], Δconfusion −6.80 [−8.80, −4.80], ΔWER on queries neither system confuses −0.46
[−1.14, +0.21]. Minus λ=0.3 (`jz_rsm_l0.3_m0.5_1k_s1`, `compare.py`): ΔWER −0.86 [−2.54, +0.85],
Δconfusion −0.40 [−2.00, +1.20]; only λ=0.3 confused 40 queries, only λ=1.0 36, both 37. At seed 1,
λ=1.0 is no different from λ=0.3, and a larger λ did not hurt the queries neither system confuses.
Its mean gap is not larger (2.24 vs 2.42). A possible reason, not tested: at m=0.5 the hinge is zero
once the gap exceeds 0.5, which 88.3% of dev queries already do at the selected epoch (epoch 6), so a
larger λ changes the loss of few pairs.

T7 (done): λ=0.1 at m=0.5, seed 1 (`yl_rsm_l0.1_m0.5_1k_s1`, points). Minus the seed-1 baseline: ΔWER
−8.23 [−10.51, −6.00], Δconfusion −6.80 [−8.90, −4.80], ΔWER on queries neither system confuses −0.32
[−1.01, +0.38]. Minus λ=0.3 (`jz_rsm_l0.3_m0.5_1k_s1`, `compare.py`): ΔWER −1.01 [−2.77, +0.72],
Δconfusion −0.40 [−2.00, +1.20], ΔWER on queries neither confuses −0.48 [−1.08, +0.10]; only λ=0.3
confused 38 queries, only λ=0.1 34, both 39. Minus λ=1.0 (`mz_rsm_l1.0_m0.5_1k_s1`): ΔWER −0.15
[−1.89, +1.56], Δconfusion +0.00 [−1.60, +1.60]. At seed 1 the three λ values (0.1, 0.3, 1.0) at m=0.5
are not distinguishable from each other, and all three beat the baseline by 7–8 points. The mean gap
grows with λ from 0.1 to 0.3 (1.82 vs 2.42) but not beyond (2.24 at λ=1.0). With all 1k runs in, T9 can
pick F.

T9 (done): **F = (λ=0.3, m=0.5)**, no runner-up G. No λ (T7, T8) or m (T4, T6) beats (0.3, 0.5)
consistently: the only significant win, m=1.0 on WER at seed 1, reverses at seed 3. (0.3, 0.5) and
(0.3, 1.0) are the two settings with three seeds; both beat the baseline at every seed, and (0.3, 0.5)
has the lower mean WER (21.99 vs 22.39) and a third of the spread over seeds (± 0.85 vs ± 2.69). T10b
already ran F on 5k, so T10c is skipped. G = (0.3, 1.0) was considered for 5k and not chosen (see T11).

5k (T10a, T10b, T12a, T12b). Source: `summarize_runs.py` on the 5k run directories
(`/scratch/users/*/tsasr-results/*_5k_s*`).

| run | epoch | sel. WER | full WER | utt. WER | confusion | gap |
|---|---|---|---|---|---|---|
| jz_baseline_5k_s1 | 5 | 15.11 | 15.39 | 17.55 | 4.30 | 2.60 |
| jz_baseline_5k_s2 | 8 | 15.47 | 16.32 | 18.97 | 4.60 | 2.41 |
| yl_baseline_5k_s3 | 9 | 14.85 | 15.86 | 18.05 | 4.70 | 2.10 |
| yl_rsm_l0.3_m0.5_5k_s1 | 6 | 14.15 | 15.17 | 16.93 | 3.80 | 3.48 |
| jz_rsm_l0.3_m0.5_5k_s2 | 6 | 15.33 | 15.40 | 17.53 | 4.20 | 3.13 |
| yl_rsm_l0.3_m0.5_5k_s3 | 8 | 14.73 | 15.64 | 18.10 | 3.90 | 2.56 |

Paired bootstrap, RSM(0.3, 0.5) minus baseline, 5k seed 1 (T10b vs T10a, points): ΔWER −0.23
[−2.06, +2.03], Δconfusion −0.50 [−1.70, +0.70], ΔWER on queries neither system confuses −0.41
[−0.99, +0.24]. At 5k and seed 1, neither difference is significant. The 5k baseline already has a
large gap (2.60 vs 0.51 at 1k seed 1) and few confusions (4.30%), which fits the hypothesis in
`RESULTS_1k.md` 7.2.3 that the baseline catches up with more data. One seed and one setting only;
F on 5k (T10c) and T11 decide.

T12b (done): F = RSM(0.3, 0.5), 5k seed 3 (`yl_rsm_l0.3_m0.5_5k_s3`). Minus the seed-3 baseline
(points): ΔWER −0.22 [−1.37, +0.90], Δconfusion −0.80 [−2.00, +0.30], ΔWER on queries neither system
confuses +0.18 [−0.36, +0.72]. Not significant, the same direction and size as seed 1. Over seeds 1 and
3 (mean ± std, full dev): baseline 15.63 ± 0.33 WER, 4.50 ± 0.28 confusion; RSM 15.40 ± 0.34 WER,
3.85 ± 0.07 confusion. At both seeds RSM has fewer confusions (−0.50, −0.80) and nearly the same WER,
but no single-seed CI excludes zero. Seed 2 (T12a) completes the three seeds.

T12a (done): baseline and F, 5k seed 2 (`jz_baseline_5k_s2`, `jz_rsm_l0.3_m0.5_5k_s2`). Minus the seed-2
baseline (points): ΔWER −0.92 [−2.22, +0.36], Δconfusion −0.40 [−1.50, +0.60], ΔWER on queries neither
system confuses −0.70 [−1.20, −0.21].

5k over three seeds (`summarize_runs.py /scratch/users/*/tsasr-results/*_5k_s* --baseline baseline_5k`,
mean ± std, full dev):

| group | runs | WER | utt. WER | confusion | gap |
|---|---|---|---|---|---|
| baseline_5k | 3 | 15.86 ± 0.46 | 18.19 ± 0.72 | 4.53 ± 0.21 | 2.37 ± 0.25 |
| rsm_l0.3_m0.5_5k | 3 | 15.40 ± 0.24 | 17.52 ± 0.59 | 3.97 ± 0.21 | 3.06 ± 0.46 |

At all three seeds RSM has lower WER (−0.23, −0.92, −0.22) and fewer confusions (−0.50, −0.40, −0.80),
but no single-seed CI on ΔWER or Δconfusion excludes zero. Seed 2 is the only seed where ΔWER on queries
neither system confuses has a CI below zero (seeds 1 and 3: −0.41, +0.18), so that is an observation, not
a pattern. The gain shrinks from 1k (−6.31 points WER, mean over three seeds) to 5k (−0.46, difference of the three-seed means above).
Whether the 5k confusion gain holds is for T13 (test, paired bootstrap) to settle.

T11 (done): F is confirmed for T12, without G. The 5k seed-1 comparison above is the T11 summary. Two
further checks at 5k seed 1:
- Share of dev queries with gap ≥ 0.5 / ≥ 1.0 at the selected epoch (`dev-500_gap.jsonl`): baseline
  85.3% / 69.7% (epoch 5), RSM(0.3, 0.5) 94.3% / 90.2% (epoch 6). The baseline already meets the
  margin on most queries without RSM, so a larger m (G = (0.3, 1.0)) would also be met on most queries.
  RSM raises these shares without fewer confusions, as at 1k: a larger gap is not fewer confusions.
- `analyze.py` (output in `~/TS-ASR-RSM/analysis/dev_5k_s1.json` on mz's account): the baseline's
  remaining confusions are in the same groups as at 1k (93.0% same sex, 86.0% in the most similar
  x-vector third). Collapse falls from 8.2% to 7.6% of mixtures. Only target F / interferer F shows a
  Δconfusion CI below zero (−3.33 [−6.67, −0.41]), one group of many at one seed, so an observation.
The two 5k baselines differ by 0.47 WER points (15.39 vs 15.86), against 7.05 at 1k (24.01 to 31.06), so
three 5k seeds (T12) should tell whether RSM still helps at 5k. If not, the result is that the RSM gain
shrinks as training data grows (1k: −6.31 points WER, mean over three seeds).

### Test results (T13, test-3000: 3,000 mixtures, 6,000 queries)
T13 (done): each final 5k run was evaluated once on `test-3000` with the epoch chosen on dev (Slurm jobs
2024085–2024090, on mz's account from copies of the owners' checkpoints). Source:
`summarize_runs.py /scratch/users/mlzhou/tsasr-results/test/*_5k_s* --split test-3000 --baseline baseline_5k`.
These copies are kept in `tsasr-results/test/`, outside the `tsasr-results/*_5k_s*` glob, so the dev
summaries above do not list each run twice. The gap was not scored on test.

| run | epoch | sel. WER | test WER | utt. WER | confusion |
|---|---|---|---|---|---|
| jz_baseline_5k_s1 | 5 | 15.11 | 18.92 | 21.66 | 6.40 |
| jz_baseline_5k_s2 | 8 | 15.47 | 18.42 | 21.91 | 6.20 |
| yl_baseline_5k_s3 | 9 | 14.85 | 18.76 | 22.20 | 6.57 |
| yl_rsm_l0.3_m0.5_5k_s1 | 6 | 14.15 | 17.09 | 20.22 | 5.37 |
| jz_rsm_l0.3_m0.5_5k_s2 | 6 | 15.33 | 18.32 | 21.93 | 6.43 |
| yl_rsm_l0.3_m0.5_5k_s3 | 8 | 14.73 | 18.45 | 21.54 | 5.30 |
| **baseline_5k** (mean ± std, 3 seeds) | | | 18.70 ± 0.26 | 21.92 ± 0.27 | 6.39 ± 0.18 |
| **rsm_l0.3_m0.5_5k** (mean ± std, 3 seeds) | | | 17.95 ± 0.75 | 21.23 ± 0.89 | 5.70 ± 0.64 |

Minus the same-seed baseline (points, paired bootstrap over test mixtures):

| seed | ΔWER [95% CI] | Δconfusion [95% CI] | ΔWER, neither confused [95% CI] |
|---|---|---|---|
| 1 | −1.83 [−2.65, −1.07] | −1.03 [−1.57, −0.52] | −0.89 [−1.56, −0.36] |
| 2 | −0.10 [−0.85, +0.70] | +0.23 [−0.32, +0.78] | −0.06 [−0.41, +0.38] |
| 3 | −0.31 [−1.14, +0.63] | −1.27 [−1.83, −0.73] | +0.50 [+0.06, +1.08] |

RSM has lower test WER at all three seeds (−1.83, −0.10, −0.31). The difference of the three-seed means
is −0.75 WER and −0.69 confusion (dev: −0.46 and −0.56). Only seed 1 has a ΔWER CI that excludes zero.
Confusion falls at seeds 1 and 3 with CIs below zero (−1.03, −1.27); seed 2 shows no difference. At
seed 3 fewer confusions come with a higher WER on queries neither system confuses (+0.50), while at
seed 1 that WER also falls (−0.89). The CIs cover test sampling, not training-seed variance, and RSM's
spread over seeds (0.75) is about three times the baseline's (0.26). So at 5k, RSM gives a small mean
gain on test, mostly from fewer confusions, and the size of the gain depends on the seed. Test WER is
about 3 points above dev for both systems (another set of speakers), so compare differences, not
levels, across splits.

### Test analysis (T15)
T15 (done): `analyze.py` on the six T13 outputs, baseline vs RSM(0.3, 0.5), seeds 1–3 pooled (6,000
queries per seed; output in `~/TS-ASR-RSM/analysis/test_5k.json` and `test_5k.txt` on mz's account).
All groupings ran, TIR included, so the dev-clean/test-clean flacs did not need re-downloading. `share` =
fraction of the baseline's confusions in the group. WER / confusion in %, Δ in points with the
paired-bootstrap 95% CI (mixtures resampled with all seeds of a mixture kept together, so the CI covers
test sampling only).

```bash
python analyze.py --data $DATA --a exp/*_baseline_5k_s*/test-3000.jsonl \
  --b exp/*_rsm_l0.3_m0.5_5k_s*/test-3000.jsonl --examples 3 --out analysis/test_5k.json
```

| group | queries | share | WER A → B | ΔWER [95% CI] | conf. A → B | Δconf. [95% CI] | Δconf. per seed |
|---|---|---|---|---|---|---|---|
| all queries | 6000 | 100.00 | 18.70 → 17.95 | −0.75 [−1.23, −0.25] | 6.39 → 5.70 | −0.69 [−1.03, −0.37] | −1.0 / +0.2 / −1.3 |
| same sex | 2972 | 93.65 | 26.56 → 24.94 | −1.62 [−2.49, −0.72] | 12.08 → 10.52 | −1.56 [−2.21, −0.91] | −2.3 / +0.2 / −2.6 |
| different sex | 3028 | 6.35 | 10.85 → 10.98 | +0.13 [−0.27, +0.53] | 0.80 → 0.97 | +0.17 [−0.03, +0.37] | +0.2 / +0.3 / +0.0 |
| target F / interferer F | 1634 | 49.04 | 26.34 → 25.53 | −0.82 [−2.16, +0.55] | 11.51 → 10.30 | −1.20 [−2.10, −0.35] | −2.7 / +0.4 / −1.3 |
| target M / interferer M | 1338 | 44.61 | 26.83 → 24.23 | −2.60 [−3.68, −1.56] | 12.78 → 10.79 | −1.99 [−2.94, −1.07] | −1.8 / −0.1 / −4.1 |
| target quieter (< −3 dB) | 1535 | 29.48 | 29.59 → 27.92 | −1.68 [−2.87, −0.56] | 7.36 → 6.49 | −0.87 [−1.56, −0.17] | −0.7 / +0.1 / −2.0 |
| within ±3 dB | 2930 | 48.35 | 18.42 → 18.11 | −0.32 [−1.04, +0.45] | 6.33 → 5.85 | −0.48 [−0.98, +0.00] | −0.4 / +0.3 / −1.3 |
| target louder (> +3 dB) | 1535 | 22.17 | 12.63 → 11.81 | −0.83 [−1.60, −0.03] | 5.54 → 4.63 | −0.91 [−1.54, −0.28] | −2.6 / +0.3 / −0.5 |
| target longer (> 1.5x words) | 1665 | 28.26 | 13.83 → 12.55 | −1.28 [−2.02, −0.56] | 6.51 → 5.23 | −1.28 [−1.96, −0.64] | −2.6 / −0.4 / −0.8 |
| x-vector cos, most similar third | 1996 | 74.52 | 29.20 → 27.33 | −1.88 [−3.05, −0.65] | 14.31 → 12.29 | −2.02 [−2.86, −1.22] | −2.8 / −0.3 / −3.0 |
| x-vector cos, middle third | 2024 | 23.22 | 16.35 → 15.97 | −0.38 [−1.05, +0.30] | 4.40 → 4.20 | −0.20 [−0.74, +0.31] | −0.4 / +0.6 / −0.7 |
| x-vector cos, least similar third | 1980 | 2.26 | 10.30 → 10.35 | +0.04 [−0.43, +0.42] | 0.44 → 0.59 | +0.15 [−0.03, +0.35] | +0.1 / +0.4 / −0.1 |

Other rows of the output: target F / interferer M Δconf. +0.13 [−0.18, +0.46], target M / interferer F
+0.20 [−0.07, +0.46], target shorter (< 1/1.5x words) −0.48 [−1.14, +0.18], similar length −0.45
[−0.94, +0.02].

Mixture outcomes (all seeds): collapse 11.80% → 10.78% of mixtures, swapped 0.49% → 0.31%; collapses
follow the louder speaker 57.5% / 57.7% and the longer one 52.3% / 55.5% of the time (A / B). Output
checks per seed: confusions 383.3 → 342.0, weak confusions 68.0 → 66.0, runaway outputs 57.3 → 54.3
(share of word errors 8.22% → 9.25%), WER on the remaining queries 17.25 → 16.38. Seed-1 examples:
154 mixtures where only A confuses, 102 where only B does, 214 where both do.

As at 1k and on 5k dev seed 1, the baseline's remaining confusions are almost all same sex (93.65%)
and in the most similar x-vector third (74.52%), and these are the groups where RSM lowers confusion
(−1.56, −2.02). Different-sex and least-similar pairs are almost never confused and do not change.
Confusion falls both when the target is quieter and when it is louder, so the gain is not tied to one
TIR range, and RSM does not change which speaker a collapse follows. Pooled over seeds, the CIs on all
queries exclude zero, but seed 2 shows no gain in any group, so this does not remove the seed
dependence found in T13. The gain in WER is not from fewer runaway outputs (57.3 → 54.3); WER on the
remaining queries also falls. The F/F, M/M, and length rows are a few groups of many, so they are
observations. The final tables for the report: 1k dev (T1, T2, T4, T7, T8, T3), 5k dev and test (T12,
T13), per-seed bootstrap, and this analysis.

## Notes for Claude sessions
- Do not submit Slurm jobs, download data, or start training unless the teammate asks you to run
  a specific task ID from this file that is assigned to their role and whose dependencies are done.
- When a teammate asks "what should I do next?", find their role, list the tasks whose dependencies
  are done and that are not yet in the status list, and give the exact command with their `<who>`.
- The pilot runs from the milestone (seed 42) count as a third 1k seed only if their names follow
  `<who>_<system>_1k_s42` and their results are published. Otherwise compare the new seeds 1 and 2.
- Never select anything on `test-3000`. `select_eval.sbatch` refuses test splits on purpose.
