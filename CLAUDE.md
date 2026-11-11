# CS230 TS-ASR with Reference-Swap Margin (RSM)

Read `docs/WORKPLAN.md` before doing anything: it lists who runs which job, the dependencies, and the
exact commands. Background and pilot results are in `docs/RESULTS_1k.md`. FarmShare usage is in
`docs/RUNNING.md`.

Rules (agreed by the team):
- Baseline = RSM with `--rsm_lambda 0`: same data, seed, schedule, and greedy decoding.
- Choose λ, m, epochs, and the final setting on dev only. Test runs once per final system, by role C.
- Report only numbers we ran.
- Code changes go on a branch and then a PR. Never commit or push to `main`.
- Do not submit Slurm jobs, download data, or train unless the teammate asks for a specific task ID
  from `docs/WORKPLAN.md` that is assigned to them and whose dependencies are done.
