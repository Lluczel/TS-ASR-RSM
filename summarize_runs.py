"""Pick each run's epoch on dev and summarize runs grouped over seeds.

Selection rule (docs/RESULTS_1k.md 5.3): the epoch with the lowest corpus WER on the first 400 dev
queries, logged by train.py in exp/<run>/epochs.jsonl. Full-dev numbers come from
exp/<run>/<split>.jsonl written by evaluate.py for that epoch (select_eval.sbatch does both).

Runs that differ only in their trailing _s<seed> form one group, e.g. yl_rsm_l0.3_m0.5_1k_s1.

  python summarize_runs.py --best exp/yl_baseline_1k_s1           # prints epochN.pt
  python summarize_runs.py exp/*_1k* --baseline baseline_1k        # table + per-seed comparisons
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def best_epoch(run_dir, key="dev_corpus_wer"):
    epochs = [e for e in read_jsonl(Path(run_dir) / "epochs.jsonl") if key in e]
    if not epochs:
        raise SystemExit(f"{run_dir}: no '{key}' in epochs.jsonl")
    last = {}
    for e in epochs:  # a resumed run may log an epoch twice; keep the latest line
        last[e["epoch"]] = e
    return min(last.values(), key=lambda e: (e[key], e["epoch"]))


def group_name(run_dir):
    name = Path(run_dir).name
    name = re.sub(r"_s\d+$", "", name)
    return re.sub(r"^[a-z]{2}_", "", name)  # drop the owner prefix (yl_, mz_, jz_)


def seed_of(run_dir):
    m = re.search(r"_s(\d+)$", Path(run_dir).name)
    return int(m.group(1)) if m else None


def run_row(run_dir, split):
    best = best_epoch(run_dir)
    row = {"run": Path(run_dir).name, "group": group_name(run_dir), "seed": seed_of(run_dir),
           "epoch": best["epoch"], "sel_wer": best["dev_corpus_wer"],
           "sel_confusion": best.get("dev_confusion_rate")}
    full = Path(run_dir) / f"{split}.jsonl"
    if full.exists():
        from tsasr.metrics import summarize
        s = summarize(read_jsonl(full))
        row.update(full_wer=s["corpus_wer"], full_utt_wer=s["mean_utt_wer"], full_confusion=s["confusion_rate"])
    gap = Path(run_dir) / f"{split}_gap.jsonl"
    if gap.exists():
        by_epoch = {g["epoch"]: g for g in read_jsonl(gap)}
        if best["epoch"] in by_epoch:
            row["mean_gap"] = by_epoch[best["epoch"]]["mean_gap"]
    return row


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def fmt(v, pct=True):
    if v is None:
        return "--"
    if isinstance(v, tuple):
        m, s = v
        return f"{100 * m:.2f} ± {100 * s:.2f}" if pct else f"{m:.2f} ± {s:.2f}"
    return f"{100 * v:.2f}" if pct else f"{v:.2f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="exp/<run> directories")
    p.add_argument("--best", default=None, help="print the selected checkpoint of one run and exit")
    p.add_argument("--split", default="dev-500", help="full-dev results file name (without .jsonl)")
    p.add_argument("--baseline", default=None, help="group name to compare every other group against")
    p.add_argument("--n_boot", type=int, default=10000)
    args = p.parse_args()

    if args.best:
        print(f"epoch{best_epoch(args.best)['epoch']}.pt")
        return

    rows = [run_row(r, args.split) for r in args.runs if (Path(r) / "epochs.jsonl").exists()]
    print("| run | epoch | sel. WER | full WER | utt. WER | confusion | gap |")
    print("|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["group"], r["seed"] or 0)):
        print(f"| {r['run']} | {r['epoch']} | {fmt(r['sel_wer'])} | {fmt(r.get('full_wer'))} | "
              f"{fmt(r.get('full_utt_wer'))} | {fmt(r.get('full_confusion'))} | {fmt(r.get('mean_gap'), False)} |")

    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    print("\nMean ± std over seeds (full dev)\n")
    print("| group | runs | WER | utt. WER | confusion | gap |")
    print("|---|---|---|---|---|---|")
    for g, rs in sorted(groups.items()):
        print(f"| {g} | {len(rs)} | {fmt(mean_std([r.get('full_wer') for r in rs]))} | "
              f"{fmt(mean_std([r.get('full_utt_wer') for r in rs]))} | "
              f"{fmt(mean_std([r.get('full_confusion') for r in rs]))} | "
              f"{fmt(mean_std([r.get('mean_gap') for r in rs]), False)} |")

    if args.baseline:
        from tsasr.metrics import confusion_split, paired_bootstrap
        base = {r["seed"]: r for r in groups.get(args.baseline, [])}
        run_dir = {Path(r).name: r for r in args.runs}
        print(f"\nPaired bootstrap vs {args.baseline}, same seed (B minus A, points)\n")
        print("| group | seed | ΔWER [95% CI] | Δconfusion [95% CI] | ΔWER, neither confused [95% CI] |")
        print("|---|---|---|---|---|")
        pts = lambda x: f"{100 * x:+.2f}"
        ci = lambda c: f"[{pts(c[0])}, {pts(c[1])}]"
        for g, rs in sorted(groups.items()):
            if g == args.baseline:
                continue
            for r in sorted(rs, key=lambda r: r["seed"] or 0):
                a = base.get(r["seed"])
                fa = a and Path(run_dir[a["run"]]) / f"{args.split}.jsonl"
                fb = Path(run_dir[r["run"]]) / f"{args.split}.jsonl"
                if not (fa and fa.exists() and fb.exists()):
                    continue
                A, B = read_jsonl(fa), read_jsonl(fb)
                pb, cs = paired_bootstrap(A, B, args.n_boot), confusion_split(A, B, args.n_boot)
                nc = cs["neither_confused"]
                print(f"| {g} | {r['seed']} | {pts(pb['delta_wer'])} {ci(pb['delta_wer_95ci'])} | "
                      f"{pts(pb['delta_confusion'])} {ci(pb['delta_confusion_95ci'])} | "
                      f"{pts(nc['delta_wer'])} {ci(nc['delta_wer_95ci'])} |" if nc["queries"] else "")


if __name__ == "__main__":
    main()
