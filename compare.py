"""Paired bootstrap comparison of two evaluate.py outputs (system B minus system A)."""
import argparse
import json

from tsasr.metrics import confusion_split, paired_bootstrap, summarize


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", help="baseline results JSONL")
    p.add_argument("b", help="RSM results JSONL")
    p.add_argument("--n_boot", type=int, default=10000)
    args = p.parse_args()
    a, b = load(args.a), load(args.b)
    print(json.dumps({"A": summarize(a), "B": summarize(b),
                      "B_minus_A": paired_bootstrap(a, b, args.n_boot),
                      "by_confusion": confusion_split(a, b, args.n_boot)}, indent=2))
