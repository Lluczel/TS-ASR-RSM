"""Teacher-forced score gap on a manifest, for any checkpoint (baseline or RSM).

For each query, q(y_i | x, r) is the mean log-prob over text tokens (tsasr.rsm.transcript_score),
scored once with the true reference r_i and once with the interferer's reference r_j:

  gap = q(y_i | x, r_i) - q(y_i | x, r_j)

train.py logs this gap only when RSM is on. Scoring every epoch checkpoint of both systems on the
same dev queries shows whether RSM widens the gap beyond what CE alone learns.

  python score_gap.py --manifest dev.jsonl --ckpts exp/base/epoch*.pt --out exp/base/dev_gap.jsonl
"""
import argparse
import json
import re

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from whisper.tokenizer import get_tokenizer

from tsasr.data import TSASRDataset, collate, load_manifest
from tsasr.model import TSWhisper
from tsasr.rsm import transcript_score


@torch.no_grad()
def score_gaps(model, loader, device, amp=False):
    """Per-query (q_target, q_interf) under the true and the swapped reference."""
    model.eval()
    device_type = torch.device(device).type
    q_t, q_j = [], []
    for b in tqdm(loader, desc="score"):
        b = {k: v.to(device) for k, v in b.items()}
        B = b["mel"].size(0)
        mel = torch.cat([b["mel"], b["mel"]])
        xvec = torch.cat([b["xvec"], b["neg_xvec"]])
        y_in = torch.cat([b["y_in"], b["y_in"]])
        with torch.autocast(device_type, dtype=torch.bfloat16, enabled=amp):
            logits = model(mel, xvec, y_in).float()
        q_t += transcript_score(logits[:B], b["y_out"], b["text_mask"]).tolist()
        q_j += transcript_score(logits[B:], b["y_out"], b["text_mask"]).tolist()
    return q_t, q_j


def summarize_gaps(gaps, margins=(0.5, 1.0, 2.0)):
    g = np.asarray(gaps, dtype=float)
    out = {"queries": len(g), "mean_gap": float(g.mean()), "median_gap": float(np.median(g)),
           "frac_gap_positive": float((g > 0).mean())}
    out.update({f"frac_gap_ge_{m}": float((g >= m).mean()) for m in margins})
    return out


def epoch_of(path):
    m = re.search(r"epoch(\d+)\.pt$", path)
    return int(m.group(1)) if m else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--ckpts", nargs="+", required=True, help="one or more epochN.pt files")
    p.add_argument("--model", default="small")
    p.add_argument("--out", required=True, help="summary JSONL, one line per checkpoint")
    p.add_argument("--per_query", default=None, help="optional per-query JSONL (last checkpoint only)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_queries", type=int, default=None)
    p.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    records = load_manifest(args.manifest)[: args.max_queries]
    tok = get_tokenizer(multilingual=True, language="en", task="transcribe")
    ds = TSASRDataset(records, tok, negative="same_mixture")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate,
                        num_workers=args.num_workers)
    model = TSWhisper(args.model, device=args.device)
    ckpts = sorted(args.ckpts, key=lambda c: (epoch_of(c) is None, epoch_of(c) or 0, c))

    with open(args.out, "w") as f:
        for ckpt in ckpts:
            _, unexpected = model.load_state_dict(torch.load(ckpt, map_location=args.device), strict=False)
            assert not unexpected, unexpected
            q_t, q_j = score_gaps(model, loader, args.device, args.amp)
            # Identical-text pairs are skipped by RSM in training, so report the gap without them too.
            gaps = [a - b for a, b, r in zip(q_t, q_j, records) if r["text"] != r["interf_text"]]
            summary = {"ckpt": ckpt, "epoch": epoch_of(ckpt), "mean_q_target": float(np.mean(q_t)),
                       "mean_q_interf": float(np.mean(q_j)), **summarize_gaps(gaps)}
            print(json.dumps(summary))
            f.write(json.dumps(summary) + "\n")
            f.flush()

    if args.per_query:
        with open(args.per_query, "w") as f:
            for r, a, b in zip(records, q_t, q_j):
                f.write(json.dumps({"mixture_id": r["mixture_id"], "target_spk": r["target_spk"],
                                    "q_target": a, "q_interf": b, "gap": a - b}) + "\n")


if __name__ == "__main__":
    main()
