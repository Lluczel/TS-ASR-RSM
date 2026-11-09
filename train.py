"""Train TS-Whisper (LoRA) with optional reference-swap margin (RSM) loss.

  L = CE(y_i | x, r_i) + lambda * max(0, m - q(y_i | x, r_i) + q(y_i | x, r_j))

--rsm_lambda 0 is the baseline (same architecture, data, and schedule).
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from whisper.tokenizer import get_tokenizer

from evaluate import decode
from tsasr.data import TSASRDataset, collate, load_manifest
from tsasr.metrics import score_query, summarize
from tsasr.model import TSWhisper
from tsasr.rsm import rsm_loss, transcript_score


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True, help="train JSONL manifest")
    p.add_argument("--dev", default=None, help="dev JSONL manifest (evaluated after every epoch)")
    p.add_argument("--exp_dir", required=True)
    p.add_argument("--model", default="small")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3, help="TS-Whisper's LoRA script default")
    p.add_argument("--lr_step", type=int, default=5, help="multiply lr by 0.1 every N epochs")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--rsm_lambda", type=float, default=0.0)
    p.add_argument("--rsm_margin", type=float, default=0.5, help="nats per token")
    p.add_argument("--negative", choices=["same_mixture", "random"], default="same_mixture")
    p.add_argument("--max_steps", type=int, default=None, help="stop early (smoke tests)")
    p.add_argument("--max_dev", type=int, default=None, help="evaluate only the first N dev queries")
    p.add_argument("--resume", action="store_true", help="resume from exp_dir/last.pt if it exists")
    p.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    exp = Path(args.exp_dir); exp.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        (exp / "args.json").write_text(json.dumps(vars(args), indent=2))

    tok = get_tokenizer(multilingual=True, language="en", task="transcribe")
    model = TSWhisper(args.model, device=args.device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.3f}M")
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.lr_step, gamma=0.1)
    start_epoch, step = 0, 0
    last_checkpoint = exp / "last.pt"
    if args.resume and last_checkpoint.exists():
        checkpoint = torch.load(last_checkpoint, map_location=args.device)
        _, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
        assert not unexpected, unexpected
        opt.load_state_dict(checkpoint["opt"])
        sched.load_state_dict(checkpoint["sched"])
        start_epoch = checkpoint["epoch"] + 1
        step = checkpoint["step"]
        print(f"resumed from epoch {checkpoint['epoch']}")
        if start_epoch >= args.epochs:
            print(f"already completed {args.epochs} epochs")
            return

    train_ds = TSASRDataset(load_manifest(args.train), tok, negative=args.negative, seed=args.seed)
    # Reseeded every epoch (below), so each epoch's order depends only on (seed, epoch): a resumed run
    # sees the same data as an uninterrupted one, and baseline and RSM see identical orders.
    shuffle_gen = torch.Generator()
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                        num_workers=args.num_workers, generator=shuffle_gen)
    dev_records = load_manifest(args.dev)[: args.max_dev] if args.dev else None

    use_rsm = args.rsm_lambda > 0
    invocation_steps, log = 0, open(exp / "train_log.jsonl", "a")
    for epoch in range(start_epoch, args.epochs):
        shuffle_gen.manual_seed(args.seed + epoch)
        train_ds.set_epoch(epoch)
        model.train()
        model.whisper.eval()  # TS-Whisper keeps Whisper in eval mode (no dropout anyway)
        t0 = time.time()
        pbar = tqdm(loader, desc=f"epoch {epoch}")
        for i, b in enumerate(pbar):
            b = {k: v.to(args.device) for k, v in b.items()}
            B = b["mel"].size(0)
            if use_rsm:  # target and swapped reference in one batch of 2B
                mel = torch.cat([b["mel"], b["mel"]])
                xvec = torch.cat([b["xvec"], b["neg_xvec"]])
                y_in = torch.cat([b["y_in"], b["y_in"]])
            else:
                mel, xvec, y_in = b["mel"], b["xvec"], b["y_in"]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                logits = model(mel, xvec, y_in).float()
            ce = F.cross_entropy(logits[:B].transpose(1, 2), b["y_out"])
            loss, rsm, gap = ce, torch.tensor(0.0), torch.tensor(0.0)
            if use_rsm:
                q_t = transcript_score(logits[:B], b["y_out"], b["text_mask"])
                q_j = transcript_score(logits[B:], b["y_out"], b["text_mask"])
                rsm = rsm_loss(q_t, q_j, args.rsm_margin, b["rsm_valid"])
                gap = (q_t - q_j).mean()
                loss = ce + args.rsm_lambda * rsm
            (loss / args.grad_accum).backward()
            if (i + 1) % args.grad_accum == 0:
                opt.step(); opt.zero_grad()
            step += 1
            invocation_steps += 1
            rec = {"epoch": epoch, "step": step, "loss": loss.item(), "ce": ce.item(),
                   "rsm": rsm.item(), "q_gap": gap.item()}
            log.write(json.dumps(rec) + "\n")
            pbar.set_postfix({k: round(v, 3) for k, v in rec.items() if k in ("ce", "rsm", "q_gap")})
            if args.max_steps and invocation_steps >= args.max_steps:
                break
        sched.step()
        epoch_time = time.time() - t0
        torch.save(model.trainable_state_dict(), exp / f"epoch{epoch}.pt")
        checkpoint = {
            "model": model.trainable_state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "epoch": epoch,
            "step": step,
        }
        temporary_checkpoint = exp / "last.pt.tmp"
        torch.save(checkpoint, temporary_checkpoint)
        os.replace(temporary_checkpoint, last_checkpoint)
        summary = {"epoch": epoch, "train_seconds": epoch_time}
        if dev_records:
            results = [score_query(r, h) for r, h in zip(dev_records, decode(model, dev_records, args.device))]
            summary.update({f"dev_{k}": v for k, v in summarize(results).items()})
        print(json.dumps(summary))
        with open(exp / "epochs.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")
        if args.max_steps and invocation_steps >= args.max_steps:
            break


if __name__ == "__main__":
    main()
