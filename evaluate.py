"""Decode a manifest with a trained checkpoint and report corpus WER and speaker-confusion rate.

Writes per-query results (JSONL) so that two systems can be compared with compare.py.
"""
import argparse
import json

import torch
import whisper
from tqdm import tqdm
from whisper.decoding import DecodingTask

from tsasr.data import load_manifest, load_mel, load_xvec
from tsasr.metrics import score_query, summarize
from tsasr.model import TSWhisper


@torch.no_grad()
def decode(model: TSWhisper, records, device, batch_size=16, xvec_key="target_xvec", fp16=None):
    """fp16 (default: on CUDA) keeps the weights fp32 and runs activations in half, as Whisper
    intends. Halving the weights breaks Whisper's LayerNorm, which upcasts its input to fp32;
    autocast also covers the LoRA layers and the speaker projection, which Whisper does not cast."""
    model.eval()
    device_type = torch.device(device).type
    if fp16 is None:
        fp16 = device_type == "cuda"
    task = DecodingTask(model.whisper, whisper.DecodingOptions(
        language="en", without_timestamps=True, fp16=fp16))
    hyps = []
    for s in tqdm(range(0, len(records), batch_size), desc="decode"):
        chunk = records[s:s + batch_size]
        mel = torch.stack([load_mel(r["audio_path"]) for r in chunk]).to(device)
        xvec = torch.stack([load_xvec(r[xvec_key]) for r in chunk]).to(device)
        model.set_speaker(xvec)  # cast to the encoder dtype when the hook writes it
        with torch.autocast(device_type, dtype=torch.float16, enabled=fp16):
            hyps += [res.text for res in task.run(mel)]
    return hyps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--ckpt", default=None, help="epochN.pt from train.py (omit = untrained projection)")
    p.add_argument("--model", default="small")
    p.add_argument("--out", required=True, help="per-query results JSONL")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_queries", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42,
                   help="initializes the speaker projection when --ckpt is omitted (zero-shot); "
                        "42 reproduces train.py's starting point")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    model = TSWhisper(args.model, device=args.device)
    if args.ckpt:
        missing, unexpected = model.load_state_dict(torch.load(args.ckpt, map_location=args.device), strict=False)
        assert not unexpected, unexpected
    records = load_manifest(args.manifest)[: args.max_queries]
    hyps = decode(model, records, args.device, args.batch_size)
    results = [score_query(r, h) for r, h in zip(records, hyps)]
    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summarize(results), indent=2))


if __name__ == "__main__":
    main()
