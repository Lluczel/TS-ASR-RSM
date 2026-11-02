"""Build a (sub-sampled) clean Libri2Mix split at 16 kHz, "max" mode, plus a JSONL manifest.

Reproduces LibriMix's mix_clean exactly (source * gain, zero-pad to the longer source, sum)
from the official LibriMix metadata, so WHAM! noise is not needed.

Each mixture yields two JSONL records, one per target speaker:
  {"mixture_id", "audio_path", "target_spk", "interf_spk", "text", "interf_text",
   "target_xvec", "interf_xvec"}
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf


def read_transcripts(librispeech_split_dir: Path) -> dict:
    texts = {}
    for f in librispeech_split_dir.rglob("*.trans.txt"):
        for line in f.read_text().splitlines():
            utt, text = line.split(" ", 1)
            texts[utt] = text
    return texts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--librispeech_dir", required=True, help="Directory containing e.g. train-clean-100/")
    p.add_argument("--librimix_metadata", required=True, help="LibriMix/metadata/Libri2Mix/libri2mix_<split>.csv")
    p.add_argument("--xvec_dir", required=True, help="x-vector dir for this split, e.g. xvec/train/embed")
    p.add_argument("--out_dir", required=True, help="Where mixture wavs are written")
    p.add_argument("--manifest", required=True, help="Output JSONL path")
    p.add_argument("--num_mixtures", type=int, default=None, help="Randomly sample this many mixtures (default: all)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rows = list(csv.DictReader(open(args.librimix_metadata)))
    if args.num_mixtures is not None and args.num_mixtures < len(rows):
        rows = random.Random(args.seed).sample(rows, args.num_mixtures)

    split = Path(rows[0]["source_1_path"]).parts[0]
    texts = read_transcripts(Path(args.librispeech_dir) / split)
    xvec_dir = Path(args.xvec_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)

    with open(args.manifest, "w") as fout:
        for row in rows:
            mix_id = row["mixture_ID"]
            utts = mix_id.split("_")
            sources = []
            for k in (1, 2):
                wav, sr = sf.read(Path(args.librispeech_dir) / row[f"source_{k}_path"], dtype="float32")
                assert sr == 16000
                sources.append(wav * float(row[f"source_{k}_gain"]))
            length = max(len(s) for s in sources)
            mixture = sum(np.pad(s, (0, length - len(s))) for s in sources)
            wav_path = out_dir / f"{mix_id}.wav"
            sf.write(wav_path, mixture, 16000)

            spks = [u.split("-")[0] for u in utts]
            for i, j in ((0, 1), (1, 0)):
                rec = {
                    "mixture_id": mix_id,
                    "audio_path": str(wav_path),
                    "target_spk": spks[i],
                    "interf_spk": spks[j],
                    "text": texts[utts[i]],
                    "interf_text": texts[utts[j]],
                    "target_xvec": str(xvec_dir / f"{spks[i]}.npy"),
                    "interf_xvec": str(xvec_dir / f"{spks[j]}.npy"),
                }
                fout.write(json.dumps(rec) + "\n")
    print(f"Wrote {len(rows)} mixtures ({2 * len(rows)} queries) to {args.manifest}")


if __name__ == "__main__":
    main()
