"""Condition-wise analysis and reference-switch examples for two evaluate.py outputs (A = baseline, B = RSM).

Groups queries by
  - gender pair of (target, interferer): same (MM/FF) vs different, from LibriSpeech SPEAKERS.TXT
  - target-to-interferer ratio (TIR, dB) after the LibriMix gains, from the source flacs (optional)
  - length: target transcript shorter / similar / longer than the interferer's (word counts)
and reports, per group, corpus WER and confusion of both systems with paired-bootstrap CIs of B - A.

--examples N prints reference-switch examples: mixtures where B follows both references (neither query
confused) while A confuses at least one. Each mixture already has one query per speaker, so no extra
decoding is needed.

  python analyze.py A.jsonl B.jsonl --speakers $DATA/LibriSpeech/SPEAKERS.TXT \
      [--librimix_metadata $DATA/LibriMix/metadata/Libri2Mix/libri2mix_dev-clean.csv \
       --librispeech_dir $DATA/LibriSpeech] [--examples 5] [--out analysis.json]

Run it on dev while developing and on test only for the final systems (T13 outputs).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tsasr.metrics import paired_bootstrap, query_key, summarize

TIR_EDGES = (-3.0, 3.0)        # dB: < -3 (target quieter), [-3, 3], > 3 (target louder)
LEN_RATIO_EDGES = (0.67, 1.5)  # target words / interferer words


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def read_speakers(path):
    """SPEAKERS.TXT lines look like ' 103 | F | train-clean-100 | 25.0 | Name'."""
    sex = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith(";") or "|" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            sex[parts[0]] = parts[1]
    return sex


def tir_db(metadata_csv, librispeech_dir, mixture_ids):
    """10*log10 of source-1 energy over source-2 energy after the LibriMix gains, per mixture."""
    import soundfile as sf
    out = {}
    for row in csv.DictReader(open(metadata_csv)):
        if row["mixture_ID"] not in mixture_ids:
            continue
        e = []
        for k in (1, 2):
            path = Path(librispeech_dir) / row[f"source_{k}_path"]
            if not path.exists():
                raise SystemExit(f"missing source audio {path}: re-download this LibriSpeech split first")
            wav, _ = sf.read(path, dtype="float32")
            e.append(float(np.sum((wav * float(row[f"source_{k}_gain"])) ** 2)))
        # Source 1 is the first speaker in the mixture ID (make_libri2mix_clean.py uses the same order).
        out[row["mixture_ID"]] = 10 * np.log10(max(e[0], 1e-12) / max(e[1], 1e-12))
    missing = mixture_ids - out.keys()
    if missing:
        raise SystemExit(f"{len(missing)} mixtures not in {metadata_csv}, e.g. {next(iter(missing))}")
    return out


def bin3(x, edges, names):
    return names[0] if x < edges[0] else names[2] if x > edges[1] else names[1]


def attributes(rec, sex, tir):
    a = {}
    if sex:
        t, i = sex.get(rec["target_spk"], "?"), sex.get(rec["interf_spk"], "?")
        a["gender"] = "same" if t == i else "different"
        a["gender_pair"] = f"target {t} / interferer {i}"
    if tir is not None:
        db = tir[rec["mixture_id"]]
        first = rec["mixture_id"].split("_")[0].split("-")[0]
        db = db if rec["target_spk"] == first else -db  # TIR from the target's point of view
        a["tir"] = bin3(db, TIR_EDGES, (f"TIR < {TIR_EDGES[0]:g} dB", "-3 to 3 dB", f"TIR > {TIR_EDGES[1]:g} dB"))
    r = len(rec["text"].split()) / max(len(rec["interf_text"].split()), 1)
    a["length"] = bin3(r, LEN_RATIO_EDGES, ("target shorter", "similar length", "target longer"))
    return a


def group_table(A, B, attrs, factor, n_boot):
    groups = defaultdict(lambda: ([], []))
    b_by = {query_key(r): r for r in B}
    for ra in A:
        g = attrs[query_key(ra)].get(factor)
        if g is not None:
            groups[g][0].append(ra); groups[g][1].append(b_by[query_key(ra)])
    rows = []
    for g, (ga, gb) in sorted(groups.items()):
        sa, sb, pb = summarize(ga), summarize(gb), paired_bootstrap(ga, gb, n_boot)
        rows.append({"factor": factor, "group": g, "queries": len(ga),
                     "A_wer": sa["corpus_wer"], "B_wer": sb["corpus_wer"],
                     "delta_wer": pb["delta_wer"], "delta_wer_95ci": pb["delta_wer_95ci"],
                     "A_confusion": sa["confusion_rate"], "B_confusion": sb["confusion_rate"],
                     "delta_confusion": pb["delta_confusion"], "delta_confusion_95ci": pb["delta_confusion_95ci"]})
    return rows


def switch_examples(A, B, n):
    by_mix = defaultdict(dict)
    for name, res in (("A", A), ("B", B)):
        for r in res:
            by_mix[r["mixture_id"]].setdefault(name, []).append(r)
    picked = []
    for mid, d in sorted(by_mix.items()):
        a, b = d.get("A", []), d.get("B", [])
        if len(a) == 2 and len(b) == 2 and not any(r["confused"] for r in b) and any(r["confused"] for r in a):
            picked.append((mid, sorted(a, key=lambda r: r["target_spk"]), sorted(b, key=lambda r: r["target_spk"])))
    # Prefer B outputs that are also accurate, so the examples show reference switching, not noise.
    picked.sort(key=lambda p: sum(r["wer_target"] for r in p[2]))
    return picked[:n]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", help="baseline results JSONL (evaluate.py)")
    p.add_argument("b", help="RSM results JSONL (evaluate.py), same queries")
    p.add_argument("--speakers", default=None, help="LibriSpeech SPEAKERS.TXT for the gender analysis")
    p.add_argument("--librimix_metadata", default=None, help="libri2mix_<split>.csv for the TIR analysis")
    p.add_argument("--librispeech_dir", default=None)
    p.add_argument("--examples", type=int, default=0)
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--out", default=None, help="write all tables and examples as JSON")
    args = p.parse_args()

    A, B = read_jsonl(args.a), read_jsonl(args.b)
    assert sorted(map(query_key, A)) == sorted(map(query_key, B)), "A and B must cover the same queries"
    sex = read_speakers(args.speakers) if args.speakers else None
    tir = None
    if args.librimix_metadata:
        assert args.librispeech_dir, "--librispeech_dir is needed with --librimix_metadata"
        tir = tir_db(args.librimix_metadata, args.librispeech_dir, {r["mixture_id"] for r in A})
    attrs = {query_key(r): attributes(r, sex, tir) for r in A}

    factors = (["gender", "gender_pair"] if sex else []) + (["tir"] if tir else []) + ["length"]
    rows = [row for f in factors for row in group_table(A, B, attrs, f, args.n_boot)]
    pts = lambda x: f"{100 * x:.2f}"
    d = lambda x, c: f"{100 * x:+.2f} [{100 * c[0]:+.2f}, {100 * c[1]:+.2f}]"
    print("| factor | group | queries | WER A | WER B | ΔWER [95% CI] | conf. A | conf. B | Δconf. [95% CI] |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['factor']} | {r['group']} | {r['queries']} | {pts(r['A_wer'])} | {pts(r['B_wer'])} | "
              f"{d(r['delta_wer'], r['delta_wer_95ci'])} | {pts(r['A_confusion'])} | {pts(r['B_confusion'])} | "
              f"{d(r['delta_confusion'], r['delta_confusion_95ci'])} |")

    examples = switch_examples(A, B, args.examples) if args.examples else []
    for mid, a, b in examples:
        print(f"\n### {mid}")
        for ra, rb in zip(a, b):
            print(f"- reference = speaker {ra['target_spk']}\n  - target text: {ra['text']}\n"
                  f"  - A{' (confused)' if ra['confused'] else ''}: {ra['hyp']}\n"
                  f"  - B{' (confused)' if rb['confused'] else ''}: {rb['hyp']}")

    if args.out:
        Path(args.out).write_text(json.dumps({"groups": rows, "examples": [
            {"mixture_id": m, "A": a, "B": b} for m, a, b in examples]}, indent=2))


if __name__ == "__main__":
    main()
