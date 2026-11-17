"""Condition-wise error analysis of evaluate.py outputs (WORKPLAN T14, T15). CPU only: run it on a login node.

For system A (baseline) and optionally B (RSM), each given as one results file per seed, it reports:

1. Corpus WER and confusion rate per group of queries, with B - A and a paired-bootstrap 95% CI.
   Groups (a factor is skipped, with a notice, when its inputs are missing):
     gender       same vs. different sex of target and interferer, and the four pairs (SPEAKERS.TXT)
     tir          target-to-interferer energy ratio after the LibriMix gains; needs the source flacs
     length       target over interferer transcript word count
     xvec_cos     cosine similarity of the two speakers' x-vectors, in equal-count thirds. These are
                  the two references that RSM contrasts, so this is where RSM should matter most.
   Seeds are pooled. The bootstrap resamples mixtures with all seeds of a mixture kept together, so its
   CI covers dev sampling only; the "per seed" column shows whether the change holds in every seed.
2. Mixture outcomes under the reference switch. Each mixture is queried once per speaker:
     no confusion  neither query confused: both outputs follow their reference
     collapse      one query confused: both outputs transcribe the same speaker, so the reference was ignored
     swapped       both confused: the outputs follow the references in reverse
   and, for collapses, how often the speaker both outputs follow is the louder / the longer one.
3. Output checks: confusions whose output is also far from the other speaker (WER vs. other >= 50%),
   which the confusion test (WER vs. other < WER vs. reference) can count when an output is garbled, and
   runaway outputs (more than twice the reference's words, e.g. repetition loops) with their share of all
   word errors, since a single one can move corpus WER by about a point, and the corpus WER of the
   remaining queries (runaway queries left out of both errors and reference words).
4. --examples N: N reference-switch examples (first seed) for each of "A confused, B not",
   "B confused, A not" and "both confused", drawn at random, with the size of each group.

  python analyze.py --data $DATA --a R/*_baseline_1k_s*/dev-500.jsonl \
      --b R/*_rsm_l0.3_m0.5_1k_s*/dev-500.jsonl --examples 3 --out analysis/dev_1k.json
  python analyze.py --data $DATA --a exp/zeroshot/dev-500.jsonl          # one system only

--data fills in SPEAKERS.TXT, the LibriSpeech directory and the libri2mix_<split>.csv of the split the
results come from; --speakers, --librispeech_dir and --librimix_metadata override them. Seeds are paired
by the _s<seed> suffix of each file's run directory, or by argument order if there is none.
Use test results (T13) only for the final systems, and never to choose a setting.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tsasr.metrics import normalize, paired_bootstrap, query_key, summarize

TIR_EDGES = (-3.0, 3.0)        # dB, from the target's side
LEN_RATIO = 1.5               # target vs. interferer words; shorter and longer bins mirror each other
WEAK_CONFUSION_WER = 0.5      # a confused output at least this far from the other speaker is 'weak'
RUNAWAY_FACTOR = 2            # an output with more than this many times the reference's words
MAX_EXAMPLE_WORDS = 60        # printed examples are cut here; --out keeps the full outputs
SPLIT_DIRS = {"train": "train-clean-100", "dev": "dev-clean", "test": "test-clean"}
EXAMPLE_GROUPS = ("A confused, B not", "B confused, A not", "both confused")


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


def source_energy(metadata_csv, librispeech_dir, mixture_ids):
    """{mixture_id: {speaker: energy}} of the gain-scaled sources, as scripts/make_libri2mix_clean.py mixes
    them. Raises FileNotFoundError naming the first missing flac."""
    import soundfile as sf
    out = {}
    for row in csv.DictReader(open(metadata_csv)):
        if row["mixture_ID"] not in mixture_ids:
            continue
        energy = {}
        for k in (1, 2):
            path = Path(librispeech_dir) / row[f"source_{k}_path"]
            if not path.exists():
                raise FileNotFoundError(path)
            wav, _ = sf.read(path, dtype="float64")
            energy[path.stem.split("-")[0]] = float(np.sum((wav * float(row[f"source_{k}_gain"])) ** 2))
        out[row["mixture_ID"]] = energy
    missing = mixture_ids - out.keys()
    if missing:
        raise SystemExit(f"{len(missing)} mixtures not in {metadata_csv}, e.g. {next(iter(missing))}")
    return out


def xvec_cosines(records):
    """{query_key: cosine of the target and interferer x-vectors}. Raises FileNotFoundError."""
    unit = {}

    def u(path):
        if path not in unit:
            v = np.load(path).reshape(-1).astype(np.float64)
            unit[path] = v / np.linalg.norm(v)
        return unit[path]

    return {query_key(r): float(u(r["target_xvec"]) @ u(r["interf_xvec"])) for r in records}


def bin3(x, edges, names):
    return names[0] if x < edges[0] else names[2] if x > edges[1] else names[1]


def n_words(text):
    return max(len(text.split()), 1)


def attributes(records, sex, energy, cos):
    """{query_key: {factor: group label}} plus the raw values used by the outcome analysis."""
    cos_edges = tuple(np.quantile(list(cos.values()), [1 / 3, 2 / 3])) if cos else None
    attrs = {}
    for r in records:
        a = {"all": "all queries"}
        if sex:
            t, i = sex[r["target_spk"]], sex[r["interf_spk"]]
            a["gender"] = "same sex" if t == i else "different sex"
            a["gender_pair"] = f"target {t} / interferer {i}"
        if energy:
            e = energy[r["mixture_id"]]
            a["tir_db"] = 10 * np.log10(e[r["target_spk"]] / e[r["interf_spk"]])
            a["tir"] = bin3(a["tir_db"], TIR_EDGES,
                            ("target quieter (< -3 dB)", "within ±3 dB", "target louder (> +3 dB)"))
        t, i = n_words(r["text"]), n_words(r["interf_text"])
        a["len_ratio"] = t / i
        # Exact comparisons, so a query and its mixture partner always land in mirrored bins.
        a["length"] = ("target shorter (< 1/1.5x words)" if LEN_RATIO * t < i else
                       "target longer (> 1.5x words)" if t > LEN_RATIO * i else "similar length")
        if cos:
            c, (lo, hi) = cos[query_key(r)], cos_edges
            a["xvec_cos"] = bin3(c, (lo, hi), (f"least similar third (< {lo:.3f})", "middle third",
                                               f"most similar third (> {hi:.3f})"))
        attrs[query_key(r)] = a
    return attrs


GROUP_ORDER = {
    "gender": ("same sex", "different sex"),
    "tir": ("target quieter (< -3 dB)", "within ±3 dB", "target louder (> +3 dB)"),
    "length": ("target shorter (< 1/1.5x words)", "similar length", "target longer (> 1.5x words)"),
}


def ordered_groups(factor, present):
    order = GROUP_ORDER.get(factor)
    if order is None:
        if factor == "xvec_cos":  # least, middle, most similar
            return sorted(present, key=lambda g: ("least" not in g, "most" in g))
        return sorted(present)
    return [g for g in order if g in present]


def group_table(runs_a, runs_b, attrs, factor, n_boot):
    """One row per group of `factor`. runs_a / runs_b: lists of per-seed results, paired by position."""
    groups = ordered_groups(factor, {a[factor] for a in attrs.values()})
    total_conf = sum(r["confused"] for res in runs_a for r in res)
    rows = []
    for g in groups:
        pick = lambda res: [r for r in res if attrs[query_key(r)][factor] == g]
        per_a = [pick(res) for res in runs_a]
        pooled_a = [r for res in per_a for r in res]
        sa = summarize(pooled_a)
        row = {"factor": factor, "group": g, "queries": len(per_a[0]),
               "share_of_A_confusions": sum(r["confused"] for r in pooled_a) / max(total_conf, 1),
               "A_wer": sa["corpus_wer"], "A_confusion": sa["confusion_rate"]}
        if runs_b:
            per_b = [pick(res) for res in runs_b]
            pooled_b = [r for res in per_b for r in res]
            sb, pb = summarize(pooled_b), paired_bootstrap(pooled_a, pooled_b, n_boot)
            per_seed = [(summarize(b), summarize(a)) for a, b in zip(per_a, per_b)]
            row.update({"B_wer": sb["corpus_wer"], "B_confusion": sb["confusion_rate"],
                        "delta_wer": pb["delta_wer"], "delta_wer_95ci": pb["delta_wer_95ci"],
                        "delta_confusion": pb["delta_confusion"],
                        "delta_confusion_95ci": pb["delta_confusion_95ci"],
                        "delta_wer_per_seed": [b["corpus_wer"] - a["corpus_wer"] for b, a in per_seed],
                        "delta_confusion_per_seed": [b["confusion_rate"] - a["confusion_rate"]
                                                     for b, a in per_seed]})
        rows.append(row)
    return rows


def mixture_outcomes(runs, attrs):
    """Outcome shares over all seeds' mixtures. collapse_to_longer / _louder: share of collapses whose
    followed speaker is the longer / louder one, among collapses where the two speakers differ."""
    counts, toward, decided = Counter(), Counter(), Counter()
    for res in runs:
        by_mix = defaultdict(list)
        for r in res:
            by_mix[r["mixture_id"]].append(r)
        for qs in by_mix.values():
            assert len(qs) == 2, "every mixture needs both of its queries"
            outcome = ("no_confusion", "collapse", "swapped")[sum(q["confused"] for q in qs)]
            counts[outcome] += 1
            if outcome == "collapse":
                followed = attrs[query_key(next(q for q in qs if not q["confused"]))]
                for name, x in (("longer", np.log(followed["len_ratio"])), ("louder", followed.get("tir_db"))):
                    if x is not None and x != 0:
                        decided[name] += 1
                        toward[name] += x > 0
    n = sum(counts.values())
    out = {"mixtures": n // len(runs), **{k: counts[k] / n for k in ("no_confusion", "collapse", "swapped")}}
    for name in ("longer", "louder"):
        if decided[name]:
            out[f"collapse_to_{name}"] = toward[name] / decided[name]
    return out


def output_checks(runs):
    """Pooled over seeds: weak confusions and runaway outputs (see the module docstring)."""
    res = [r for rs in runs for r in rs]
    confused = [r for r in res if r["confused"]]
    runaway = [r for r in res if len(normalize(r["hyp"]).split()) > RUNAWAY_FACTOR * max(r["ref_words"], 1)]
    errors = sum(r["errors"] for r in res)
    runaway_ids = {id(r) for r in runaway}
    rest = [r for r in res if id(r) not in runaway_ids]
    return {"queries": len(res) // len(runs), "confusions": len(confused) / len(runs),
            "weak_confusions": sum(r["wer_interf"] >= WEAK_CONFUSION_WER for r in confused) / len(runs),
            "runaway_outputs": len(runaway) / len(runs),
            "runaway_share_of_errors": sum(r["errors"] for r in runaway) / max(errors, 1),
            "corpus_wer_other_queries": sum(r["errors"] for r in rest)
                                        / max(sum(r["ref_words"] for r in rest), 1)}


def switch_examples(A, B, attrs, n, seed=0):
    """Mixtures by how A and B handle the reference switch; n random ones per group, plus group sizes."""
    b_by = {query_key(r): r for r in B}
    by_mix = defaultdict(list)
    for ra in A:
        by_mix[ra["mixture_id"]].append((ra, b_by[query_key(ra)]))
    groups = defaultdict(list)
    for mid, pairs in sorted(by_mix.items()):
        a_ok = not any(ra["confused"] for ra, _ in pairs)
        b_ok = not any(rb["confused"] for _, rb in pairs)
        if not (a_ok and b_ok):
            g = EXAMPLE_GROUPS[0] if b_ok else EXAMPLE_GROUPS[1] if a_ok else EXAMPLE_GROUPS[2]
            groups[g].append((mid, sorted(pairs, key=lambda p: p[0]["target_spk"])))
    rng = np.random.default_rng(seed)
    picked = {g: [groups[g][k] for k in sorted(rng.choice(len(groups[g]), min(n, len(groups[g])),
                                                          replace=False))]
              for g in EXAMPLE_GROUPS}
    return {g: len(groups[g]) for g in EXAMPLE_GROUPS}, picked


def seed_of(path):
    m = re.search(r"_s(\d+)$", Path(path).resolve().parent.name)
    return int(m.group(1)) if m else None


def pair_seeds(a_paths, b_paths):
    """[(seed or None, a_path, b_path or None)], paired by run-directory seed when every file has one."""
    if not b_paths:
        return [(seed_of(p), p, None) for p in a_paths]
    if len(a_paths) != len(b_paths):
        raise SystemExit(f"A has {len(a_paths)} files and B {len(b_paths)}; give one per seed for both")
    sa, sb = [seed_of(p) for p in a_paths], [seed_of(p) for p in b_paths]
    if None not in sa + sb:
        if sorted(sa) != sorted(sb) or len(set(sa)) != len(sa):
            raise SystemExit(f"A seeds {sorted(sa)} and B seeds {sorted(sb)} do not match one to one")
        b_by = dict(zip(sb, b_paths))
        return sorted((s, a, b_by[s]) for s, a in zip(sa, a_paths))
    print("Note: no _s<seed> run directories; pairing A and B files by argument order.")
    return [(None, a, b) for a, b in zip(a_paths, b_paths)]


def resolve_inputs(args, records):
    """Paths of SPEAKERS.TXT, the LibriSpeech directory and the metadata csv; flags override --data."""
    spk, ls_dir, meta = args.speakers, args.librispeech_dir, args.librimix_metadata
    if args.data:
        parts = Path(records[0]["audio_path"]).parts
        split = parts[parts.index("max") + 1] if "max" in parts else None
        ls_dir = ls_dir or f"{args.data}/LibriSpeech"
        spk = spk or f"{ls_dir}/SPEAKERS.TXT"
        if split in SPLIT_DIRS:
            meta = meta or f"{args.data}/LibriMix/metadata/Libri2Mix/libri2mix_{SPLIT_DIRS[split]}.csv"
    return spk, ls_dir, meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", nargs="+", required=True, help="system A (baseline) results JSONL, one per seed")
    p.add_argument("--b", nargs="*", default=[], help="system B (RSM) results JSONL, one per seed")
    p.add_argument("--data", default=None, help="data root, e.g. /scratch/users/liuyufei/tsasr-data")
    p.add_argument("--speakers", default=None, help="LibriSpeech SPEAKERS.TXT")
    p.add_argument("--librimix_metadata", default=None, help="libri2mix_<split>.csv used to build the manifest")
    p.add_argument("--librispeech_dir", default=None, help="directory holding <split>/ with the source flacs")
    p.add_argument("--examples", type=int, default=0, help="examples per group (needs --b)")
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--out", default=None, help="write all tables and examples as JSON")
    args = p.parse_args()

    pairs = pair_seeds(args.a, args.b)
    runs_a = [read_jsonl(a) for _, a, _ in pairs]
    runs_b = [read_jsonl(b) for _, _, b in pairs] if args.b else []
    keys = sorted(map(query_key, runs_a[0]))
    for res in runs_a + runs_b:
        assert sorted(map(query_key, res)) == keys, "all results must cover the same queries"
    records = runs_a[0]

    skipped = {}
    spk_path, ls_dir, meta = resolve_inputs(args, records)
    sex = energy = cos = None
    if spk_path and Path(spk_path).exists():
        sex = read_speakers(spk_path)
    else:
        skipped["gender"] = f"no SPEAKERS.TXT ({spk_path or 'pass --speakers or --data'})"
    if meta and ls_dir:
        try:
            energy = source_energy(meta, ls_dir, {r["mixture_id"] for r in records})
        except FileNotFoundError as e:
            if args.librimix_metadata:  # asked for explicitly
                raise SystemExit(f"missing source audio {e}: re-download this LibriSpeech split first")
            skipped["tir"] = f"missing source audio, e.g. {e}"
    else:
        skipped["tir"] = "pass --data, or --librimix_metadata and --librispeech_dir"
    try:
        cos = xvec_cosines(records)
    except FileNotFoundError as e:
        skipped["xvec_cos"] = f"missing x-vector {e}"
    attrs = attributes(records, sex, energy, cos)

    seeds = [s for s, _, _ in pairs]
    print(f"A: {args.a}\nB: {args.b or '-'}\nseeds: {seeds}; {len(keys)} queries per seed")
    for f, why in skipped.items():
        print(f"SKIPPED {f}: {why}")
    factors = ["all"] + (["gender", "gender_pair"] if sex else []) + (["tir"] if energy else []) \
        + ["length"] + (["xvec_cos"] if cos else [])
    tables = {f: group_table(runs_a, runs_b, attrs, f, args.n_boot) for f in factors}

    pct = lambda x: f"{100 * x:.2f}"
    cut = lambda t: t if len(t.split()) <= MAX_EXAMPLE_WORDS else \
        " ".join(t.split()[:MAX_EXAMPLE_WORDS]) + f" ... [{len(t.split())} words]"
    delta = lambda x, c: f"{100 * x:+.2f} [{100 * c[0]:+.2f}, {100 * c[1]:+.2f}]"
    print("\nCorpus WER and confusion (%). Δ = B - A in points; CI from the paired bootstrap over mixtures. "
          "'share' = fraction of A's confusions that fall in the group.")
    for f, rows in tables.items():
        print(f"\n### {f}\n")
        if runs_b:
            print("| group | queries | share | WER A | WER B | ΔWER [95% CI] | conf. A | conf. B | "
                  "Δconf. [95% CI] | Δconf. per seed |\n|---|---|---|---|---|---|---|---|---|---|")
        else:
            print("| group | queries | share | WER | conf. |\n|---|---|---|---|---|")
        for r in rows:
            line = f"| {r['group']} | {r['queries']} | {pct(r['share_of_A_confusions'])} | {pct(r['A_wer'])} |"
            if runs_b:
                line += (f" {pct(r['B_wer'])} | {delta(r['delta_wer'], r['delta_wer_95ci'])} |"
                         f" {pct(r['A_confusion'])} | {pct(r['B_confusion'])} |"
                         f" {delta(r['delta_confusion'], r['delta_confusion_95ci'])} |"
                         f" {' / '.join(f'{100 * d:+.1f}' for d in r['delta_confusion_per_seed'])} |")
            else:
                line += f" {pct(r['A_confusion'])} |"
            print(line)

    outcomes = {name: mixture_outcomes(runs, attrs) for name, runs in (("A", runs_a), ("B", runs_b)) if runs}
    print("\n### Mixture outcomes under the reference switch (% of mixtures, all seeds)\n")
    print("| system | mixtures | no confusion | collapse | swapped | collapse to longer | collapse to louder |")
    print("|---|---|---|---|---|---|---|")
    for name, o in outcomes.items():
        opt = lambda k: pct(o[k]) if k in o else "--"
        print(f"| {name} | {o['mixtures']} | {pct(o['no_confusion'])} | {pct(o['collapse'])} | {pct(o['swapped'])} | "
              f"{opt('collapse_to_longer')} | {opt('collapse_to_louder')} |")

    checks = {name: output_checks(runs) for name, runs in (("A", runs_a), ("B", runs_b)) if runs}
    print(f"\n### Output checks (per seed, averaged over seeds)\n\nweak: confused, but WER vs. the other "
          f"speaker >= {100 * WEAK_CONFUSION_WER:.0f}%. runaway: more than {RUNAWAY_FACTOR}x the reference's "
          "words.\n")
    print("| system | confusions | weak confusions | runaway outputs | runaway share of word errors | "
          "WER on other queries |\n|---|---|---|---|---|---|")
    for name, c in checks.items():
        print(f"| {name} | {c['confusions']:.1f} | {c['weak_confusions']:.1f} | {c['runaway_outputs']:.1f} | "
              f"{pct(c['runaway_share_of_errors'])} | {pct(c['corpus_wer_other_queries'])} |")

    counts, examples = ({}, {})
    if args.examples and runs_b:
        counts, examples = switch_examples(runs_a[0], runs_b[0], attrs, args.examples)
        print(f"\n### Reference-switch examples ({'seed ' + str(seeds[0]) if seeds[0] is not None else 'first A/B pair'}; mixtures per group: "
              + ", ".join(f"{g} {c}" for g, c in counts.items()) + ")")
        for g, mixes in examples.items():
            for mid, qs in mixes:
                a0 = attrs[query_key(qs[0][0])]
                info = ", ".join(f"{k} {a0[k]}" for k in ("gender_pair", "xvec_cos") if k in a0)
                print(f"\n#### {g}: {mid}\n{info}")
                for ra, rb in qs:
                    a = attrs[query_key(ra)]
                    tir = f", {a['tir_db']:+.1f} dB" if "tir_db" in a else ""
                    print(f"- reference = speaker {ra['target_spk']} ({n_words(ra['text'])} words{tir})\n"
                          f"  - reference text: {ra['text']}\n  - other speaker: {ra['interf_text']}")
                    for name, r in (("A", ra), ("B", rb)):
                        print(f"  - {name} (WER vs. reference {pct(r['wer_target'])}, vs. other "
                              f"{pct(r['wer_interf'])}){' CONFUSED' if r['confused'] else ''}: {cut(r['hyp'])}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        keep = ("target_spk", "text", "interf_text", "hyp", "wer_target", "wer_interf", "confused")
        Path(args.out).write_text(json.dumps({
            "a": args.a, "b": args.b, "seeds": seeds, "skipped": skipped, "groups": tables,
            "outcomes": outcomes, "output_checks": checks, "example_counts": counts,
            "examples": {g: [{"mixture_id": m, "queries": [{"A": {k: ra[k] for k in keep},
                                                            "B": {k: rb[k] for k in keep}} for ra, rb in qs]}
                             for m, qs in mixes] for g, mixes in examples.items()}}, indent=2))
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
