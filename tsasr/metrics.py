from collections import defaultdict

import numpy as np
from jiwer import process_words
from whisper.normalizers import EnglishTextNormalizer

_normalizer = EnglishTextNormalizer()


def normalize(text: str) -> str:
    return _normalizer(text)


def word_errors(ref: str, hyp: str):
    """(errors, ref_words) after Whisper English normalization."""
    ref, hyp = normalize(ref), normalize(hyp)
    n = len(ref.split())
    if n == 0:
        return len(hyp.split()), 0
    o = process_words(ref, hyp)
    return o.substitutions + o.deletions + o.insertions, n


def score_query(rec: dict, hyp: str) -> dict:
    e_t, n_t = word_errors(rec["text"], hyp)
    e_i, n_i = word_errors(rec["interf_text"], hyp)
    wer_t, wer_i = e_t / max(n_t, 1), e_i / max(n_i, 1)
    return {**rec, "hyp": hyp, "errors": e_t, "ref_words": n_t,
            "wer_target": wer_t, "wer_interf": wer_i, "confused": wer_i < wer_t}


def summarize(results: list) -> dict:
    errs = sum(r["errors"] for r in results)
    words = sum(r["ref_words"] for r in results)
    return {
        "queries": len(results),
        "corpus_wer": errs / words,
        "mean_utt_wer": float(np.mean([r["wer_target"] for r in results])),  # how TS-Whisper reports WER
        "confusion_rate": float(np.mean([r["confused"] for r in results])),
    }


def paired_bootstrap(results_a: list, results_b: list, n_boot: int = 10000, seed: int = 0) -> dict:
    """Paired bootstrap over mixtures (Bisani & Ney 2004) for corpus WER and confusion rate (b - a)."""
    def per_mixture(results):
        d = defaultdict(lambda: np.zeros(3))
        for r in results:
            d[r["mixture_id"]] += (r["errors"], r["ref_words"], r["confused"])
        return d

    a, b = per_mixture(results_a), per_mixture(results_b)
    ids = sorted(a)
    assert ids == sorted(b), "both systems must be evaluated on the same mixtures"
    A = np.stack([a[i] for i in ids])
    B = np.stack([b[i] for i in ids])
    n_q = 2  # queries per mixture
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    sa, sb = A[idx].sum(1), B[idx].sum(1)
    d_wer = sb[:, 0] / sb[:, 1] - sa[:, 0] / sa[:, 1]
    d_conf = (sb[:, 2] - sa[:, 2]) / (n_q * len(ids))
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {
        "delta_wer": float(B[:, 0].sum() / B[:, 1].sum() - A[:, 0].sum() / A[:, 1].sum()),
        "delta_wer_95ci": ci(d_wer),
        "p_b_better_wer": float((d_wer < 0).mean()),
        "delta_confusion": float((B[:, 2].sum() - A[:, 2].sum()) / (n_q * len(ids))),
        "delta_confusion_95ci": ci(d_conf),
        "p_b_better_confusion": float((d_conf < 0).mean()),
    }
