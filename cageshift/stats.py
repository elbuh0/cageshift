"""Metrics and resampling statistics. Small test sets -> always report intervals."""
from __future__ import annotations
import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score


def bacc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(balanced_accuracy_score(y, p) if len(set(y)) > 1 else accuracy_score(y, p))


def metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return {
        "n": int(len(y)),
        "bal_acc": bacc(y, p),
        "acc": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
        "tank_recall": float(recall_score(y, p, pos_label=1, zero_division=0)) if (y == 1).any() else None,
        "nontank_recall": float(recall_score(y, p, pos_label=0, zero_division=0)) if (y == 0).any() else None,
        "confusion_tank_first": confusion_matrix(y, p, labels=[1, 0]).tolist(),
    }


def _resample(r, groups, n_items):
    """Index sample: by item, or by cluster (all frames of a resampled source come together)."""
    if groups is None:
        return r.integers(0, n_items, n_items)
    g = np.asarray(groups); u = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in u}
    return np.concatenate([idx[k] for k in r.choice(u, len(u), replace=True)])


def boot_ci(y, p, n=5000, seed=42, groups=None):
    """95% percentile CI of balanced accuracy. groups = source ids -> cluster bootstrap (frames of one video are not independent)."""
    y, p = np.asarray(y), np.asarray(p); r = np.random.default_rng(seed); out = []
    for _ in range(n):
        b = _resample(r, groups, len(y))
        if len(set(y[b])) > 1:
            out.append(bacc(y[b], p[b]))
    return [float(x) for x in np.percentile(out, [2.5, 97.5])] if out else [float("nan")] * 2


def boot_diff(y1, p1, y2, p2, n=5000, seed=42, g1=None, g2=None):
    """bacc(set1) - bacc(set2) with independent (optionally cluster) resampling. Returns (point, lo, hi)."""
    y1, p1, y2, p2 = map(np.asarray, (y1, p1, y2, p2)); r = np.random.default_rng(seed); d = []
    for _ in range(n):
        a = _resample(r, g1, len(y1)); b = _resample(r, g2, len(y2))
        if len(set(y1[a])) > 1 and len(set(y2[b])) > 1:
            d.append(bacc(y1[a], p1[a]) - bacc(y2[b], p2[b]))
    lo, hi = np.percentile(d, [2.5, 97.5]) if d else (float("nan"),) * 2
    return float(bacc(y1, p1) - bacc(y2, p2)), float(lo), float(hi)


def fisher_greater(correct1, correct2) -> float:
    """One-sided: set 1 more often correct than set 2."""
    c1, c2 = np.asarray(correct1, bool), np.asarray(correct2, bool)
    return float(stats.fisher_exact([[c1.sum(), (~c1).sum()], [c2.sum(), (~c2).sum()]], alternative="greater")[1])


def wilcoxon_p(d) -> float:
    d = np.asarray(d, float)
    if not np.any(d != 0) or len(d) < 2:
        return 1.0
    return float(stats.wilcoxon(d).pvalue)
