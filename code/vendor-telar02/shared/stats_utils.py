"""
Statistics (Handoff Section 7). Nonparametric only.
"""
import numpy as np
from scipy import stats


def spearman_ci(x, y, n_boot=10000, seed=0):
    x = np.asarray(x, float); y = np.asarray(y, float)
    rho, p = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    n = len(x)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        r, _ = stats.spearmanr(x[idx], y[idx])
        boot[b] = r
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(rho), float(p), (float(lo), float(hi))


def wilcoxon_paired(a, b, n_boot=10000, seed=0):
    a = np.asarray(a, float); b = np.asarray(b, float)
    diff = a - b
    try:
        stat, p = stats.wilcoxon(diff)
    except ValueError:
        stat, p = np.nan, 1.0
    md = float(np.median(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    boot = np.array([np.median(diff[rng.integers(0, n, n)]) for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # rank-biserial effect size
    rbc = float(np.mean(np.sign(diff)))
    return dict(stat=float(stat), p=float(p), median=md, ci=(float(lo), float(hi)), effect=rbc)


def kendall_tau(x, y):
    tau, p = stats.kendalltau(x, y)
    return float(tau), float(p)


def holm_bonferroni(pvals, alpha=0.05):
    pvals = np.asarray(pvals, float)
    n = len(pvals)
    order = np.argsort(pvals)
    rejected = np.zeros(n, bool)
    for rank, idx in enumerate(order):
        if pvals[idx] <= alpha / (n - rank):
            rejected[idx] = True
        else:
            break
    return rejected


def auroc(scores, labels):
    """AUROC via Mann-Whitney U. labels: 1=positive, 0=negative."""
    scores = np.asarray(scores, float); labels = np.asarray(labels, int)
    pos = scores[labels == 1]; neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    u, _ = stats.mannwhitneyu(pos, neg, alternative='greater')
    return float(u / (len(pos) * len(neg)))


def aic(rss, n, k):
    """Gaussian AIC from residual sum of squares."""
    return n * np.log(rss / n + 1e-30) + 2 * k


def fit_linear(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    return coef, float(np.sum(resid ** 2))


def fit_hinge(x, y):
    """Piecewise-linear with free breakpoint (grid search). Returns (rss, breakpoint)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    best = (np.inf, None, None)
    for bp in np.unique(x):
        h = np.maximum(0.0, x - bp)
        A = np.vstack([np.ones_like(x), x, h]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        rss = float(np.sum((y - A @ coef) ** 2))
        if rss < best[0]:
            best = (rss, float(bp), coef)
    return best  # (rss, breakpoint, coef)
