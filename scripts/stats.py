"""Small statistics helpers used by scripts/aggregate.py.

Pure-Python fallbacks are provided because scipy is optional in some of the
GPU environments this project runs on; when scipy is installed the results are
cross-checked in ``python scripts/stats.py``.

All tests are two-sided. Paired tests operate on per-seed differences
(same seed -> same adaptation data / initialization, see docs/protocol.md).
"""

from __future__ import annotations

import math
import random
from typing import Sequence


# --------------------------------------------------------------- distributions
def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-14) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t: float, df: int) -> float:
    """Two-sided p-value of a t statistic with `df` degrees of freedom."""
    if df <= 0:
        raise ValueError("df must be positive")
    if t == 0:
        return 1.0
    return _betai(df / 2.0, 0.5, df / (df + t * t))


# ------------------------------------------------------------------- summaries
def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def stdev(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (len(values) - 1))


def paired_diff(x: Sequence[float], y: Sequence[float]) -> list[float]:
    if len(x) != len(y):
        raise ValueError(f"paired samples differ in length: {len(x)} vs {len(y)}")
    return [a - b for a, b in zip(x, y)]


def paired_t_test(x: Sequence[float], y: Sequence[float]) -> dict:
    """Paired t-test (two-sided) on x - y."""
    diffs = paired_diff(x, y)
    n = len(diffs)
    if n < 2:
        return {"n": n, "t": None, "p": None, "df": n - 1, "mean_diff": mean(diffs) if diffs else None}
    sd = stdev(diffs)
    if sd == 0:
        return {"n": n, "t": None, "p": 1.0 if mean(diffs) == 0 else 0.0, "df": n - 1, "mean_diff": mean(diffs)}
    t = mean(diffs) / (sd / math.sqrt(n))
    return {"n": n, "t": t, "p": student_t_two_sided_p(t, n - 1), "df": n - 1, "mean_diff": mean(diffs)}


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return ranks


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float], exact_max: int = 16) -> dict:
    """Two-sided Wilcoxon signed-rank test on x - y.

    Exact enumeration of sign assignments for n <= exact_max (ties handled by
    average ranks), normal approximation with tie correction above that.
    """
    diffs = [d for d in paired_diff(x, y) if d != 0]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "w": None, "p": None, "method": "no-nonzero-diffs"}
    ranks = _ranks([abs(d) for d in diffs])
    w_plus = sum(r for r, d in zip(ranks, diffs) if d > 0)
    total = sum(ranks)
    observed = abs(w_plus - total / 2.0)

    if n <= exact_max:
        hits = 0
        for mask in range(1 << n):
            value = sum(ranks[i] for i in range(n) if mask & (1 << i))
            if abs(value - total / 2.0) >= observed - 1e-9:
                hits += 1
        p = hits / (1 << n)
        method = f"exact-enumeration(n={n})"
    else:
        mu = total / 2.0
        tie_term = 0.0
        counts: dict[float, int] = {}
        for r in ranks:
            counts[r] = counts.get(r, 0) + 1
        for t in counts.values():
            tie_term += t ** 3 - t
        var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
        z = (w_plus - mu - 0.5 * (1 if w_plus > mu else -1)) / math.sqrt(var) if var > 0 else 0.0
        p = math.erfc(abs(z) / math.sqrt(2.0))
        method = "normal-approx"
    return {"n": n, "w": w_plus, "p": p, "method": method}


def cohens_dz(x: Sequence[float], y: Sequence[float]) -> float | None:
    diffs = paired_diff(x, y)
    if len(diffs) < 2:
        return None
    sd = stdev(diffs)
    return None if sd == 0 else mean(diffs) / sd


def bootstrap_ci_mean(
    diffs: Sequence[float], n_boot: int = 10000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    if not diffs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def holm(p_values: dict[str, float | None]) -> dict[str, float | None]:
    """Holm-Bonferroni adjusted p-values."""
    items = [(k, v) for k, v in p_values.items() if v is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float | None] = {}
    running = 0.0
    for i, (key, p) in enumerate(items):
        value = min(1.0, (m - i) * p)
        running = max(running, value)
        adjusted[key] = running
    for key, value in p_values.items():
        adjusted.setdefault(key, value)
    return adjusted


def self_test() -> None:
    """Check the fallbacks against published reference values."""
    cases = [
        (2.262157, 9, 0.05),
        (2.0, 10, 0.0734),
        (0.0, 5, 1.0),
        (1.0, 30, 0.3253),
    ]
    for t, df, expected in cases:
        got = student_t_two_sided_p(t, df)
        assert abs(got - expected) < 2e-3, (t, df, got, expected)

    all_positive = ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], [0.0] * 10)
    result = wilcoxon_signed_rank(*all_positive)
    assert abs(result["p"] - 2 / 1024) < 1e-9, result
    assert abs(paired_t_test([1, 2, 3], [0, 0, 0])["mean_diff"] - 2.0) < 1e-12
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adjusted["a"] - 0.03) < 1e-12 and abs(adjusted["c"] - 0.06) < 1e-12, adjusted
    print("[self-test] stats fallbacks ok")

    try:
        from scipy import stats as scipy_stats
    except ImportError:
        print("[self-test] scipy not installed; fallbacks used")
        return
    for t, df, _ in cases:
        assert abs(student_t_two_sided_p(t, df) - 2 * scipy_stats.t.sf(abs(t), df)) < 1e-9
    print("[self-test] agrees with scipy")


if __name__ == "__main__":
    self_test()
