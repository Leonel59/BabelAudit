"""Exact paired statistical tests and validation metrics for BabelAudit.

Uses Python 3.10+ standard library only (`math` — zero scipy/numpy required).
Implements:
  - Exact two-sided McNemar's test (+ continuity-corrected chi-square)
  - Wilcoxon signed-rank test (exact DP for n <= 25, tie/continuity normal approx otherwise)
  - Holm-Bonferroni step-down multiple-comparisons adjustment
  - Blind human validation metrics: TP, FP, TN, FN, precision, recall, F1, Cohen's kappa
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class McNemarResult:
    """Result of a paired two-sided McNemar test."""

    b: int  # Condition A positive, Condition B negative
    c: int  # Condition A negative, Condition B positive
    n_discordant: int
    exact_p_value: float
    chi2_cc: float


@dataclass(frozen=True)
class WilcoxonResult:
    """Result of a paired two-sided Wilcoxon signed-rank test."""

    n_nonzero: int
    w_plus: float
    w_minus: float
    statistic: float
    p_value: float
    method: str  # "exact" | "normal_approx" | "degenerate"


@dataclass(frozen=True)
class ValidationMetrics:
    """Binary human-validation confusion matrix and agreement metrics."""

    n: int
    tp: int
    fp: int
    tn: int
    fn: int
    observed_agreement: float
    expected_agreement: float
    cohens_kappa: float | None
    precision: float | None
    recall: float | None
    f1: float | None


def mcnemar_exact(b: int, c: int) -> McNemarResult:
    """Compute exact two-sided McNemar p-value from discordant cell counts (b, c)."""
    if b < 0 or c < 0 or isinstance(b, bool) or isinstance(c, bool):
        raise ValueError(f"Discordant counts must be non-negative integers (got b={b!r}, c={c!r}).")

    n = b + c
    if n == 0:
        return McNemarResult(b=0, c=0, n_discordant=0, exact_p_value=1.0, chi2_cc=0.0)

    k = min(b, c)
    # Use log-space / direct sum safely; exact for typical research sample sizes
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    else:
        log_denom = n * math.log(2.0)
        tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom) for i in range(k + 1))

    exact_p = min(1.0, 2.0 * tail)
    diff = abs(b - c)
    chi2_cc = ((diff - 1.0) ** 2) / n if diff > 1 else 0.0
    return McNemarResult(
        b=b,
        c=c,
        n_discordant=n,
        exact_p_value=exact_p,
        chi2_cc=chi2_cc,
    )


def mcnemar_from_pairs(pairs: Sequence[tuple[bool | int, bool | int]]) -> McNemarResult:
    """Compute exact McNemar test from paired binary outcomes (condition_a, condition_b)."""
    b = 0
    c = 0
    for a, d in pairs:
        a_bin = bool(a)
        d_bin = bool(d)
        if a_bin and not d_bin:
            b += 1
        elif not a_bin and d_bin:
            c += 1
    return mcnemar_exact(b, c)


def _average_ranks(values: Sequence[float]) -> tuple[list[float], list[int]]:
    """Return average 1-based ranks (handling ties) and tie-group sizes."""
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    tie_sizes: list[int] = []

    i = 0
    while i < len(indexed):
        j = i
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        group_len = j - i
        if group_len > 1:
            tie_sizes.append(group_len)
        i = j
    return ranks, tie_sizes


def _wilcoxon_exact_two_sided_p(doubled_ranks: Sequence[int], stat_doubled: int) -> float:
    """Exact two-sided p-value for Wilcoxon signed-rank via DP over integer doubled ranks."""
    n = len(doubled_ranks)
    total_doubled = sum(doubled_ranks)
    # dp[s] = number of sign assignments yielding W+ (doubled) == s
    dp: dict[int, int] = {0: 1}
    for r in doubled_ranks:
        nxt: dict[int, int] = {}
        for s, cnt in dp.items():
            nxt[s] = nxt.get(s, 0) + cnt
            nxt[s + r] = nxt.get(s + r, 0) + cnt
        dp = nxt

    cutoff = min(stat_doubled, total_doubled - stat_doubled)
    lower_tail = sum(cnt for s, cnt in dp.items() if s <= cutoff)
    total_assignments = 2 ** n
    return min(1.0, 2.0 * (lower_tail / total_assignments))


def wilcoxon_signed_rank(
    x: Sequence[float],
    y: Sequence[float],
) -> WilcoxonResult:
    """Compute paired two-sided Wilcoxon signed-rank test on sequences x and y."""
    if len(x) != len(y):
        raise ValueError(f"Sequences must have equal length (got {len(x)} and {len(y)}).")

    diffs = [float(a) - float(b) for a, b in zip(x, y) if float(a) != float(b)]
    n = len(diffs)
    if n == 0:
        return WilcoxonResult(
            n_nonzero=0,
            w_plus=0.0,
            w_minus=0.0,
            statistic=0.0,
            p_value=1.0,
            method="degenerate",
        )

    abs_diffs = [abs(d) for d in diffs]
    ranks, tie_sizes = _average_ranks(abs_diffs)
    w_plus = sum(r for r, d in zip(ranks, diffs) if d > 0)
    w_minus = sum(r for r, d in zip(ranks, diffs) if d < 0)
    stat = min(w_plus, w_minus)

    if n <= 25:
        doubled_ranks = [int(round(r * 2.0)) for r in ranks]
        stat_doubled = int(round(stat * 2.0))
        p_val = _wilcoxon_exact_two_sided_p(doubled_ranks, stat_doubled)
        return WilcoxonResult(
            n_nonzero=n,
            w_plus=w_plus,
            w_minus=w_minus,
            statistic=stat,
            p_value=p_val,
            method="exact",
        )

    mean_w = n * (n + 1) / 4.0
    tie_corr = sum((t ** 3 - t) for t in tie_sizes) / 48.0
    var_w = (n * (n + 1) * (2 * n + 1) / 24.0) - tie_corr
    if var_w <= 0.0:
        return WilcoxonResult(
            n_nonzero=n,
            w_plus=w_plus,
            w_minus=w_minus,
            statistic=stat,
            p_value=1.0,
            method="degenerate",
        )

    # Continuity correction of 0.5 toward the mean
    delta = abs(stat - mean_w) - 0.5
    z = max(0.0, delta) / math.sqrt(var_w)
    p_val = min(1.0, math.erfc(z / math.sqrt(2.0)))
    return WilcoxonResult(
        n_nonzero=n,
        w_plus=w_plus,
        w_minus=w_minus,
        statistic=stat,
        p_value=p_val,
        method="normal_approx",
    )


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni step-down adjusted p-values in original input order."""
    m = len(p_values)
    if m == 0:
        return []

    for idx, p in enumerate(p_values):
        if math.isnan(p) or not (0.0 <= p <= 1.0):
            raise ValueError(f"p_values[{idx}] must be in [0, 1] (got {p!r}).")

    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        factor = m - rank
        adj = min(1.0, p * factor)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def binary_validation_metrics(
    predicted: Sequence[bool | int],
    actual: Sequence[bool | int],
) -> ValidationMetrics:
    """Compute confusion matrix, precision/recall/F1, and Cohen's kappa."""
    if len(predicted) != len(actual):
        raise ValueError(f"Sequences must have equal length (got {len(predicted)} and {len(actual)}).")
    n = len(predicted)
    if n == 0:
        raise ValueError("Cannot compute validation metrics on empty sequences.")

    tp = fp = tn = fn = 0
    for pred, act in zip(predicted, actual):
        p = bool(pred)
        a = bool(act)
        if p and a:
            tp += 1
        elif p and not a:
            fp += 1
        elif not p and not a:
            tn += 1
        else:
            fn += 1

    po = (tp + tn) / n
    p_pred_pos = (tp + fp) / n
    p_act_pos = (tp + fn) / n
    p_pred_neg = (tn + fn) / n
    p_act_neg = (tn + fp) / n
    pe = (p_pred_pos * p_act_pos) + (p_pred_neg * p_act_neg)

    if math.isclose(pe, 1.0, abs_tol=1e-12):
        kappa: float | None = 1.0 if math.isclose(po, 1.0, abs_tol=1e-12) else None
    else:
        kappa = (po - pe) / (1.0 - pe)

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1: float | None = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = None

    return ValidationMetrics(
        n=n,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        observed_agreement=po,
        expected_agreement=pe,
        cohens_kappa=kappa,
        precision=precision,
        recall=recall,
        f1=f1,
    )
