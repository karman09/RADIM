"""Core calculations of the Ranked Additive Difference Importance Method (RADIM).

Equation and step numbers refer to the associated manuscript. The module
performs no input/output and has no user-interface dependencies, so every
number displayed by the web application can be reproduced from a script.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

__version__ = "1.1.0"

#: Reference value of the criterion baseline ``a`` (Step 3; corresponds to
#: zero blank cards in the SRF-II convention, ``a = e0 + 1``).
DEFAULT_A: float = 1.0
#: Reference value of the technical local baseline ``b`` (Step 7).
DEFAULT_B: float = 1.0
#: Largest gap code of the verbal scale in Table 2.
MAX_GAP_CODE: float = 5.0

GAP_LABELS = {
    0: "Equal importance",
    1: "Very small difference",
    2: "Small difference",
    3: "Moderate difference",
    4: "Large difference",
    5: "Very large difference",
}

BENEFIT, COST, QUAL = "benefit", "cost", "qualitative"
KINDS = (BENEFIT, COST, QUAL)


@dataclass
class Problem:
    """A complete RADIM decision problem.

    Attributes
    ----------
    alternatives : list of str
        Alternative names (length ``m``).
    criteria : list of str
        Criterion names (length ``n``).
    kinds : list of str
        ``'benefit'``, ``'cost'`` or ``'qualitative'`` for each criterion.
    X : numpy.ndarray
        ``m x n`` performance matrix. Numeric columns hold observations;
        qualitative columns hold rank positions (1 = most preferred).
    importance_order : list of int
        Criterion indices from the most to the least important (Eq. 1).
    importance_gaps : list of float
        The ``n - 1`` adjacent importance gap codes ``d_r`` (Eq. 2).
    qual_gaps : dict
        For each qualitative criterion index, the ``m - 1`` adjacent
        preference gap codes in rank order (Eq. 13-14).
    """

    alternatives: List[str]
    criteria: List[str]
    kinds: List[str]
    X: np.ndarray
    importance_order: List[int]
    importance_gaps: List[float]
    qual_gaps: Dict[int, List[float]] = field(default_factory=dict)

    @property
    def m(self) -> int:
        """Number of alternatives."""
        return len(self.alternatives)

    @property
    def n(self) -> int:
        """Number of criteria."""
        return len(self.criteria)

    def validate(self) -> List[str]:
        """Return human-readable descriptions of every input error (empty if valid)."""
        errors: List[str] = []
        m, n = self.m, self.n
        if m < 2:
            errors.append("At least two alternatives are required.")
        if n < 2:
            errors.append("At least two criteria are required.")
        X = np.asarray(self.X, dtype=float)
        if X.shape != (m, n):
            errors.append("The performance matrix does not match alternatives x criteria.")
            return errors
        if sorted(self.importance_order) != list(range(n)):
            errors.append("The importance order must contain every criterion exactly once.")
        if len(self.importance_gaps) != n - 1:
            errors.append(f"{n - 1} importance gaps are required (n - 1).")
        if any(g < 0 for g in self.importance_gaps):
            errors.append("Importance gaps must be non-negative.")
        for j, kind in enumerate(self.kinds):
            name = self.criteria[j]
            if kind not in KINDS:
                errors.append(f"Unknown type for criterion '{name}': {kind}.")
            elif kind == QUAL:
                if sorted(X[:, j].tolist()) != list(range(1, m + 1)):
                    errors.append(f"'{name}': ranks must be a permutation of 1..{m}.")
                gaps = self.qual_gaps.get(j, [])
                if len(gaps) != m - 1:
                    errors.append(f"'{name}': {m - 1} preference gaps are required.")
                elif any(g < 0 for g in gaps):
                    errors.append(f"'{name}': preference gaps must be non-negative.")
            elif not np.all(np.isfinite(X[:, j])):
                errors.append(f"'{name}': observations must be finite numbers.")
        return errors


# -----------------------------------------------------------------------------
# Steps 2-4: criterion weights
# -----------------------------------------------------------------------------
def criterion_weights(gaps: Sequence[float], a: float) -> pd.DataFrame:
    """Criterion weights by importance position ``r = 1..n`` (Eq. 3, 4, 7, 8, 9).

    Parameters
    ----------
    gaps : sequence of float
        Adjacent importance gaps ``d_1..d_{n-1}`` in descending importance order.
    a : float
        Criterion baseline, ``a > 0``.

    Returns
    -------
    pandas.DataFrame
        Indexed by position with columns ``d``, ``D`` (cumulative gap),
        ``S`` (raw score ``a + D``) and ``w`` (weight). The attributes
        ``T``, ``U``, ``a`` and ``E`` hold the totals of Eq. 7, Eq. 8 and Eq. 6.
    """
    if a <= 0:
        raise ValueError("The criterion baseline a must be positive.")
    d = np.asarray(gaps, dtype=float)
    n = len(d) + 1
    D = np.zeros(n)
    for r in range(n - 2, -1, -1):  # D_n = 0, D_r = D_{r+1} + d_r  (Eq. 3)
        D[r] = D[r + 1] + d[r]
    S = a + D  # Eq. 4
    T = D.sum()  # Eq. 7
    U = n * a + T  # Eq. 8
    w = S / U  # Eq. 9
    out = pd.DataFrame(
        {"d": list(d) + [np.nan], "D": D, "S": S, "w": w},
        index=pd.RangeIndex(1, n + 1, name="position"),
    )
    out.attrs.update(T=float(T), U=float(U), a=float(a), E=float(d.sum()))
    return out


def calibrate_baseline(gaps: Sequence[float], z: float) -> float:
    """Criterion baseline implied by an endpoint weight ratio ``z`` (Eq. 6).

    ``a = E / (z - 1)`` with ``E`` the sum of the importance gaps and ``z > 1``.
    """
    E = float(np.sum(gaps))
    if z <= 1:
        raise ValueError("The endpoint ratio z must exceed 1.")
    if E <= 0:
        raise ValueError("Calibration requires a positive sum of gaps (E > 0).")
    return E / (z - 1.0)


def sensitivity_baseline(gaps: Sequence[float]) -> Optional[float]:
    """Optional sensitivity baseline ``a = T / [n (n - 1)]`` (Section 2.3).

    Returns ``None`` when all gaps are zero, in which case the weights are
    equal for every ``a``.
    """
    d = np.asarray(gaps, dtype=float)
    n = len(d) + 1
    T = sum((k + 1) * d[k] for k in range(n - 1))  # T = sum_k k d_k  (Eq. 7)
    return None if T <= 0 else float(T / (n * (n - 1)))


# -----------------------------------------------------------------------------
# Steps 5-6: local values
# -----------------------------------------------------------------------------
def local_values(problem: Problem, active: Optional[Sequence[int]] = None) -> pd.DataFrame:
    """Local values ``y_ij`` in [0, 1] for the active alternatives.

    Numeric criteria use Eq. 10-12 with the minimum and maximum taken over the
    active alternatives. Qualitative criteria use Eq. 13-16; cumulative gaps are
    computed on the full ranking and rescaled over the active alternatives,
    which equals summing the gaps of removed alternatives into their neighbours.
    """
    p = problem
    m, n = p.m, p.n
    idx = list(range(m)) if active is None else list(active)
    X = np.asarray(p.X, dtype=float)
    Y = np.zeros((len(idx), n))
    for j in range(n):
        kind = p.kinds[j]
        if kind in (BENEFIT, COST):
            col = X[idx, j]
            lo, hi = col.min(), col.max()
            if hi == lo:  # Eq. 12
                Y[:, j] = 0.0
            elif kind == BENEFIT:  # Eq. 10
                Y[:, j] = (col - lo) / (hi - lo)
            else:  # Eq. 11
                Y[:, j] = (hi - col) / (hi - lo)
        else:
            g = np.asarray(p.qual_gaps[j], dtype=float)
            order = np.argsort(X[:, j], kind="stable")  # most preferred first
            G = np.zeros(m)  # Eq. 14, indexed by rank position
            for r in range(m - 2, -1, -1):
                G[r] = G[r + 1] + g[r]
            per_alternative = np.zeros(m)
            per_alternative[order] = G
            sub = per_alternative[idx]
            R = sub.max() - sub.min()  # Eq. 15
            Y[:, j] = 0.0 if R == 0 else (sub - sub.min()) / R  # Eq. 16
    return pd.DataFrame(Y, index=[p.alternatives[i] for i in idx], columns=p.criteria)


# -----------------------------------------------------------------------------
# Steps 7-8: aggregation
# -----------------------------------------------------------------------------
def aggregate(Y: pd.DataFrame, w: Sequence[float], b: float):
    """Local allocations ``p_ij`` (Eq. 21) and aggregate scores ``V_i`` (Eq. 22).

    Returns
    -------
    tuple of (pandas.DataFrame, pandas.Series)
        The allocation matrix and the score vector, both indexed like ``Y``.
    """
    if b <= 0:
        raise ValueError("The local baseline b must be positive.")
    Yv = Y.to_numpy(dtype=float)
    m = Yv.shape[0]
    s = Yv.sum(axis=0)  # Eq. 20
    P = (b + Yv) / (m * b + s)  # Eq. 21 (with Eq. 17)
    V = P @ np.asarray(w, dtype=float)  # Eq. 22
    return (
        pd.DataFrame(P, index=Y.index, columns=Y.columns),
        pd.Series(V, index=Y.index, name="V"),
    )


def evaluate(
    problem: Problem,
    a: float = DEFAULT_A,
    b: float = DEFAULT_B,
    active: Optional[Sequence[int]] = None,
    importance_gaps: Optional[Sequence[float]] = None,
    qual_gaps: Optional[Dict[int, Sequence[float]]] = None,
    weights: Optional[pd.Series] = None,
) -> dict:
    """Run the complete RADIM evaluation (Steps 3-8).

    The optional arguments override stored judgments and are used by the
    sensitivity routines. ``weights`` fixes the criterion weights (indexed by
    criterion name), for example when alternatives are removed (Step 9).

    Returns
    -------
    dict
        ``W`` (weights by position), ``w`` (weights by criterion), ``Y`` (local
        values), ``P`` (allocations), ``V`` (scores), ``rank``, ``best``,
        ``a`` and ``b``.
    """
    q = problem
    if importance_gaps is not None:
        q = replace(q, importance_gaps=list(importance_gaps))
    if qual_gaps is not None:
        q = replace(q, qual_gaps={**q.qual_gaps, **{k: list(v) for k, v in qual_gaps.items()}})
    W = criterion_weights(q.importance_gaps, a)
    if weights is None:
        w_by_criterion = pd.Series(
            W["w"].to_numpy(), index=[q.criteria[j] for j in q.importance_order]
        ).reindex(q.criteria)
    else:
        w_by_criterion = weights
    Y = local_values(q, active)
    P, V = aggregate(Y, w_by_criterion.to_numpy(), b)
    rank = V.rank(ascending=False, method="min").astype(int)
    return dict(W=W, w=w_by_criterion, Y=Y, P=P, V=V, rank=rank, best=V.idxmax(), a=a, b=b)


# -----------------------------------------------------------------------------
# Step 9: sensitivity analysis
# -----------------------------------------------------------------------------
def baseline_grid(
    problem: Problem, a_values: Sequence[float], b_values: Sequence[float]
) -> pd.DataFrame:
    """Scores and first-ranked alternative for every combination of ``a`` and ``b``."""
    rows = []
    for a in a_values:
        for b in b_values:
            result = evaluate(problem, a, b)
            row = {"a": a, "b": b}
            row.update({f"V[{name}]": value for name, value in result["V"].items()})
            row["First"] = result["best"]
            rows.append(row)
    return pd.DataFrame(rows)


def gap_perturbations(
    problem: Problem,
    a: float = DEFAULT_A,
    b: float = DEFAULT_B,
    step: float = 1.0,
    lo: float = 0.0,
    hi: float = MAX_GAP_CODE,
) -> pd.DataFrame:
    """Shift each adjacent importance gap by one verbal category up and down.

    Changes that leave the interval ``[lo, hi]`` are skipped.
    """
    base = evaluate(problem, a, b)
    ordered = [problem.criteria[j] for j in problem.importance_order]
    rows = []
    for r in range(len(problem.importance_gaps)):
        for sign in (+1, -1):
            new = problem.importance_gaps[r] + sign * step
            if new < lo or new > hi:
                continue
            gaps = list(problem.importance_gaps)
            gaps[r] = new
            result = evaluate(problem, a, b, importance_gaps=gaps)
            top = result["V"].sort_values(ascending=False)
            rows.append(
                {
                    "Gap": f"{ordered[r]} – {ordered[r + 1]}",
                    "Change": f"{problem.importance_gaps[r]:g} → {new:g}",
                    "First": result["best"],
                    "Switches first place": result["best"] != base["best"],
                    "Lead of first over second": float(top.iloc[0] - top.iloc[1]),
                }
            )
    return pd.DataFrame(rows)


def crossover_baseline(
    problem: Problem,
    b: float,
    i: int = 0,
    k: int = 1,
    active: Optional[Sequence[int]] = None,
) -> Optional[dict]:
    """Criterion baseline ``a*`` at which alternatives ``i`` and ``k`` tie (Section 3.2).

    With ``h_j = (y_ij - y_kj) / (m b + s_j)`` the sign of ``V_i - V_k`` equals the
    sign of ``a H + J`` where ``H = sum h_j`` and ``J = sum D_j h_j`` (Eq. 54-56).
    ``i`` and ``k`` index the active alternatives. Returns ``None`` when
    ``H = 0``; ``a_star`` and ``ratio`` are ``None`` when no positive root exists.
    """
    Y = local_values(problem, active).to_numpy()
    m = Y.shape[0]
    s = Y.sum(axis=0)
    h = (Y[i] - Y[k]) / (m * b + s)
    W = criterion_weights(problem.importance_gaps, 1.0)
    D_by_criterion = np.zeros(problem.n)
    for position, j in enumerate(problem.importance_order):
        D_by_criterion[j] = W["D"].iloc[position]
    H = float(h.sum())
    J = float((D_by_criterion * h).sum())
    if H == 0:
        return None
    a_star = -J / H
    E = float(np.sum(problem.importance_gaps))
    positive = a_star > 0
    return dict(
        H=H,
        J=J,
        a_star=a_star if positive else None,
        ratio=(1 + E / a_star) if positive else None,
    )


def remove_alternative(problem: Problem, a: float, b: float, remove: Sequence[int]) -> dict:
    """Drop alternatives, keep the full-set criterion weights and recompute scores (Step 9)."""
    full = evaluate(problem, a, b)
    removed = set(remove)
    keep = [i for i in range(problem.m) if i not in removed]
    return evaluate(problem, a, b, active=keep, weights=full["w"])
