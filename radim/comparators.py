"""Comparator procedures used in the fare-system benchmark (Section 3.6).

The SWARA weights follow the score-difference procedure of Bac (2020) and the
WASPAS score follows Zavadskas et al. (2012). They are provided only so that
the comparison reported in the manuscript can be reproduced.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .core import BENEFIT, COST


def swara_weights(scores: Sequence[float]) -> np.ndarray:
    """Normalized SWARA weights from importance scores (original criterion order).

    Criteria are ranked by score; the first corrected weight is 1 and each
    subsequent corrected weight equals the preceding one divided by one plus
    the adjacent difference in the original importance scores.
    """
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="stable")
    corrected = [1.0]
    for position in range(1, len(order)):
        difference = s[order[position - 1]] - s[order[position]]
        corrected.append(corrected[-1] / (1.0 + difference))
    weights = np.zeros(len(s))
    weights[order] = np.asarray(corrected) / np.sum(corrected)
    return weights


def waspas_scores(
    X: np.ndarray, kinds: Sequence[str], weights: Sequence[float], lam: float = 0.5
) -> np.ndarray:
    """WASPAS scores ``lam * WSM + (1 - lam) * WPM`` for an ``m x n`` matrix.

    Benefit observations are divided by the column maximum; cost observations
    are the column minimum divided by the observation.
    """
    X = np.asarray(X, dtype=float)
    w = np.asarray(weights, dtype=float)
    T = np.zeros_like(X)
    for j, kind in enumerate(kinds):
        if kind == BENEFIT:
            T[:, j] = X[:, j] / X[:, j].max()
        elif kind == COST:
            T[:, j] = X[:, j].min() / X[:, j]
        else:
            raise ValueError("WASPAS is defined for numeric criteria only.")
    return lam * (T @ w) + (1.0 - lam) * np.prod(T**w, axis=1)
