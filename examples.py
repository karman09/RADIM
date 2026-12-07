"""Worked examples from the manuscript (Section 3 and Appendix A)."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .core import BENEFIT, COST, QUAL, Problem


def blank_problem() -> Problem:
    """An editable starting point: three alternatives, three benefit criteria."""
    return Problem(
        alternatives=["A1", "A2", "A3"],
        criteria=["C1", "C2", "C3"],
        kinds=[BENEFIT, BENEFIT, BENEFIT],
        X=np.array([[3.0, 2.0, 1.0], [2.0, 3.0, 2.0], [1.0, 1.0, 3.0]]),
        importance_order=[0, 1, 2],
        importance_gaps=[1.0, 1.0],
    )


def supplier() -> Problem:
    """Section 3.1, Table 3: four suppliers, three measured criteria, one qualitative."""
    return Problem(
        alternatives=["A1", "A2", "A3", "A4"],
        criteria=["C1 Quality", "C2 Cost", "C3 Delivery time", "C4 Technical advice"],
        kinds=[BENEFIT, COST, COST, QUAL],
        X=np.array(
            [[85, 100, 7, 1], [95, 120, 6, 2], [70, 105, 3, 4], [90, 110, 5, 3]], dtype=float
        ),
        importance_order=[0, 1, 2, 3],
        importance_gaps=[3, 2, 1],
        qual_gaps={3: [2, 1, 2]},  # preference order A1 > A2 > A4 > A3
    )


# -----------------------------------------------------------------------------
# Fare systems (Bac, 2020), Appendix A
# -----------------------------------------------------------------------------
FARE_CRITERIA = [
    "C1 Transaction time", "C2 Dwell time", "C3 On-time performance", "C4 Ridership",
    "C5 Service reliability", "C6 Service coverage", "C7 Safety", "C8 Security",
    "C9 Transfer time/delay", "C10 Transit time reliability",
]
FARE_KINDS = [COST, COST, BENEFIT, BENEFIT, BENEFIT, BENEFIT, BENEFIT, BENEFIT, COST, BENEFIT]
FARE_ALTS = ["A1 Traditional", "A2 Smart card 1", "A3 Smart card 2", "A4 Smart card 3"]

#: Table A1: importance scores in original criterion order.
FARE_SCORES: Dict[str, List[float]] = {
    "DM1": [1.00, 0.55, 0.85, 0.10, 0.75, 0.30, 0.20, 0.60, 0.70, 0.25],
    "DM2": [0.80, 0.65, 1.00, 0.30, 0.70, 0.45, 0.10, 0.20, 0.90, 0.40],
    "DM3": [0.70, 0.95, 1.00, 0.35, 0.65, 0.50, 0.05, 0.45, 0.85, 0.15],
    "DM4": [0.75, 0.70, 1.00, 0.10, 0.80, 0.30, 0.15, 0.20, 0.90, 0.05],
    "DM5": [0.65, 0.40, 0.95, 0.80, 0.35, 0.45, 0.05, 0.50, 1.00, 0.15],
}

#: Table A2: performance observations (rows A1..A4, columns C1..C10).
FARE_X: Dict[str, List[List[float]]] = {
    "DM1": [[120, 150, 4, 4, 4, 7, 7, 4, 16, 2], [45, 60, 5, 5, 5, 6, 6, 5, 14, 4],
            [20, 50, 6, 6, 6, 4, 3, 3, 8, 6], [30, 60, 6, 6, 6, 5, 6, 5, 10, 6]],
    "DM2": [[180, 300, 4, 4, 4, 7, 7, 4, 20, 1], [120, 180, 6, 4, 5, 5, 7, 6, 11, 4],
            [30, 100, 7, 5, 6, 5, 3, 4, 10, 5], [40, 120, 7, 5, 5, 5, 7, 6, 10, 5]],
    "DM3": [[100, 180, 5, 6, 6, 6, 6, 6, 10, 3], [60, 110, 6, 6, 5, 6, 6, 5, 9, 5],
            [30, 75, 7, 7, 4, 3, 2, 3, 7, 7], [30, 120, 7, 7, 5, 4, 5, 5, 9, 7]],
    "DM4": [[150, 240, 3, 6, 2, 7, 7, 7, 15, 2], [90, 120, 4, 6, 6, 6, 6, 6, 12, 3],
            [15, 90, 7, 7, 7, 4, 3, 2, 8, 7], [30, 100, 6, 7, 6, 4, 6, 6, 12, 7]],
    "DM5": [[180, 210, 3, 5, 4, 7, 7, 7, 20, 4], [150, 180, 4, 6, 4, 7, 6, 6, 18, 4],
            [30, 150, 6, 6, 5, 3, 3, 3, 15, 7], [60, 160, 5, 6, 4, 5, 6, 6, 18, 7]],
}

#: Decision-maker identifiers in the order of the manuscript.
FARE_DMS: Tuple[str, ...] = tuple(FARE_SCORES)


def scores_to_gaps(
    scores: Sequence[float], delta: float = 0.05, cap: Optional[float] = 5
) -> Tuple[List[int], List[float]]:
    """Convert importance scores to a criterion order and adjacent gap codes.

    Criteria are ranked by descending score and each adjacent difference is
    divided by ``delta`` (score units per gap unit). Gaps are optionally capped
    at ``cap``; use ``cap=None`` for the uncapped numerical extension.

    Returns
    -------
    tuple
        ``(order, gaps)`` with ``order`` the criterion indices from most to
        least important.
    """
    order = sorted(range(len(scores)), key=lambda j: -scores[j])
    gaps: List[float] = []
    for r in range(len(order) - 1):
        gap = round((scores[order[r]] - scores[order[r + 1]]) / delta, 6)
        gaps.append(min(gap, cap) if cap is not None else gap)
    return order, gaps


def fare(dm: str = "DM1", delta: float = 0.05, cap: Optional[float] = 5) -> Problem:
    """Section 3.6: fare-system problem of one decision maker."""
    order, gaps = scores_to_gaps(FARE_SCORES[dm], delta, cap)
    return Problem(
        alternatives=list(FARE_ALTS),
        criteria=list(FARE_CRITERIA),
        kinds=list(FARE_KINDS),
        X=np.array(FARE_X[dm], dtype=float),
        importance_order=order,
        importance_gaps=gaps,
    )


# -----------------------------------------------------------------------------
# Weighting-only examples (Sections 3.3 and 3.5)
# -----------------------------------------------------------------------------
def _gaps_for_tied_groups(
    groups: Sequence[Sequence[str]], level_gaps: Sequence[float]
) -> Tuple[List[str], List[float]]:
    """Expand groups of tied criteria (descending importance) to individual gaps.

    ``level_gaps[g]`` separates group ``g`` from group ``g + 1``; gaps inside a
    group are zero.
    """
    names: List[str] = []
    gaps: List[float] = []
    for g, members in enumerate(groups):
        for k, name in enumerate(members):
            names.append(name)
            last_in_group = k == len(members) - 1
            if g < len(groups) - 1 or not last_in_group:
                gaps.append(level_gaps[g] if last_in_group else 0)
    return names, gaps


def figueira_roy_weights() -> Tuple[List[str], List[float], float]:
    """Section 3.3 (Figueira and Roy, 2002): names, gaps and endpoint ratio ``z = 6.5``."""
    groups = [["k"], ["a", "h"], ["e"], ["b", "f", "i", "j"], ["d"], ["c", "g", "l"]]
    names, gaps = _gaps_for_tied_groups(groups, [1, 1, 1, 2, 1])
    return names, gaps, 6.5


def sustainable_energy_weights() -> Tuple[List[str], List[float], float]:
    """Section 3.5 (Huang et al., 2026a, restoration s3): names, gaps and baseline ``a = 3``."""
    groups = [["E4"], ["S2", "S4"], ["S1"], ["En3", "En4"], ["E1", "E2"], ["En2", "S3"],
              ["E3", "En1"]]
    names, gaps = _gaps_for_tied_groups(groups, [3, 2, 1, 2, 1, 3])
    return names, gaps, 3.0


#: Examples offered in the web application.
EXAMPLES: Dict[str, Callable[[], Problem]] = {
    "Supplier selection (Section 3.1)": supplier,
    **{f"Fare systems, {dm} (Section 3.6)": (lambda dm=dm: fare(dm)) for dm in FARE_DMS},
}
