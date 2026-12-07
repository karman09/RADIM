"""Reproduce the numerical results reported in the manuscript.

Usage::

    python validate.py

The exit status is non-zero if any check fails. Every table of numerical
results in Section 3 and Appendices A-B is covered, including the
SWARA-WASPAS comparator of Section 3.6.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radim import (  # noqa: E402
    DEFAULT_A, DEFAULT_B, baseline_grid, calibrate_baseline, criterion_weights,
    crossover_baseline, evaluate, gap_perturbations, remove_alternative,
)
from radim import examples as ex  # noqa: E402
from radim.comparators import swara_weights, waspas_scores  # noqa: E402

GRID = [0.5, 1, 2, 5]
failures: list = []
total = 0


def check(name: str, got, want, tol: float = 6e-5) -> None:
    """Compare ``got`` with ``want`` within an absolute tolerance and record the outcome."""
    global total
    total += 1
    got, want = np.asarray(got, float), np.asarray(want, float)
    ok = got.shape == want.shape and np.allclose(got, want, atol=tol, rtol=0)
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        failures.append(name)
        print("   got ", np.round(got, 6), "\n   want", np.round(want, 6))


def supplier_checks() -> None:
    """Section 3.1-3.2: Tables 4, 5, 6, B1 and the gap perturbations."""
    p = ex.supplier()
    r = evaluate(p, 1, 1)
    check("Reference baselines are a = b = 1", [DEFAULT_A, DEFAULT_B], [1, 1], tol=0)
    check("Supplier weights (0.5, 2/7, 1/7, 1/14)", r["w"], [0.5, 2 / 7, 1 / 7, 1 / 14])
    check("Table 4 local values", r["Y"],
          [[.6, 1, 0, 1], [1, 0, .25, .6], [0, .75, 1, 0], [.8, .5, .5, .4]])
    check("Table 5 allocations p_ij", r["P"],
          [[.25, .32, .1739, .3333], [.3125, .16, .2174, .2667],
           [.1563, .28, .3478, .1667], [.2813, .24, .2609, .2333]], tol=1e-4)
    check("Table 5 scores V", r["V"], [.2651, .2521, .2197, .2631], tol=1e-4)
    check("Table 5 ranking A1 > A4 > A2 > A3", r["rank"], [1, 3, 4, 2], tol=0)
    check("Section 3.1 lead V1 - V4 = 0.001953", r["V"].iloc[0] - r["V"].iloc[3], 0.001953, tol=1e-6)
    c = r["w"].to_numpy() / (4 + r["Y"].sum().to_numpy())
    check("Normalized effective coefficients c_j", c / c.sum(), [.4865, .2847, .1547, .0741], tol=1e-4)

    table6 = {
        (.5, .5): [.270650, .255431, .202546, .271374], (.5, 1): [.264378, .254223, .216725, .264675],
        (.5, 2): [.258924, .252840, .229214, .259023], (.5, 5): [.254168, .251411, .240235, .254187],
        (1, .5): [.271674, .252282, .206923, .269121], (1, 1): [.265083, .252068, .219719, .263130],
        (1, 2): [.259356, .251518, .231051, .258075], (1, 5): [.254368, .250799, .241086, .253748],
        (2, .5): [.273039, .248084, .212760, .266117], (2, 1): [.266023, .249195, .223712, .261071],
        (2, 2): [.259933, .249756, .233500, .256811], (2, 5): [.254635, .249982, .242221, .253162],
        (5, .5): [.274951, .242206, .220931, .261912], (5, 1): [.267338, .245173, .229301, .258188],
        (5, 2): [.260741, .247289, .236929, .255041], (5, 5): [.255008, .248839, .243810, .252342],
    }
    grid = baseline_grid(p, GRID, GRID)
    for _, row in grid.iterrows():
        check(f"Table 6, a = {row.a:g}, b = {row.b:g}", [row[f"V[A{i}]"] for i in range(1, 5)],
              table6[(row.a, row.b)], tol=1e-6)
    check("Table 6: A4 first in the four a = 0.5 settings", (grid["First"] == "A4").sum(), 4, tol=0)

    table_b1 = {0.5: (0.0888592, -0.0531194, 0.59779, 11.037), 1: (0.0617935, -0.0344565, 0.55761, 11.760),
                2: (0.0382677, -0.0203252, 0.53113, 12.297), 5: (0.0178276, -0.0091442, 0.51293, 12.698)}
    for b, (H, J, a_star, ratio) in table_b1.items():
        cx = crossover_baseline(p, b, 0, 3)
        check(f"Table B1, b = {b:g}: H, J, a*, ratio", [cx["H"], cx["J"], cx["a_star"], cx["ratio"]],
              [H, J, a_star, ratio], tol=6e-4)
    for b, want in {0.5: 0.5978, 1: 0.5576, 2: 0.5311, 5: 0.5129}.items():
        check(f"Equation 56, a* at b = {b:g}", crossover_baseline(p, b, 0, 3)["a_star"], want, tol=1e-4)

    leads = {0.5: -0.000348, 1: -0.000039, 2: 0.000059, 5: 0.000054}
    for b, want in leads.items():
        V = evaluate(p, 0.55, b)["V"]
        check(f"Section 3.2: V1 - V4 at a = 0.55, b = {b:g}", V.iloc[0] - V.iloc[3], want, tol=1e-6)

    gp = gap_perturbations(p, 1, 1)
    check("Six gap scenarios", len(gp), 6, tol=0)
    check("Three scenarios switch first place", int(gp["Switches first place"].sum()), 3, tol=0)
    switching = gp[gp["Switches first place"]].sort_values("Lead of first over second")
    check("Leads 0.000261, 0.000639, 0.001784", switching["Lead of first over second"],
          [.000261, .000639, .001784], tol=1e-6)

    ws = r["Y"].to_numpy() @ r["w"].to_numpy()
    check("Section 4: unnormalized weighted sum (supplier)", ws, [.6571, .5786, .3571, .6429], tol=1e-4)


def weighting_checks() -> None:
    """Sections 3.3-3.5: Tables 7, 8 and 9."""
    names, gaps, z = ex.figueira_roy_weights()
    a = calibrate_baseline(gaps, z)
    W = criterion_weights(gaps, a)
    check("Table 7: a = 12/11", a, 12 / 11, tol=1e-12)
    check("Table 7: U = 507/11", W.attrs["U"], 507 / 11, tol=1e-9)
    pct = dict(zip(names, W["w"] * 100))
    for label, key, want in [("c, g, l", "c", 2.3669), ("d", "d", 4.5365), ("b, f, i, j", "b", 8.8757),
                             ("e", "e", 11.0454), ("a, h", "a", 13.2150), ("k", "k", 15.3846)]:
        check(f"Table 7: weight of {label} (%)", pct[key], want, tol=1e-3)
    check("Table 7: weights sum to one", W["w"].sum(), 1, tol=1e-12)

    a = calibrate_baseline([3, 2], 4)
    check("Table 8: a = 5/3", a, 5 / 3, tol=1e-12)
    check("Table 8: weights (%) 13.8889, 30.5556, 55.5556", criterion_weights([3, 2], a)["w"].to_numpy() * 100,
          [55.5556, 30.5556, 13.8889], tol=1e-3)

    names, gaps, a = ex.sustainable_energy_weights()
    W = criterion_weights(gaps, a)
    check("Table 9: U = 99", W.attrs["U"], 99, tol=1e-9)
    pct = dict(zip(names, W["w"] * 100))
    table9 = {"E1": 7.07, "E2": 7.07, "E3": 3.03, "E4": 15.15, "En1": 3.03, "En2": 6.06, "En3": 9.09,
              "En4": 9.09, "S1": 10.10, "S2": 12.12, "S3": 6.06, "S4": 12.12}
    check("Table 9: twelve weights (%)", [pct[k] for k in table9], list(table9.values()), tol=5e-3)


def fare_checks() -> None:
    """Section 3.6 and Appendices A-B: Tables 11-16, B2, B3 and B4."""
    p1 = ex.fare("DM1")
    check("DM1 gaps (3, 2, 1, 2, 1, 5, 1, 1, 2)", p1.importance_gaps, [3, 2, 1, 2, 1, 5, 1, 1, 2], tol=0)
    r1 = evaluate(p1, 1, 1)
    check("DM1 weights (19, 10, 16, 1, 14, 5, 3, 11, 13, 4) / 96", r1["w"],
          np.array([19, 10, 16, 1, 14, 5, 3, 11, 13, 4]) / 96, tol=1e-9)
    check("DM1 T = 86 and U = 96", [r1["W"].attrs["T"], r1["W"].attrs["U"]], [86, 96], tol=0)
    check("Table 11: RADIM weights in importance order", r1["W"]["w"],
          [.1979, .1667, .1458, .1354, .1146, .1042, .0521, .0417, .0313, .0104], tol=6e-5)
    sw = swara_weights(ex.FARE_SCORES["DM1"])
    order = p1.importance_order
    check("Table 11: SWARA weights in importance order", sw[order],
          [.1499, .1304, .1185, .1129, .1026, .0977, .0782, .0745, .0709, .0645], tol=5e-5)
    table12 = {"C1 Transaction time": [0, .75, 1, .9], "C2 Dwell time": [0, .9, 1, .9],
               "C3 On-time performance": [0, .5, 1, 1], "C6 Service coverage": [1, .667, 0, .333],
               "C7 Safety": [1, .75, 0, .75], "C8 Security": [.5, 1, 0, 1],
               "C9 Transfer time/delay": [0, .25, 1, .75], "C10 Transit time reliability": [0, .5, 1, 1]}
    for crit, want in table12.items():
        check(f"Table 12: local values of {crit}", r1["Y"][crit], want, tol=5e-4)
    check("Table 13: RADIM scores", r1["V"], [.177159, .251673, .278596, .292573], tol=1e-6)
    check("Section 3.6: allocation p_21 = 1.75 / 6.65", r1["P"].iloc[1, 0], 1.75 / 6.65, tol=1e-9)

    waspas_b2 = {
        "DM1": [.541245, .742535, .870140, .873584], "DM2": [.517554, .728012, .905382, .904720],
        "DM3": [.688797, .784864, .816372, .842702], "DM4": [.478569, .635315, .847114, .779981],
        "DM5": [.677580, .731375, .836962, .821542],
    }
    table16 = {"DM1": [.1772, .2517, .2786, .2926], "DM2": [.1755, .2448, .2937, .2859],
               "DM3": [.2081, .2475, .2750, .2694], "DM4": [.1862, .2454, .2964, .2720],
               "DM5": [.1923, .2429, .2975, .2673]}
    wins = {"DM1": (0, 16), "DM2": (13, 3), "DM3": (13, 3), "DM4": (16, 0), "DM5": (16, 0)}
    radim_scores, waspas_all, grids = {}, [], {}
    for dm in ex.FARE_DMS:
        p = ex.fare(dm)
        res = evaluate(p, 1, 1)
        radim_scores[dm] = res["V"].to_numpy()
        check(f"Table 16: {dm} RADIM scores", radim_scores[dm], table16[dm], tol=1e-4)
        grid = baseline_grid(p, GRID, GRID)
        grids[dm] = grid
        check(f"Table 16: {dm} A3 / A4 first places {wins[dm]}",
              [(grid["First"] == ex.FARE_ALTS[2]).sum(), (grid["First"] == ex.FARE_ALTS[3]).sum()],
              wins[dm], tol=0)
        scores = waspas_scores(p.X, p.kinds, swara_weights(ex.FARE_SCORES[dm]))
        waspas_all.append(scores)
        check(f"Table B2: {dm} SWARA-WASPAS scores", scores, waspas_b2[dm], tol=1e-6)
        expected = ["A3", "A4"][int(dm in ("DM1", "DM3"))]
        check(f"Table 16: {dm} WASPAS winner {expected}", scores.argmax() + 1, int(expected[1]), tol=0)
    check("Table 16: group RADIM scores", np.mean(list(radim_scores.values()), axis=0),
          [.1878, .2465, .2883, .2774], tol=1e-4)
    check("Section 3.6: group SWARA-WASPAS scores of A3 and A4", np.mean(waspas_all, axis=0)[2:],
          [.8552, .8445], tol=1e-4)
    group_first = np.mean([g[[f"V[{a}]" for a in ex.FARE_ALTS]].to_numpy() for g in grids.values()],
                          axis=0).argmax(axis=1)
    check("Table 16: group A3 first in 16 of 16 settings", (group_first == 2).sum(), 16, tol=0)
    check("DM4 uncapped (eight-unit gap) scores", evaluate(ex.fare("DM4", cap=None), 1, 1)["V"],
          [.1821, .2452, .2997, .2730], tol=1e-4)
    check("Only DM4 exceeds the five-unit gap",
          [max(ex.scores_to_gaps(ex.FARE_SCORES[d], 0.05, None)[1]) > 5 for d in ex.FARE_DMS],
          [False, False, False, True, False], tol=0)

    r_sw = evaluate(p1, 1, 1, weights=pd.Series(sw, index=p1.criteria))
    check("Table 14: SWARA weights with RADIM scoring", r_sw["V"], [.1869, .2521, .2705, .2904], tol=1e-4)
    check("Table 14: RADIM weights with WASPAS scoring", waspas_scores(p1.X, p1.kinds, r1["w"].to_numpy()),
          [.5024, .7220, .9031, .8647], tol=1e-4)

    table15 = {
        (.5, .5): [.1435, .2520, .2926, .3119], (.5, 1): [.1762, .2516, .2794, .2928],
        (.5, 2): [.2042, .2511, .2682, .2765], (.5, 5): [.2286, .2506, .2585, .2624],
        (1, .5): [.1450, .2521, .2914, .3115], (1, 1): [.1772, .2517, .2786, .2926],
        (1, 2): [.2048, .2512, .2677, .2763], (1, 5): [.2289, .2506, .2582, .2623],
        (2, .5): [.1475, .2522, .2893, .3110], (2, 1): [.1789, .2518, .2772, .2922],
        (2, 2): [.2059, .2512, .2668, .2761], (2, 5): [.2294, .2506, .2578, .2622],
        (5, .5): [.1527, .2526, .2848, .3099], (5, 1): [.1824, .2520, .2741, .2914],
        (5, 2): [.2081, .2514, .2649, .2756], (5, 5): [.2304, .2507, .2570, .2620],
    }
    for _, row in grids["DM1"].iterrows():
        check(f"Table 15, a = {row.a:g}, b = {row.b:g}", [row[f"V[{x}]"] for x in ex.FARE_ALTS],
              table15[(row.a, row.b)], tol=5e-5)

    for dm, grid in grids.items():
        expected = []
        for _, row in grid.iterrows():
            if dm == "DM1":
                expected.append("A4")
            elif dm in ("DM2", "DM3"):
                expected.append("A4" if row.a == 5 and row.b >= 1 else "A3")
            else:
                expected.append("A3")
        got = [s[:2] for s in grid["First"]]
        check(f"Table B3: {dm} first-ranked system in 16 settings", int(got == expected), 1, tol=0)

    for dm in ex.FARE_DMS:
        p = ex.fare(dm)
        r = evaluate(p, 1, 1)
        wsm = r["Y"].to_numpy() @ r["w"].to_numpy()
        check(f"Section 4: unnormalized weighted sum selects the RADIM winner ({dm})", wsm.argmax(),
              r["V"].to_numpy().argmax(), tol=0)

    rm = remove_alternative(p1, 1, 1, [0])
    check("Table B4: three-system scores", rm["V"], [.252483, .382744, .364773], tol=1e-6)
    check("Table B4: criterion weights unchanged", rm["w"], r1["w"], tol=1e-12)


def main() -> int:
    """Run all checks and return the process exit status."""
    supplier_checks()
    weighting_checks()
    fare_checks()
    print(f"\n{total - len(failures)}/{total} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
