"""RADIM Explorer: a web interface for the Ranked Additive Difference Importance Method.

Run locally with ``streamlit run app.py``. All calculations are delegated to the
``radim`` package, so every displayed number can be reproduced from a script.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from radim import (
    DEFAULT_A, DEFAULT_B, GAP_LABELS, MAX_GAP_CODE, Problem, __version__, baseline_grid,
    calibrate_baseline, criterion_weights, crossover_baseline, evaluate, gap_perturbations,
    remove_alternative, sensitivity_baseline,
)
from radim import examples as ex

ROOT = Path(__file__).parent
BLUE, GREY = "#257de0", "#9c9c9c"
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TYPES = {
    "Benefit (higher is better)": "benefit",
    "Cost (lower is better)": "cost",
    "Qualitative (rank + gaps)": "qualitative",
}
TYPE_BY_KIND = {kind: label for label, kind in TYPES.items()}
SENSITIVITY_GRID = [0.5, 1.0, 2.0, 5.0]

MODE_REFERENCE = f"Reference value (a = {DEFAULT_A:g})"
MODE_CUSTOM = "Custom value"
MODE_CALIBRATE = "Calibrate from endpoint ratio z (Eq. 6)"
MODE_SENSITIVITY = "T / [n(n−1)] (sensitivity rule)"
A_MODES = [MODE_REFERENCE, MODE_CUSTOM, MODE_CALIBRATE, MODE_SENSITIVITY]

st.set_page_config(page_title="RADIM Explorer", page_icon="📐", layout="wide")
st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1280px;}
h1 {font-weight: 650; letter-spacing: -0.01em;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
.small {color: #666; font-size: 0.85rem;}
</style>""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# State management
# -----------------------------------------------------------------------------
def init_settings() -> None:
    """Create the baseline settings with their reference values on first use."""
    state = st.session_state
    state.setdefault("a_mode", MODE_REFERENCE)
    state.setdefault("a_custom", DEFAULT_A)
    state.setdefault("z_ratio", 5.0)
    state.setdefault("b_value", DEFAULT_B)
    state.setdefault("allow_ext", False)


def reset_settings() -> None:
    """Restore the reference baselines a = b = 1."""
    st.session_state.update(a_mode=MODE_REFERENCE, a_custom=DEFAULT_A, b_value=DEFAULT_B)


def load_problem(problem: Problem, origin: Optional[str] = None) -> None:
    """Replace the working problem and refresh every editor widget.

    ``origin`` names the source of the problem (an example title or an upload) so
    that the interface can tell the user what is currently loaded.
    """
    state = st.session_state
    state["origin"] = origin
    state["ver"] = state.get("ver", 0) + 1
    state["alts"] = pd.DataFrame({"Alternative": problem.alternatives})
    rank = np.empty(problem.n, dtype=int)
    for position, j in enumerate(problem.importance_order):
        rank[j] = position + 1
    state["crit"] = pd.DataFrame(
        {
            "Criterion": problem.criteria,
            "Type": [TYPE_BY_KIND[k] for k in problem.kinds],
            "Importance rank": rank,
        }
    )
    state["X"] = np.asarray(problem.X, dtype=float).copy()
    state["imp_gaps"] = list(problem.importance_gaps)
    state["qgaps"] = {int(k): list(v) for k, v in problem.qual_gaps.items()}


def problem_to_json(problem: Problem) -> str:
    """Serialize a problem to JSON."""
    return json.dumps(
        dict(
            alternatives=problem.alternatives,
            criteria=problem.criteria,
            kinds=problem.kinds,
            X=np.asarray(problem.X).tolist(),
            importance_order=problem.importance_order,
            importance_gaps=problem.importance_gaps,
            qual_gaps={str(k): v for k, v in problem.qual_gaps.items()},
        ),
        indent=2,
    )


def problem_from_json(text: str) -> Problem:
    """Deserialize a problem written by :func:`problem_to_json`."""
    d = json.loads(text)
    return Problem(
        d["alternatives"], d["criteria"], d["kinds"], np.array(d["X"], float),
        d["importance_order"], d["importance_gaps"],
        {int(k): v for k, v in d.get("qual_gaps", {}).items()},
    )


def fit(values, length: int, fill: float = 0.0) -> List[float]:
    """Truncate or pad ``values`` with ``fill`` to exactly ``length`` entries."""
    values = list(values)[:length]
    return values + [fill] * (length - len(values))


def assemble() -> Tuple[Optional[Problem], List[str]]:
    """Build a :class:`Problem` from the editors; return it with any input errors."""
    state = st.session_state
    alternatives = [str(x).strip() for x in state["alts"]["Alternative"].dropna()]
    crit = state["crit"].dropna(subset=["Criterion"])
    names = [str(x).strip() for x in crit["Criterion"]]
    errors: List[str] = []
    if len(set(alternatives)) != len(alternatives) or any(x == "" for x in alternatives):
        errors.append("Alternative names must be non-empty and unique.")
    if len(set(names)) != len(names) or any(x == "" for x in names):
        errors.append("Criterion names must be non-empty and unique.")
    m, n = len(alternatives), len(names)
    if m < 2 or n < 2:
        errors.append("Define at least two alternatives and two criteria.")
    if errors:
        return None, errors
    kinds = [TYPES.get(t, "benefit") for t in crit["Type"]]
    X = np.zeros((m, n))
    previous = state["X"]
    rows, cols = min(m, previous.shape[0]), min(n, previous.shape[1])
    X[:rows, :cols] = previous[:rows, :cols]
    for j, kind in enumerate(kinds):  # default rank order for new qualitative columns
        if kind == "qualitative" and sorted(X[:, j].tolist()) != list(range(1, m + 1)):
            X[:, j] = np.arange(1, m + 1)
    state["X"] = X
    try:
        ranks = crit["Importance rank"].astype(int).tolist()
    except (TypeError, ValueError):
        return None, ["Importance ranks must be whole numbers."]
    if sorted(ranks) != list(range(1, n + 1)):
        return None, [f"Importance ranks must be a permutation of 1..{n} (1 = most important)."]
    order = [int(i) for i in np.argsort(ranks)]
    importance_gaps = fit(state["imp_gaps"], n - 1)
    qual_gaps = {j: fit(state["qgaps"].get(j, []), m - 1) for j, k in enumerate(kinds) if k == "qualitative"}
    problem = Problem(alternatives, names, kinds, X, order, importance_gaps, qual_gaps)
    errors = problem.validate()
    return (None if errors else problem), errors


GAP_OPTIONS = [f"{code} – {label}" for code, label in GAP_LABELS.items()]


def gap_column(values, max_code: float, title: str):
    """Return the editor column configuration and display values for a gap column.

    Gaps on the verbal scale (whole numbers 0-5) are edited through a list of
    verbal labels. If a value lies outside that scale, for example under the
    numerical extension, the column falls back to numeric entry.
    """
    on_scale = all(float(v).is_integer() and 0 <= v <= MAX_GAP_CODE for v in values)
    if on_scale and max_code <= MAX_GAP_CODE:
        shown = [GAP_OPTIONS[int(v)] for v in values]
        return st.column_config.SelectboxColumn(title, options=GAP_OPTIONS, required=True), shown, True
    config = st.column_config.NumberColumn(title, min_value=0.0, max_value=max_code, step=1.0, required=True)
    return config, [float(v) for v in values], False


def read_gaps(column, categorical: bool) -> List[float]:
    """Convert an edited gap column back to numeric gap codes."""
    if categorical:
        return [float(str(x).split(" ", 1)[0]) if pd.notna(x) else 0.0 for x in column]
    return [float(x) if pd.notna(x) else 0.0 for x in column]


def parse_values(text: str) -> Optional[List[float]]:
    """Parse a comma-separated list of positive numbers; return ``None`` if invalid."""
    try:
        values = [float(x) for x in text.split(",") if x.strip()]
    except ValueError:
        return None
    if not values or any(v <= 0 for v in values) or len(set(values)) != len(values):
        return None
    return values


init_settings()
if "ver" not in st.session_state:
    load_problem(ex.supplier(), origin="Supplier selection (Section 3.1)")


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("RADIM Explorer")
    st.caption(f"Reference implementation v{__version__}")

    st.subheader("Problem")
    choice = st.selectbox("Manuscript example", ["(select)"] + list(ex.EXAMPLES))
    if st.button("Load example", disabled=choice.startswith("(")):
        load_problem(ex.EXAMPLES[choice](), origin=choice)
        st.rerun()
    if st.button("Start a new problem"):
        load_problem(ex.blank_problem())
        st.rerun()
    uploaded = st.file_uploader("Open a saved problem (.json)", type="json")
    if uploaded is not None and st.session_state.get("_uploaded") != uploaded.file_id:
        st.session_state["_uploaded"] = uploaded.file_id
        try:
            load_problem(problem_from_json(uploaded.getvalue().decode("utf-8")), origin=f"Uploaded file {uploaded.name}")
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"The file is not a valid RADIM problem: {exc}")
        else:
            st.rerun()

    st.divider()
    st.subheader("Baselines")
    st.caption(f"The reference values a = {DEFAULT_A:g} and b = {DEFAULT_B:g} are used throughout the manuscript.")
    gaps_now = fit(st.session_state["imp_gaps"], len(st.session_state["crit"].dropna(subset=["Criterion"])) - 1)
    mode = st.radio(
        "Criterion baseline a", A_MODES, key="a_mode",
        help="Controls how far the criterion weights are pulled toward equality. A larger a gives more "
             "equal weights; a smaller a gives a steeper spread. a = 1 is the reference value.",
    )
    if mode == MODE_REFERENCE:
        a = DEFAULT_A
    elif mode == MODE_CUSTOM:
        a = st.number_input("a (> 0)", min_value=0.01, step=0.5, format="%.4f", key="a_custom")
    elif mode == MODE_CALIBRATE:
        z = st.number_input("Endpoint ratio z = w_best / w_worst (> 1)", min_value=1.01, step=0.5, key="z_ratio")
        try:
            a = calibrate_baseline(gaps_now, z)
            st.caption(f"a = E / (z − 1) = {a:.6f}")
        except ValueError as exc:
            st.error(str(exc))
            a = DEFAULT_A
    else:
        a_rule = sensitivity_baseline(gaps_now)
        a = a_rule if a_rule else DEFAULT_A
        st.caption(f"a = {a:.6f}" if a_rule else "All gaps are zero: the weights are equal for any a.")
    b = st.number_input(
        "Local baseline b (> 0)", min_value=0.01, step=0.5, format="%.4f", key="b_value",
        help="A technical scaling constant for the local allocations. It is not elicited from the decision "
             "maker; b = 1 is the reference value and is varied only as a robustness check.",
    )
    st.button("Reset to reference values", on_click=reset_settings)

    st.divider()
    with st.expander("Advanced"):
        extended = st.toggle(
            "Allow gap codes above 5", key="allow_ext",
            help="The verbal scale spans 0–5 (Table 2). Larger values are a numerical extension, "
                 "for example the eight-unit gap of DM4 in Section 3.6.",
        )

GAP_MAX = 50.0 if extended else MAX_GAP_CODE


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.title("RADIM Explorer")
st.markdown(
    "**Ranked Additive Difference Importance Method (RADIM)**: criterion weighting and evaluation of "
    "alternatives from ranked criteria and adjacent gap judgments."
)
first_visit = not st.session_state.get("quick_start_seen", False)
st.session_state["quick_start_seen"] = True
with st.expander("Quick start", expanded=first_visit):
    st.markdown(
        """
1. **Problem.** List the alternatives and criteria, choose each criterion's type, and rank the criteria
   by importance (1 = most important).
2. **Judgments.** Enter the performance values (rank positions for qualitative criteria) and the gap between
   each pair of adjacent criteria on the verbal scale 0–5.
3. **Results.** Read the weights, scores and ranking. The reference baselines a = 1 and b = 1 apply by default.
4. **Sensitivity.** Check whether the preferred alternative survives changes in the baselines, in single gap
   judgments and in the set of alternatives.
5. **Export.** Download the results workbook, the problem definition or a LaTeX table.

The tables can be edited directly, and values can be pasted from a spreadsheet. Load a manuscript example
from the sidebar to see a complete problem, or choose **Start a new problem** to enter your own data.
"""
    )
status = st.container()
tabs = st.tabs(["1 · Problem", "2 · Judgments", "3 · Results", "4 · Sensitivity", "5 · Export", "About & validation"])
ver = st.session_state["ver"]


# -----------------------------------------------------------------------------
# Tab 1: problem definition
# -----------------------------------------------------------------------------
with tabs[0]:
    st.caption("**Step 1 of 5.** Name the alternatives and criteria, choose each criterion's type and give every "
               "criterion a unique importance rank (1 = most important). Add rows at the bottom of a table.")
    left, right = st.columns([1, 2.4])
    with left:
        st.markdown("##### Alternatives")
        st.session_state["alts"] = st.data_editor(
            st.session_state["alts"], num_rows="dynamic", hide_index=True, key=f"alts_{ver}", width="stretch"
        )
    with right:
        st.markdown("##### Criteria")
        st.session_state["crit"] = st.data_editor(
            st.session_state["crit"], num_rows="dynamic", hide_index=True, key=f"crit_{ver}", width="stretch",
            column_config={
                "Criterion": st.column_config.TextColumn(required=True),
                "Type": st.column_config.SelectboxColumn(options=list(TYPES), required=True, default=list(TYPES)[0]),
                "Importance rank": st.column_config.NumberColumn(
                    min_value=1, step=1, required=True, help="1 = most important; ranks must be unique."),
            },
        )
    st.caption(
        "Qualitative criteria are assessed by ranking the alternatives and judging the gaps between adjacent "
        "positions (Step 6). Numeric criteria use min–max normalization by direction (Step 5)."
    )

P, errors = assemble()


# -----------------------------------------------------------------------------
# Tab 2: judgments
# -----------------------------------------------------------------------------
with tabs[1]:
    if P is None:
        for message in errors:
            st.error(message)
    else:
        st.caption("**Step 2 of 5.** Enter the performance of each alternative, then judge how much more important "
                   "each criterion is than the next one in your ranking.")
        col_x, col_gaps = st.columns([1.5, 1])
        with col_x:
            st.markdown("##### Performance matrix")
            st.caption("Benefit and cost columns: observed values. Qualitative columns: the rank position of each "
                       "alternative on that criterion (1 = best, each position used once).")
            frame = pd.DataFrame(P.X, index=P.alternatives, columns=P.criteria)
            edited = st.data_editor(frame, key=f"X_{ver}_{P.m}_{P.n}_{'|'.join(P.criteria)}", width="stretch")
            st.session_state["X"] = edited.to_numpy(dtype=float)
            P.X = st.session_state["X"]
        with col_gaps:
            st.markdown("##### Importance gaps (Step 2)")
            st.caption("How much more important is each criterion than the next less important one? "
                       "Choose a verbal category from 0 (equal) to 5 (very large difference).")
            ordered = [P.criteria[j] for j in P.importance_order]
            gap_config, gap_shown, gap_categorical = gap_column(P.importance_gaps, GAP_MAX, "Gap d_r")
            gap_frame = pd.DataFrame({
                "Adjacent pair (position r → r+1)": [f"{r + 1}. {ordered[r]} → {ordered[r + 1]}" for r in range(P.n - 1)],
                "Gap d_r": gap_shown,
            })
            gap_edit = st.data_editor(
                gap_frame, hide_index=True, key=f"gaps_{ver}_{gap_categorical}_{'|'.join(ordered)}", width="stretch",
                disabled=["Adjacent pair (position r → r+1)"], column_config={"Gap d_r": gap_config},
            )
            st.session_state["imp_gaps"] = read_gaps(gap_edit["Gap d_r"], gap_categorical)
            P.importance_gaps = st.session_state["imp_gaps"]

        qualitative = [j for j, k in enumerate(P.kinds) if k == "qualitative"]
        if qualitative:
            st.markdown("##### Qualitative preference gaps (Step 6)")
            columns = st.columns(min(3, len(qualitative)))
            for slot, j in enumerate(qualitative):
                with columns[slot % len(columns)]:
                    order = np.argsort(P.X[:, j], kind="stable")
                    names = [P.alternatives[i] for i in order]
                    q_config, q_shown, q_categorical = gap_column(P.qual_gaps[j], GAP_MAX, "Gap g")
                    q_frame = pd.DataFrame({
                        "Adjacent pair": [f"{r + 1}. {names[r]} → {names[r + 1]}" for r in range(P.m - 1)],
                        "Gap g": q_shown,
                    })
                    q_edit = st.data_editor(
                        q_frame, hide_index=True, key=f"q{j}_{ver}_{q_categorical}_{'|'.join(names)}", width="stretch",
                        disabled=["Adjacent pair"], column_config={"Gap g": q_config},
                    )
                    st.markdown(f"<span class='small'>{P.criteria[j]}</span>", unsafe_allow_html=True)
                    st.session_state["qgaps"][j] = read_gaps(q_edit["Gap g"], q_categorical)
                    P.qual_gaps[j] = st.session_state["qgaps"][j]

        with st.expander("Convert importance scores to gaps (optional recoding, Section 3.6)"):
            st.caption("Ranks the criteria by score and sets each adjacent gap to (upper − lower) / δ. "
                       "This declares an interval-score recoding; it does not reinterpret ratio judgments.")
            score_frame = st.data_editor(
                pd.DataFrame({"Criterion": P.criteria, "Importance score": [1.0] * P.n}),
                hide_index=True, key=f"sc_{ver}_{P.n}", disabled=["Criterion"], width="stretch",
            )
            c1, c2, c3 = st.columns(3)
            delta = c1.number_input("δ (score units per gap unit)", min_value=0.001, value=0.05, format="%.3f")
            cap_on = c2.checkbox("Cap gaps at 5", value=True)
            if c3.button("Apply to importance order and gaps"):
                order_new, gaps_new = ex.scores_to_gaps(score_frame["Importance score"].tolist(), delta,
                                                        MAX_GAP_CODE if cap_on else None)
                ranks_new = np.empty(P.n, dtype=int)
                for position, j in enumerate(order_new):
                    ranks_new[j] = position + 1
                updated = st.session_state["crit"].copy()
                updated["Importance rank"] = ranks_new
                st.session_state["crit"], st.session_state["imp_gaps"] = updated, gaps_new
                st.session_state["ver"] += 1
                st.rerun()

if P is not None:
    errors = P.validate()
    if errors:
        P = None

with status:
    origin = st.session_state.get("origin")
    if origin:
        st.info(f"**Loaded: {origin}.** Edit the tables to change it, or choose **Start a new problem** "
                "in the sidebar to enter your own data.")
    if P is None:
        for message in errors:
            st.warning(message)
    else:
        st.caption(f"{P.m} alternatives × {P.n} criteria · a = {a:.4g}, b = {b:.4g}")


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------
def style(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply the common figure style."""
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      font=dict(color="#191919", size=13), legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(showgrid=False, linecolor=GREY)
    fig.update_yaxes(gridcolor="#e8e8e8", zeroline=False)
    return fig


def table(df: pd.DataFrame, fmt: str = "{:.4f}"):
    """Return a formatted Styler for display."""
    return df.style.format(fmt, na_rep="")


def stability_statement(problem: Problem) -> str:
    """Describe the first-ranked alternative across the 16 tested baseline settings."""
    grid = baseline_grid(problem, SENSITIVITY_GRID, SENSITIVITY_GRID)
    counts = grid["First"].value_counts()
    values = ", ".join(f"{x:g}" for x in SENSITIVITY_GRID)
    if len(counts) == 1:
        return f"{counts.index[0]} ranks first in all {len(grid)} tested combinations of a and b in {{{values}}}."
    detail = "; ".join(f"{name} in {count}" for name, count in counts.items())
    return (f"First place changes across the {len(grid)} tested combinations of a and b in {{{values}}}: "
            f"{detail}. See the Sensitivity tab.")


# -----------------------------------------------------------------------------
# Tab 3: results
# -----------------------------------------------------------------------------
with tabs[2]:
    if P is None:
        st.info("Complete the problem definition and judgments to see results.")
    else:
        st.caption("**Step 3 of 5.** The highest score V is the preferred alternative. V sums to 1 across the "
                   "alternatives and compares them within this problem; it is not an absolute quality measure.")
        R = evaluate(P, a, b)
        W = R["W"].copy()
        W.insert(0, "Criterion", [P.criteria[j] for j in P.importance_order])
        top = R["V"].sort_values(ascending=False)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Preferred alternative", R["best"])
        k2.metric("Criterion baseline a", f"{a:.4g}")
        k3.metric("Local baseline b", f"{b:.4g}")
        k4.metric("Lead over second", f"{top.iloc[0] - top.iloc[1]:.6f}")
        st.info(f"{R['best']} has the highest score, ahead of {top.index[1]} by {top.iloc[0] - top.iloc[1]:.6f}. "
                + stability_statement(P))

        col_w, col_chart = st.columns(2)
        with col_w:
            st.markdown("##### Criterion weights (Eq. 3–9)")
            shown = W.rename(columns={"d": "d_r", "D": "D_r", "S": "S_r = a + D_r"})
            shown["d_r"] = shown["d_r"].map(lambda x: "—" if pd.isna(x) else f"{x:g}")
            st.dataframe(shown.style.format({"D_r": "{:g}", "S_r = a + D_r": "{:.4f}", "w": "{:.4f}"}), width="stretch")
            st.caption(f"T = {W.attrs['T']:g}, U = n·a + T = {W.attrs['U']:.4f}, E = {W.attrs['E']:g}. "
                       f"Endpoint ratio w_best / w_worst = {W['w'].iloc[0] / W['w'].iloc[-1]:.3f}.")
        with col_chart:
            fig = go.Figure(go.Bar(x=W["w"], y=W["Criterion"], orientation="h", marker_color=BLUE,
                                   text=[f"{x:.3f}" for x in W["w"]], textposition="outside",
                                   hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(range=[0, W["w"].max() * 1.2])
            st.plotly_chart(style(fig.update_layout(title="Weights by importance position")), width="stretch")

        st.markdown("##### Alternative scores (Eq. 10–22)")
        scores = pd.DataFrame({"V": R["V"], "Rank": R["rank"]}).sort_values("Rank")
        col_t, col_s = st.columns([1, 1.2])
        with col_t:
            st.dataframe(scores.style.format({"V": "{:.6f}"}), width="stretch")
        with col_s:
            fig = go.Figure(go.Bar(x=scores.index, y=scores["V"], marker_color=BLUE,
                                   text=[f"{x:.4f}" for x in scores["V"]], textposition="outside",
                                   hovertemplate="%{x}: %{y:.6f}<extra></extra>"))
            fig.update_yaxes(range=[0, scores["V"].max() * 1.15], title="V")
            st.plotly_chart(style(fig.update_layout(title="Aggregate score V (sums to 1)"), 320), width="stretch")

        with st.expander("Local values y (Steps 5–6) and local allocations p (Step 8)"):
            c1, c2 = st.columns(2)
            c1.markdown("**Local values y_ij**")
            c1.dataframe(table(R["Y"]), width="stretch")
            c2.markdown("**Allocations p_ij** (columns sum to 1)")
            c2.dataframe(table(R["P"]), width="stretch")
            heat = go.Figure(go.Heatmap(
                z=R["Y"].to_numpy(), x=R["Y"].columns, y=R["Y"].index,
                colorscale=[[0, "#eaf2fc"], [1, "#0b3d78"]], zmin=0, zmax=1,
                text=np.round(R["Y"].to_numpy(), 2), texttemplate="%{text}",
                hovertemplate="%{y} · %{x}: %{z:.3f}<extra></extra>"))
            heat.update_yaxes(autorange="reversed")
            st.plotly_chart(style(heat.update_layout(title="Local values y"), 300), width="stretch")


# -----------------------------------------------------------------------------
# Tab 4: sensitivity
# -----------------------------------------------------------------------------
with tabs[3]:
    if P is None:
        st.info("Complete the problem definition and judgments first.")
    else:
        st.caption("**Step 4 of 5.** Check whether the recommendation depends on the baselines, on a single gap "
                   "judgment or on which alternatives are included.")
        st.markdown("##### Joint sensitivity to the two baselines (Step 9)")
        c1, c2 = st.columns(2)
        a_values = parse_values(c1.text_input("Values of a", "0.5, 1, 2, 5"))
        b_values = parse_values(c2.text_input("Values of b", "0.5, 1, 2, 5"))
        if a_values is None or b_values is None:
            st.warning("Enter distinct positive numbers separated by commas.")
        else:
            grid = baseline_grid(P, a_values, b_values)
            counts = grid["First"].value_counts()
            st.caption("First-ranked alternative in each of the %d tested (a, b) combinations: %s. "
                       "Counts describe the tested grid only and carry no probability interpretation."
                       % (len(grid), "; ".join(f"{k} in {v}" for k, v in counts.items())))
            first = grid.pivot(index="a", columns="b", values="First").loc[a_values, b_values]
            position = {name: i for i, name in enumerate(P.alternatives)}
            z_codes = first.map(lambda name: position[name])
            colorscale = ([[i / max(P.m - 1, 1), CATEGORICAL[i % 8]] for i in range(P.m)]
                          if P.m > 1 else [[0, CATEGORICAL[0]], [1, CATEGORICAL[0]]])
            heat = go.Figure(go.Heatmap(
                z=z_codes.to_numpy(), x=[f"{x:g}" for x in b_values], y=[f"{x:g}" for x in a_values],
                colorscale=colorscale, zmin=0, zmax=max(P.m - 1, 1), showscale=False,
                text=first.to_numpy(), texttemplate="%{text}", xgap=2, ygap=2,
                hovertemplate="a=%{y}, b=%{x}: %{text}<extra></extra>"))
            heat.update_xaxes(title="local baseline b", type="category")
            heat.update_yaxes(title="criterion baseline a", type="category", autorange="reversed")
            col_heat, col_table = st.columns([1.1, 1])
            with col_heat:
                st.plotly_chart(style(heat.update_layout(title="First-ranked alternative"), 340), width="stretch")
            with col_table:
                formats = {**{c: "{:.6f}" for c in grid.columns if c.startswith("V[")}, "a": "{:g}", "b": "{:g}"}
                st.dataframe(grid.style.format(formats), height=340, width="stretch", hide_index=True)

        st.markdown("##### Weights as a function of the criterion baseline a")
        if P.n <= 8:
            a_axis = np.linspace(0.25, 10, 80)
            fig = go.Figure()
            for position_index, j in enumerate(P.importance_order):
                series = [criterion_weights(P.importance_gaps, x)["w"].iloc[position_index] for x in a_axis]
                fig.add_trace(go.Scatter(x=a_axis, y=series, mode="lines", name=P.criteria[j],
                                         line=dict(color=CATEGORICAL[position_index], width=2)))
            fig.add_vline(x=a, line_dash="dot", line_color=GREY)
            fig.update_xaxes(title="a")
            fig.update_yaxes(title="weight")
            st.plotly_chart(style(fig, 340), width="stretch")
        else:
            st.caption("The line chart is shown for up to eight criteria; use the tables for larger problems.")

        st.markdown("##### One-category changes in the importance gaps")
        perturbations = gap_perturbations(P, a, b, hi=GAP_MAX)
        st.dataframe(perturbations.style.format({"Lead of first over second": "{:.6f}"}), hide_index=True, width="stretch")
        if len(perturbations):
            st.caption(f"{int(perturbations['Switches first place'].sum())} of {len(perturbations)} "
                       "single-gap changes switch the preferred alternative.")

        st.markdown("##### Crossover of the two leading alternatives")
        ranked = list(evaluate(P, a, b)["V"].sort_values(ascending=False).index)
        crossover = crossover_baseline(P, b, P.alternatives.index(ranked[0]), P.alternatives.index(ranked[1]))
        if crossover and crossover["a_star"]:
            st.write(f"{ranked[0]} and {ranked[1]} tie at **a\\* = {crossover['a_star']:.4f}** (b = {b:g}); the implied "
                     f"best-to-worst weight ratio is **{crossover['ratio']:.2f}**. "
                     f"Coefficients: H = {crossover['H']:.6f}, J = {crossover['J']:.6f}.")
        else:
            st.write("No positive crossover baseline exists for the two leading alternatives at this b.")

        st.markdown("##### Sensitivity to the alternative set")
        removed = st.multiselect("Remove alternatives (criterion weights stay fixed; local values are recomputed)", P.alternatives)
        if removed:
            if len(removed) >= P.m - 1:
                st.warning("Keep at least two alternatives.")
            else:
                reduced = remove_alternative(P, a, b, [P.alternatives.index(x) for x in removed])
                full = evaluate(P, a, b)["V"]
                comparison = pd.DataFrame({"Full set": full, "Reduced set": reduced["V"]})
                st.dataframe(comparison.style.format("{:.6f}", na_rep="—"), width="stretch")
                before, after = full.drop(removed).idxmax(), reduced["best"]
                st.caption(f"Among the retained alternatives, first place: {before} (full set) → {after} (reduced set). "
                           + ("The leader changes." if before != after else "The leader is unchanged."))


# -----------------------------------------------------------------------------
# Tab 5: export
# -----------------------------------------------------------------------------
with tabs[4]:
    if P is None:
        st.info("Complete the problem definition and judgments first.")
    else:
        st.caption("**Step 5 of 5.** Download the results for reporting, or the problem definition to reopen it later.")
        R = evaluate(P, a, b)
        grid = baseline_grid(P, SENSITIVITY_GRID, SENSITIVITY_GRID)
        W = R["W"].copy()
        W.insert(0, "Criterion", [P.criteria[j] for j in P.importance_order])
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            pd.DataFrame(P.X, index=P.alternatives, columns=P.criteria).to_excel(writer, sheet_name="Inputs")
            W.to_excel(writer, sheet_name="Weights")
            R["Y"].to_excel(writer, sheet_name="Local values")
            R["P"].to_excel(writer, sheet_name="Allocations")
            pd.DataFrame({"V": R["V"], "Rank": R["rank"]}).to_excel(writer, sheet_name="Scores")
            grid.to_excel(writer, sheet_name="Baseline grid", index=False)
            pd.DataFrame({"Setting": ["a", "b", "version"], "Value": [a, b, __version__]}).to_excel(
                writer, sheet_name="Settings", index=False)
        d1, d2, d3 = st.columns(3)
        d1.download_button("Results workbook (.xlsx)", buffer.getvalue(), "radim_results.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        d2.download_button("Problem definition (.json)", problem_to_json(P), "radim_problem.json", "application/json")
        score_table = pd.DataFrame({"V": R["V"], "Rank": R["rank"]}).sort_values("Rank")
        d3.download_button("Scores as LaTeX table",
                           score_table.to_latex(float_format="%.6f", caption="RADIM scores.", label="tab:radim"),
                           "radim_scores.tex", "text/plain")
        st.markdown("##### Reproducibility record")
        record = (f"RADIM Explorer v{__version__}; a = {a:g}; b = {b:g}; m = {P.m}; n = {P.n}; "
                  f"importance order = {[P.criteria[j] for j in P.importance_order]}; "
                  f"importance gaps = {P.importance_gaps}; preferred alternative = {R['best']}.")
        st.code(record, language="text")


# -----------------------------------------------------------------------------
# Tab 6: method and validation
# -----------------------------------------------------------------------------
with tabs[5]:
    st.markdown("##### Procedure")
    st.markdown(
        """
1. Define alternatives and criteria and their preference direction.
2. Rank the criteria and assess the adjacent gaps with the verbal scale (0–5).
3. Accumulate gaps from the bottom, **D_r = Σ_{k≥r} d_k**, and add the baseline: **S_r = a + D_r**.
4. Weights: **w_σ(r) = (a + D_r) / (n·a + T)** with **T = Σ D_r**. Optional calibration: **a = E / (z − 1)**.
5. Numeric criteria: min–max normalization by direction. Qualitative criteria: ranks, adjacent gaps and **y = G_r / R**.
6. Local allocations **p_ij = (b + y_ij) / (m·b + s_j)** and scores **V_i = Σ_j w_j p_ij**.
7. Vary a and b, perturb gaps, locate crossovers and remove alternatives (Step 9).
"""
    )
    st.markdown("**Verbal scale (Table 2):** " + "; ".join(f"{k} = {label}" for k, label in GAP_LABELS.items()))
    st.markdown("##### Validation against the manuscript")
    st.caption("Recomputes every table of numerical results in Section 3 and Appendices A–B, including the "
               "SWARA–WASPAS comparator.")
    if st.button("Run validation"):
        outcome = subprocess.run([sys.executable, str(ROOT / "validate.py")], capture_output=True, text=True,
                                 cwd=ROOT, timeout=300)
        lines = outcome.stdout.strip().splitlines()
        (st.success if outcome.returncode == 0 else st.error)(lines[-1] if lines else outcome.stderr)
        with st.expander("Details"):
            st.code(outcome.stdout or outcome.stderr)
