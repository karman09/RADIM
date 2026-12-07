# RADIM Explorer

[![Open the app in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://radim-app.streamlit.app/)

## [Open RADIM Explorer: https://radim-app.streamlit.app/](https://radim-app.streamlit.app/)

Reference implementation and web interface for the **Ranked Additive Difference Importance Method
(RADIM)**, a procedure for criterion weighting and evaluation of alternatives with mixed numerical and
qualitative data.

The package reproduces every table of numerical results in the associated manuscript
(Section 3 and Appendices A–B). The calculation code has no user-interface dependencies.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10 or later is required.

## Web interface

The application is available online at <https://radim-app.streamlit.app/>. To run it locally:

```bash
streamlit run app.py
```

The interface guides a user through five steps: define the problem, enter the judgments, read the results,
examine sensitivity and export. The reference baselines **a = 1** and **b = 1** are the defaults; they can be
changed or restored from the sidebar. The sidebar also loads the manuscript examples, opens or saves a problem
as JSON and starts a blank problem.

## Using the package

```python
from radim import Problem, evaluate
from radim import examples as ex

problem = ex.supplier()                 # Section 3.1
result = evaluate(problem)              # a = b = 1 (reference values)
print(result["w"])                      # criterion weights
print(result["V"], result["best"])      # aggregate scores and preferred alternative
```

A problem is defined by the alternatives, the criteria and their types (`benefit`, `cost` or
`qualitative`), the performance matrix (rank positions for qualitative criteria), the criterion importance
order and the adjacent importance gaps; qualitative criteria additionally take adjacent preference gaps.

| Function | Purpose |
| --- | --- |
| `criterion_weights(gaps, a)` | Weights from adjacent gaps (Eq. 3–9) |
| `calibrate_baseline(gaps, z)` | Baseline from an endpoint ratio (Eq. 6) |
| `evaluate(problem, a, b)` | Complete evaluation (Steps 3–8) |
| `baseline_grid(problem, a_values, b_values)` | Joint baseline sensitivity |
| `gap_perturbations(problem, a, b)` | One-category changes in importance gaps |
| `crossover_baseline(problem, b, i, k)` | Baseline at which two alternatives tie |
| `remove_alternative(problem, a, b, remove)` | Sensitivity to the alternative set |

## Reproducing the manuscript

```bash
python validate.py          # 124 checks against the published tables
pip install -r requirements-dev.txt
python -m pytest            # property tests and interface smoke tests
```

## Repository layout

```
app.py                  Streamlit interface
radim/core.py           Method (weights, local values, aggregation, sensitivity)
radim/examples.py       Manuscript examples and input data
radim/comparators.py    SWARA and WASPAS used in the fare-system comparison
validate.py             Reproduction of the manuscript tables
LICENSE                 MIT License
tests/                  Property tests and interface tests
```

## License

Released under the MIT License (see `LICENSE`).

## Citation

Please cite the associated manuscript. The full reference will be added here after publication.
