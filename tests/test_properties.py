"""Property tests for the mathematical statements of the manuscript (Propositions 1-6)."""
import numpy as np
import pytest

from radim import (
    DEFAULT_A, DEFAULT_B, Problem, calibrate_baseline, criterion_weights, evaluate,
    remove_alternative, sensitivity_baseline,
)
from radim import examples as ex


@pytest.fixture(params=["supplier", "DM1", "DM3", "DM4"])
def problem(request):
    return ex.supplier() if request.param == "supplier" else ex.fare(request.param)


def test_reference_baselines():
    assert (DEFAULT_A, DEFAULT_B) == (1.0, 1.0)


@pytest.mark.parametrize("a", [0.25, 1.0, 7.5])
def test_weights_are_positive_ordered_and_sum_to_one(problem, a):
    w = criterion_weights(problem.importance_gaps, a)["w"].to_numpy()
    assert np.all(w > 0)
    assert np.isclose(w.sum(), 1.0)
    assert np.all(np.diff(w) <= 1e-15)


def test_weights_are_convex_combination_of_equal_and_cumulative_weights():
    gaps, a = [3, 2, 1], 0.8
    W = criterion_weights(gaps, a)
    n, T = len(gaps) + 1, W.attrs["T"]
    alpha = n * a / (n * a + T)
    assert np.allclose(W["w"], alpha / n + (1 - alpha) * W["D"] / T)


def test_zero_gaps_give_equal_weights():
    assert np.allclose(criterion_weights([0, 0, 0], 1.0)["w"], 0.25)


def test_rank_sum_special_case():
    n = 5
    w = criterion_weights([1] * (n - 1), 1.0)["w"].to_numpy()
    assert np.allclose(w, (n + 1 - np.arange(1, n + 1)) / (n * (n + 1) / 2))


def test_calibration_reproduces_endpoint_ratio():
    gaps, z = [3, 2, 1, 2], 6.5
    w = criterion_weights(gaps, calibrate_baseline(gaps, z))["w"].to_numpy()
    assert np.isclose(w[0] / w[-1], z)


def test_sensitivity_baseline_gives_fixed_lowest_weight():
    gaps = [3, 2, 1]
    n = len(gaps) + 1
    a = sensitivity_baseline(gaps)
    assert np.isclose(criterion_weights(gaps, a)["w"].iloc[-1], 1 / n**2)


@pytest.mark.parametrize("a,b", [(0.5, 0.5), (1, 1), (5, 2)])
def test_allocations_and_scores_are_normalized(problem, a, b):
    r = evaluate(problem, a, b)
    assert np.allclose(r["P"].sum(axis=0), 1.0)
    assert np.isclose(r["V"].sum(), 1.0)
    assert np.all(r["V"] > 0)


def test_additive_representation(problem):
    b = 1.0
    r = evaluate(problem, 1, b)
    Y, w = r["Y"].to_numpy(), r["w"].to_numpy()
    c = w / (problem.m * b + Y.sum(axis=0))
    assert np.allclose(r["V"], b * c.sum() + Y @ c)


def test_large_local_baseline_approaches_uniform_scores(problem):
    assert np.allclose(evaluate(problem, 1, 1e8)["V"], 1 / problem.m, atol=1e-7)


def test_constant_numeric_criterion_is_well_defined():
    p = Problem(["A", "B"], ["C1", "C2"], ["benefit", "benefit"],
                np.array([[1.0, 5.0], [2.0, 5.0]]), [0, 1], [1.0])
    r = evaluate(p, 1, 1)
    assert np.allclose(r["P"]["C2"], 0.5)
    assert r["best"] == "B"


def test_removal_keeps_criterion_weights_fixed():
    p = ex.fare("DM1")
    full = evaluate(p, 1, 1)
    reduced = remove_alternative(p, 1, 1, [0])
    assert np.allclose(reduced["w"], full["w"])
    assert list(reduced["V"].index) == p.alternatives[1:]


def test_validation_reports_errors():
    p = ex.supplier()
    p.importance_gaps = [1.0]
    assert any("importance gaps" in e for e in p.validate())
    p = ex.supplier()
    p.X[:, 3] = [1, 1, 2, 3]
    assert any("permutation" in e for e in p.validate())


def test_invalid_baselines_raise():
    with pytest.raises(ValueError):
        criterion_weights([1, 1], 0)
    with pytest.raises(ValueError):
        calibrate_baseline([1, 1], 1.0)
