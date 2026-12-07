"""Smoke tests of the Streamlit interface."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def test_default_view_uses_reference_baselines():
    at = run_app()
    assert not at.exception
    assert at.session_state["a_mode"].startswith("Reference value")
    assert at.session_state["b_value"] == 1.0
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Preferred alternative"] == "A1"
    assert metrics["Criterion baseline a"] == "1"
    assert metrics["Local baseline b"] == "1"


def test_changing_b_and_resetting():
    at = run_app()
    at.number_input(key="b_value").set_value(2.0).run()
    assert {m.label: m.value for m in at.metric}["Local baseline b"] == "2"
    next(b for b in at.button if b.label == "Reset to reference values").click().run()
    assert at.session_state["b_value"] == 1.0
    assert not at.exception


def test_new_problem_template_loads():
    at = run_app()
    next(b for b in at.button if b.label == "Start a new problem").click().run()
    assert not at.exception
    assert at.session_state["alts"]["Alternative"].tolist() == ["A1", "A2", "A3"]


def test_fare_example_sensitivity_and_removal():
    at = run_app()
    at.selectbox[0].select("Fare systems, DM1 (Section 3.6)").run()
    next(b for b in at.button if b.label == "Load example").click().run()
    assert not at.exception
    assert {m.label: m.value for m in at.metric}["Preferred alternative"] == "A4 Smart card 3"
    at.multiselect[0].select("A1 Traditional").run()
    assert not at.exception
    assert any("The leader changes." in c.value for c in at.caption)


def test_invalid_sensitivity_grid_is_reported_not_raised():
    at = run_app()
    next(t for t in at.text_input if t.label == "Values of a").set_value("0.5, abc").run()
    assert not at.exception
    assert any("distinct positive numbers" in w.value for w in at.warning)


def test_calibration_mode():
    at = run_app()
    at.radio(key="a_mode").set_value("Calibrate from endpoint ratio z (Eq. 6)").run()
    at.number_input(key="z_ratio").set_value(7.0).run()
    assert not at.exception
    assert {m.label: m.value for m in at.metric}["Criterion baseline a"] == "1"  # E/(z-1) = 6/6


def test_verbal_gap_labels_round_trip():
    at = run_app()
    assert not at.exception
    assert at.session_state["imp_gaps"] == [3.0, 2.0, 1.0]
    assert at.session_state["qgaps"][3] == [2.0, 1.0, 2.0]


def test_loaded_example_banner_and_blank_problem_clears_it():
    at = run_app()
    assert any("Loaded: Supplier selection" in i.value for i in at.info)
    next(b for b in at.button if b.label == "Start a new problem").click().run()
    assert not any("Loaded:" in i.value for i in at.info)


def test_gap_above_scale_falls_back_to_numeric_entry():
    at = run_app()
    at.toggle(key="allow_ext").set_value(True).run()
    at.selectbox[0].select("Fare systems, DM4 (Section 3.6)").run()
    next(b for b in at.button if b.label == "Load example").click().run()
    assert not at.exception
    assert 5.0 in at.session_state["imp_gaps"]
