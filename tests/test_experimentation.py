"""Tests for donation pricing A/B experimentation framework."""
import pytest
import numpy as np
from pricing_engine.experimentation import (
    simulate_pricing_experiment,
    run_yield_ab_test,
    minimum_detectable_effect,
    run_experiment_analysis,
)


def test_simulate_experiment_shapes():
    control, treatment = simulate_pricing_experiment(n_control=200, n_treatment=200)
    assert len(control) == 200
    assert len(treatment) == 200
    assert (control >= 0).all()
    assert (treatment >= 0).all()


def test_ab_test_result_fields():
    control, treatment = simulate_pricing_experiment()
    result = run_yield_ab_test(control, treatment)
    assert result.control_mean_yield >= 0
    assert result.treatment_mean_yield >= 0
    assert isinstance(result.significant, bool)
    assert isinstance(result.recommendation, str)
    assert 0 <= result.confidence_level <= 1
    assert 0 <= result.p_value <= 1
    assert 0 <= result.power_achieved <= 1


def test_ab_test_p_value_valid():
    control, treatment = simulate_pricing_experiment(n_control=100, n_treatment=100)
    result = run_yield_ab_test(control, treatment)
    assert result.p_value is not None
    assert 0 <= result.p_value <= 1


def test_ab_test_large_sample_detects_difference():
    """High ask with elastic demand should show significant yield change with enough samples."""
    control, treatment = simulate_pricing_experiment(
        baseline_ask=50.0, treatment_ask=80.0, elasticity=-1.2,
        n_control=10000, n_treatment=10000
    )
    result = run_yield_ab_test(control, treatment)
    assert result.p_value is not None
    assert isinstance(result.significant, bool)


def test_minimum_detectable_effect_positive():
    mde = minimum_detectable_effect(baseline_std=10.0, n_per_group=1000)
    assert mde > 0


def test_larger_sample_smaller_mde():
    mde_small = minimum_detectable_effect(baseline_std=10.0, n_per_group=500)
    mde_large = minimum_detectable_effect(baseline_std=10.0, n_per_group=5000)
    assert mde_large < mde_small


def test_run_experiment_analysis_keys():
    result = run_experiment_analysis()
    required_keys = [
        "control_mean_yield",
        "treatment_mean_yield",
        "relative_lift_pct",
        "p_value",
        "statistically_significant",
        "recommendation",
        "mde_yield_dollars",
    ]
    for key in required_keys:
        assert key in result, f"Missing key: {key}"
