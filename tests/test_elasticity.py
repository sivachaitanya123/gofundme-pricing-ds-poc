"""Tests for donation price elasticity modeling."""
import pytest
import numpy as np
from pricing_engine.elasticity import (
    generate_donor_dataset,
    estimate_log_log_elasticity,
    run_elasticity_analysis,
)


def test_generate_donor_dataset_shape():
    df = generate_donor_dataset(n_donors=200)
    assert len(df) == 200
    assert set(["segment", "ask_amount", "converted", "donation_amount"]).issubset(df.columns)


def test_generate_donor_dataset_values():
    df = generate_donor_dataset(n_donors=500)
    assert (df["ask_amount"] > 0).all()
    assert df["converted"].isin([0, 1]).all()
    assert (df["donation_amount"] >= 0).all()
    assert set(df["segment"].unique()).issubset({"casual", "regular", "recurring"})


def test_elasticity_result_fields():
    df = generate_donor_dataset(n_donors=2000)
    result = estimate_log_log_elasticity(df, "casual")
    assert result.segment == "casual"
    assert result.n_observations > 0
    assert result.elasticity < 0  # demand law: higher ask → lower conversion
    assert result.optimal_ask > 0
    assert 0 < result.baseline_conversion < 1
    assert isinstance(result.confidence_interval, tuple)
    assert len(result.confidence_interval) == 2


def test_elasticity_negative_for_all_segments():
    df = generate_donor_dataset(n_donors=3000)
    for seg in ["casual", "regular", "recurring"]:
        result = estimate_log_log_elasticity(df, seg)
        assert result.elasticity < 0, f"Expected negative elasticity for {seg}"


def test_recurring_less_elastic_than_casual():
    df = generate_donor_dataset(n_donors=5000)
    casual = estimate_log_log_elasticity(df, "casual")
    recurring = estimate_log_log_elasticity(df, "recurring")
    # Recurring donors are less price-sensitive → elasticity closer to 0
    assert abs(recurring.elasticity) < abs(casual.elasticity)


def test_run_elasticity_analysis_structure():
    results = run_elasticity_analysis()
    assert set(results.keys()) == {"casual", "regular", "recurring"}
    for seg, vals in results.items():
        assert "elasticity" in vals
        assert "optimal_ask" in vals
        assert "estimated_yield_lift_pct" in vals
        assert vals["n_observations"] > 0
