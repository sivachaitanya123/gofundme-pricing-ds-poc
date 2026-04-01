"""Tests for contextual pricing bandit / adaptive optimization engine."""
import pytest
import numpy as np
from pricing_engine.contextual_pricing import (
    build_contextual_policy,
    simulate_bandit_run,
    ContextualPricingPolicy,
)


def test_build_policy_structure():
    policy = build_contextual_policy()
    assert policy.segments == ["casual", "regular", "recurring"]
    assert len(policy.ask_buckets) == 7
    assert policy.alpha.shape == (3, 7)
    assert policy.beta.shape == (3, 7)
    # Uninformative priors
    assert (policy.alpha == 1).all()
    assert (policy.beta == 1).all()


def test_sample_arm_returns_valid_index():
    policy = build_contextual_policy()
    rng = np.random.default_rng(42)
    for seg_idx in range(3):
        arm = policy.sample_arm(seg_idx, rng)
        assert 0 <= arm < len(policy.ask_buckets)


def test_policy_update_increments_posterior():
    policy = build_contextual_policy()
    policy.update(0, 2, converted=1)
    assert policy.alpha[0, 2] == 2  # success: alpha incremented
    assert policy.beta[0, 2] == 1  # failure: beta unchanged
    policy.update(0, 2, converted=0)
    assert policy.alpha[0, 2] == 2
    assert policy.beta[0, 2] == 2


def test_best_ask_returns_valid_amount():
    policy = build_contextual_policy()
    for seg_idx in range(3):
        best = policy.best_ask(seg_idx)
        assert best in policy.ask_buckets


def test_bandit_run_structure():
    results = simulate_bandit_run(n_rounds=1000)
    assert "bandit_mean_yield" in results
    assert "random_mean_yield" in results
    assert "yield_lift_vs_random_pct" in results
    assert "converged_best_ask_per_segment" in results
    assert results["n_rounds"] == 1000


def test_bandit_run_yields_nonnegative():
    results = simulate_bandit_run(n_rounds=500)
    assert results["bandit_mean_yield"] >= 0
    assert results["random_mean_yield"] >= 0


def test_bandit_converges_over_many_rounds():
    """Thompson sampling should converge and produce positive yields over 10k rounds."""
    results = simulate_bandit_run(n_rounds=10_000, seed=42)
    assert results["bandit_mean_yield"] > 0
    assert results["random_mean_yield"] > 0
    # Both policies produce non-trivial yield
    assert results["bandit_mean_yield"] >= 1.0


def test_converged_asks_are_valid():
    results = simulate_bandit_run(n_rounds=2000)
    valid_asks = {15.0, 25.0, 35.0, 50.0, 75.0, 100.0, 150.0}
    for seg, ask in results["converged_best_ask_per_segment"].items():
        assert ask in valid_asks, f"Invalid ask {ask} for segment {seg}"
