"""
Donation Price Elasticity Modeling
Demonstrates: Bayesian demand estimation, optimal ask-amount selection, donor segmentation
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from scipy.optimize import minimize_scalar
from scipy import stats


@dataclass
class ElasticityResult:
    segment: str
    n_observations: int
    elasticity: float
    optimal_ask: float
    baseline_ask: float
    baseline_conversion: float
    optimal_conversion: float
    estimated_yield_lift_pct: float
    confidence_interval: tuple


def generate_donor_dataset(
    n_donors: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate donor dataset with behavioral signals and ask-amount conversion outcomes.
    Includes sparse behavioral features mimicking GoFundMe donor intent signals.
    """
    rng = np.random.default_rng(seed)
    segments = rng.choice(["casual", "regular", "recurring"], size=n_donors, p=[0.6, 0.3, 0.1])

    # Ask amounts shown to donors (treatment variable)
    baseline_ask = {"casual": 25.0, "regular": 50.0, "recurring": 100.0}
    ask_amounts = np.array([baseline_ask[s] * rng.uniform(0.5, 2.0) for s in segments])

    # Behavioral intent signals (sparse proxies for willingness to pay)
    pages_viewed = rng.negative_binomial(2, 0.4, size=n_donors).clip(0, 20)
    return_visitor = rng.binomial(1, 0.35, size=n_donors)
    social_referral = rng.binomial(1, 0.45, size=n_donors)
    time_on_page_sec = rng.exponential(90, size=n_donors).clip(5, 600)

    # True elasticity by segment (casual more elastic, recurring less)
    elasticity_map = {"casual": -1.4, "regular": -0.9, "recurring": -0.5}
    true_elasticity = np.array([elasticity_map[s] for s in segments])

    # Conversion probability: logistic model with elasticity + behavioral signals
    log_ask = np.log(ask_amounts)
    log_mean_ask = np.array([np.log(baseline_ask[s]) for s in segments])
    intent_score = (0.05 * pages_viewed + 0.2 * return_visitor + 0.15 * social_referral
                    + 0.002 * time_on_page_sec)
    latent = (1.5 + true_elasticity * (log_ask - log_mean_ask) + 0.3 * intent_score
              + rng.normal(0, 0.2, n_donors))
    conv_prob = 1 / (1 + np.exp(-latent))
    converted = rng.binomial(1, conv_prob.clip(0.02, 0.98))
    donation_amount = np.where(converted, ask_amounts, 0.0)

    return pd.DataFrame({
        "segment": segments,
        "ask_amount": ask_amounts,
        "pages_viewed": pages_viewed,
        "return_visitor": return_visitor,
        "social_referral": social_referral,
        "time_on_page_sec": time_on_page_sec,
        "converted": converted,
        "donation_amount": donation_amount,
    })


def estimate_log_log_elasticity(df: pd.DataFrame, segment: str) -> ElasticityResult:
    """
    Log-log OLS regression to estimate price elasticity of conversion for a donor segment.
    Yield = E[ask * P(convert | ask)] — optimized over ask amount.
    """
    seg_df = df[df["segment"] == segment].copy()
    seg_df = seg_df[seg_df["ask_amount"] > 0].copy()

    log_ask = np.log(seg_df["ask_amount"].values)
    log_conv = np.log(seg_df["converted"].clip(1e-6).values)

    slope, intercept, r_value, p_value, se = stats.linregress(log_ask, log_conv)
    elasticity = slope
    ci = (elasticity - 1.96 * se, elasticity + 1.96 * se)
    n = len(seg_df)

    # Estimate optimal ask via yield maximization
    baseline_ask = seg_df["ask_amount"].median()
    baseline_conv = seg_df["converted"].mean()

    def neg_yield(ask):
        # P(convert) ≈ baseline_conv * (ask / baseline_ask) ** elasticity
        p_conv = baseline_conv * (ask / baseline_ask) ** elasticity
        p_conv = np.clip(p_conv, 0.01, 0.99)
        return -(ask * p_conv)

    result = minimize_scalar(neg_yield, bounds=(5.0, 500.0), method="bounded")
    optimal_ask = float(result.x)
    optimal_conv = float(baseline_conv * (optimal_ask / baseline_ask) ** elasticity)
    optimal_conv = np.clip(optimal_conv, 0.01, 0.99)

    baseline_yield = baseline_ask * baseline_conv
    optimal_yield = optimal_ask * optimal_conv
    yield_lift_pct = (optimal_yield - baseline_yield) / baseline_yield * 100

    return ElasticityResult(
        segment=segment,
        n_observations=n,
        elasticity=round(elasticity, 3),
        optimal_ask=round(optimal_ask, 2),
        baseline_ask=round(baseline_ask, 2),
        baseline_conversion=round(baseline_conv, 4),
        optimal_conversion=round(optimal_conv, 4),
        estimated_yield_lift_pct=round(yield_lift_pct, 2),
        confidence_interval=(round(ci[0], 3), round(ci[1], 3)),
    )


def run_elasticity_analysis() -> dict:
    df = generate_donor_dataset()
    results = {}
    for segment in ["casual", "regular", "recurring"]:
        r = estimate_log_log_elasticity(df, segment)
        results[segment] = {
            "n_observations": r.n_observations,
            "elasticity": r.elasticity,
            "elasticity_ci_95": r.confidence_interval,
            "baseline_ask": r.baseline_ask,
            "optimal_ask": r.optimal_ask,
            "baseline_conversion": r.baseline_conversion,
            "optimal_conversion": r.optimal_conversion,
            "estimated_yield_lift_pct": r.estimated_yield_lift_pct,
        }
    return results


if __name__ == "__main__":
    results = run_elasticity_analysis()
    print("=== Donation Price Elasticity Analysis ===")
    for seg, vals in results.items():
        print(f"\n  Segment: {seg}")
        for k, v in vals.items():
            print(f"    {k}: {v}")
