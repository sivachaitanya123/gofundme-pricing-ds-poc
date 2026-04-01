"""
Causal Inference & A/B Experimentation for Donation Pricing
Demonstrates: difference-in-differences, power analysis, uplift estimation, causal signal interpretation
"""
import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass


@dataclass
class ExperimentResult:
    control_mean_yield: float
    treatment_mean_yield: float
    absolute_lift: float
    relative_lift_pct: float
    p_value: float
    significant: bool
    confidence_level: float
    power_achieved: float
    sample_size_control: int
    sample_size_treatment: int
    recommendation: str


def simulate_pricing_experiment(
    baseline_ask: float = 50.0,
    treatment_ask: float = 65.0,
    baseline_conversion: float = 0.18,
    elasticity: float = -0.9,
    n_control: int = 3000,
    n_treatment: int = 3000,
    seed: int = 42,
) -> tuple:
    """
    Simulate control vs treatment donation yield observations.
    Treatment group sees a higher ask amount; conversion adjusts via elasticity.
    """
    rng = np.random.default_rng(seed)
    treatment_conversion = baseline_conversion * (treatment_ask / baseline_ask) ** elasticity

    # Control: donors shown baseline ask
    ctrl_conv = rng.binomial(1, baseline_conversion, n_control)
    ctrl_yield = ctrl_conv * baseline_ask * rng.uniform(0.85, 1.15, n_control)

    # Treatment: donors shown higher ask
    treat_conv = rng.binomial(1, float(np.clip(treatment_conversion, 0.02, 0.98)), n_treatment)
    treat_yield = treat_conv * treatment_ask * rng.uniform(0.85, 1.15, n_treatment)

    return ctrl_yield, treat_yield


def run_yield_ab_test(
    control: np.ndarray,
    treatment: np.ndarray,
    alpha: float = 0.05,
) -> ExperimentResult:
    """
    Welch t-test on per-donor yield (ask * P(convert)).
    Returns statistical significance, uplift estimate, and recommendation.
    """
    t_stat, p_value = stats.ttest_ind(control, treatment, equal_var=False)
    ctrl_mean = float(control.mean())
    treat_mean = float(treatment.mean())
    absolute_lift = treat_mean - ctrl_mean
    relative_lift_pct = (absolute_lift / ctrl_mean * 100) if ctrl_mean > 0 else 0.0
    significant = bool(p_value < alpha)

    # Observed power estimate
    pooled_std = float(np.sqrt((control.std() ** 2 + treatment.std() ** 2) / 2))
    effect_size = abs(absolute_lift) / pooled_std if pooled_std > 0 else 0.0
    n = min(len(control), len(treatment))
    ncp = effect_size * np.sqrt(n / 2)
    t_crit = stats.t.ppf(1 - alpha / 2, df=2 * n - 2)
    power_achieved = float(1 - stats.t.cdf(t_crit - ncp, df=2 * n - 2))

    if significant and absolute_lift > 0:
        recommendation = (
            f"SHIP: Treatment increases yield {relative_lift_pct:.1f}% "
            f"(Δ=${absolute_lift:.2f}/donor, p={p_value:.4f})"
        )
    elif significant and absolute_lift < 0:
        recommendation = (
            f"REJECT: Treatment reduces yield {relative_lift_pct:.1f}% "
            f"(Δ=${absolute_lift:.2f}/donor, p={p_value:.4f})"
        )
    else:
        recommendation = f"INCONCLUSIVE: No significant yield difference (p={p_value:.4f})"

    return ExperimentResult(
        control_mean_yield=round(ctrl_mean, 4),
        treatment_mean_yield=round(treat_mean, 4),
        absolute_lift=round(absolute_lift, 4),
        relative_lift_pct=round(relative_lift_pct, 2),
        p_value=round(float(p_value), 6),
        significant=significant,
        confidence_level=1 - alpha,
        power_achieved=round(power_achieved, 3),
        sample_size_control=len(control),
        sample_size_treatment=len(treatment),
        recommendation=recommendation,
    )


def minimum_detectable_effect(
    baseline_std: float,
    n_per_group: int,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Calculate minimum detectable yield difference at given power."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    mde = (z_alpha + z_beta) * baseline_std * np.sqrt(2 / n_per_group)
    return round(float(mde), 4)


def run_experiment_analysis() -> dict:
    control, treatment = simulate_pricing_experiment()
    result = run_yield_ab_test(control, treatment)
    mde = minimum_detectable_effect(
        baseline_std=float(control.std()),
        n_per_group=3000,
    )
    return {
        "control_mean_yield": result.control_mean_yield,
        "treatment_mean_yield": result.treatment_mean_yield,
        "absolute_lift_per_donor": result.absolute_lift,
        "relative_lift_pct": result.relative_lift_pct,
        "p_value": result.p_value,
        "statistically_significant": result.significant,
        "power_achieved": result.power_achieved,
        "mde_yield_dollars": mde,
        "recommendation": result.recommendation,
    }


if __name__ == "__main__":
    results = run_experiment_analysis()
    print("=== Donation Pricing A/B Experiment ===")
    for k, v in results.items():
        print(f"  {k}: {v}")
