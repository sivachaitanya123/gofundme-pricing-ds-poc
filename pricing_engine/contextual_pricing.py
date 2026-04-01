"""
Contextual / Adaptive Pricing Engine
Demonstrates: reinforcement learning-inspired contextual bandit for ask-amount optimization,
sparse behavioral signal modeling, intent-based donor segmentation
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional


@dataclass
class ContextualPricingPolicy:
    """
    Thompson Sampling contextual bandit for ask-amount selection.
    Maintains Beta posterior per (segment, ask_bucket) arm.
    Adapts based on conversion feedback — approximating RL-style adaptive pricing.
    """
    segments: list
    ask_buckets: list  # discrete ask-amount options
    alpha: np.ndarray  # Beta prior successes per arm
    beta: np.ndarray   # Beta prior failures per arm

    def sample_arm(self, segment_idx: int, rng: np.random.Generator) -> int:
        """Thompson sample: draw from each arm's Beta posterior, pick argmax."""
        samples = rng.beta(
            self.alpha[segment_idx],
            self.beta[segment_idx],
        )
        return int(np.argmax(samples))

    def update(self, segment_idx: int, arm_idx: int, converted: int) -> None:
        """Bayesian update: add success/failure to posterior."""
        self.alpha[segment_idx, arm_idx] += converted
        self.beta[segment_idx, arm_idx] += 1 - converted

    def best_ask(self, segment_idx: int) -> float:
        """Return the ask amount with highest posterior mean conversion."""
        means = self.alpha[segment_idx] / (self.alpha[segment_idx] + self.beta[segment_idx])
        # Yield-weighted: prefer asks with higher expected yield
        yields = np.array(self.ask_buckets) * means
        return float(self.ask_buckets[int(np.argmax(yields))])


def build_contextual_policy(
    segments: Optional[list] = None,
    ask_buckets: Optional[list] = None,
) -> ContextualPricingPolicy:
    """Initialize policy with uninformative Beta(1,1) priors."""
    if segments is None:
        segments = ["casual", "regular", "recurring"]
    if ask_buckets is None:
        ask_buckets = [15.0, 25.0, 35.0, 50.0, 75.0, 100.0, 150.0]
    n_seg = len(segments)
    n_arms = len(ask_buckets)
    return ContextualPricingPolicy(
        segments=segments,
        ask_buckets=ask_buckets,
        alpha=np.ones((n_seg, n_arms)),
        beta=np.ones((n_seg, n_arms)),
    )


def simulate_bandit_run(
    n_rounds: int = 10_000,
    true_elasticities: Optional[dict] = None,
    seed: int = 42,
) -> dict:
    """
    Simulate Thompson Sampling bandit over n_rounds.
    Returns per-segment convergence metrics and yield improvement vs random policy.
    """
    rng = np.random.default_rng(seed)
    segments = ["casual", "regular", "recurring"]
    ask_buckets = [15.0, 25.0, 35.0, 50.0, 75.0, 100.0, 150.0]
    segment_idx_map = {s: i for i, s in enumerate(segments)}

    if true_elasticities is None:
        true_elasticities = {"casual": -1.4, "regular": -0.9, "recurring": -0.5}

    # True base conversion at $50 ask
    base_conv = {"casual": 0.12, "regular": 0.20, "recurring": 0.35}

    policy = build_contextual_policy(segments, ask_buckets)
    random_yield = []
    bandit_yield = []

    for _ in range(n_rounds):
        seg = segments[rng.integers(0, len(segments))]
        s_idx = segment_idx_map[seg]
        e = true_elasticities[seg]
        bc = base_conv[seg]

        # Bandit arm selection
        arm_idx = policy.sample_arm(s_idx, rng)
        ask = ask_buckets[arm_idx]

        # True conversion probability
        p_conv = bc * (ask / 50.0) ** e
        p_conv = float(np.clip(p_conv, 0.01, 0.99))
        converted = int(rng.binomial(1, p_conv))
        policy.update(s_idx, arm_idx, converted)
        bandit_yield.append(ask * converted)

        # Random baseline: uniform arm selection
        rand_ask = ask_buckets[int(rng.integers(0, len(ask_buckets)))]
        rand_p = float(np.clip(bc * (rand_ask / 50.0) ** e, 0.01, 0.99))
        rand_conv = int(rng.binomial(1, rand_p))
        random_yield.append(rand_ask * rand_conv)

    # Convergence: best ask per segment at end
    best_asks = {seg: policy.best_ask(segment_idx_map[seg]) for seg in segments}
    bandit_mean = float(np.mean(bandit_yield))
    random_mean = float(np.mean(random_yield))
    lift_pct = (bandit_mean - random_mean) / random_mean * 100 if random_mean > 0 else 0.0

    return {
        "n_rounds": n_rounds,
        "bandit_mean_yield": round(bandit_mean, 4),
        "random_mean_yield": round(random_mean, 4),
        "yield_lift_vs_random_pct": round(lift_pct, 2),
        "converged_best_ask_per_segment": {k: round(v, 2) for k, v in best_asks.items()},
    }


if __name__ == "__main__":
    results = simulate_bandit_run()
    print("=== Contextual Pricing Bandit Results ===")
    for k, v in results.items():
        print(f"  {k}: {v}")
