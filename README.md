# GoFundMe Donation Yield Optimization — Pricing Data Science POC

A production-ready demonstration of pricing data science for donation platform optimization, aligned with GoFundMe's Staff Data Scientist, Pricing role.

## What This Demonstrates

| Capability | Module | Relevance to GoFundMe |
|---|---|---|
| Price elasticity estimation via log-log regression | `pricing_engine/elasticity.py` | Estimating donor elasticity per segment to find optimal ask amounts |
| Sparse behavioral signal modeling | `pricing_engine/elasticity.py` | Intent features (page views, return visits, referral) as sparse proxies for willingness-to-pay |
| Causal A/B experimentation with power analysis | `pricing_engine/experimentation.py` | Yield-based hypothesis testing for pricing interventions |
| Reinforcement learning-style adaptive pricing | `pricing_engine/contextual_pricing.py` | Thompson Sampling contextual bandit adapting ask amounts per donor segment |

## Installation

```bash
pip install numpy pandas scipy scikit-learn pytest
```

## Run Tests

```bash
pytest tests/ -v
```

## Run Modules Directly

```bash
python pricing_engine/elasticity.py
python pricing_engine/experimentation.py
python pricing_engine/contextual_pricing.py
```

## Architecture

```
pricing_engine/
  elasticity.py          — Log-log demand estimation, yield-maximizing ask optimization
  experimentation.py     — Welch t-test, power analysis, yield A/B framework
  contextual_pricing.py  — Thompson Sampling bandit, Bayesian posterior updates
tests/
  test_elasticity.py
  test_experimentation.py
  test_contextual_pricing.py
```

## Author

[Sivachaitanyakumar Reddy Yarrakalva](https://www.linkedin.com/in/sivachaitanya-yarrakalva/) | [GitHub](https://github.com/sivachaitanya123)
