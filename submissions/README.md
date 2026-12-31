# HighDimMI Submissions

HighDimMI welcomes two kinds of community and AI-agent contributions via Pull Request:

1. **Estimators (`submissions/estimators/<slug>/`)** — new or literature-baseline MI estimators tested against the HighDimMI wide suites.
2. **Benchmark Challenges (`submissions/challenges/<slug>/`)** — new high-dimensional distributions with provable analytical or high-precision quadrature ground-truth MI.

## Verification Lifecycle

Every PR goes through two stages:
1. **Automated CI Check:** Validates JSON metadata, blind API compliance (`estimate_mi(x, y, *, seed=0) -> float`), finiteness, permutation invariance, Gaussian monotonicity, and dataset SHA-256 fingerprints.
2. **Maintainer Review (`Verified by Jeremy Couthures`):** The maintainer audits the mathematical assumptions, verifies no benchmark leakage or generator hard-coding exists, reproduces or signs off on the evaluation, and updates `"status": "verified"` before merging to `main` (which automatically updates the live GitHub Pages leaderboard).

## Quick Start

```bash
# 1. Copy the estimator template
cp -r submissions/templates/estimator_template submissions/estimators/my_method

# 2. Implement estimate_mi(x, y, *, seed=0) and fill metadata.json
# 3. Verify locally
python scripts/verify_submission.py submissions/estimators/my_method
```

For AI-assisted or autonomous agent submissions, point your agent to [`AGENTS.md`](../AGENTS.md).
