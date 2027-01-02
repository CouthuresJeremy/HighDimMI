# HighDimMI Submissions

HighDimMI welcomes two kinds of community and AI-agent contributions via Pull Request:

1. **Estimators (`submissions/estimators/<slug>/`)** — new or literature-baseline MI estimators tested against the HighDimMI wide suites.
2. **Benchmark Challenges (`submissions/challenges/<slug>/`)** — new high-dimensional distributions with provable analytical or high-precision quadrature ground-truth MI.

## Verification Lifecycle

Every PR goes through two stages:
1. **Automated CI Check:** Validates JSON metadata, and blind API compliance (`estimate_mi(x, y, *, seed=0) -> float`). Estimators fail if they report information in independent data (small and full benchmark size), depend on row order, miss a strong Gaussian signal, or invent information from a tied `Y`. The dataset manifest is verified separately.
2. **Maintainer Review (`Verified by Jeremy Couthures`):** The maintainer audits the mathematical assumptions, verifies no benchmark leakage or generator hard-coding exists, runs the full 106-dataset evaluation (or `--check` if `results.csv` was included) plus a `--fresh-seed` comparison — locally or via the `Evaluate Estimator Submission` GitHub Actions workflow — commits `results.csv`, and updates `"status": "verified"` before merging to `main` (which automatically adds it to the live GitHub Pages leaderboard). Pending submissions are not ranked.

## Quick Start

```bash
# 1. Copy the estimator template
cp -r submissions/templates/estimator_template submissions/estimators/my_method

# 2. Implement estimate_mi(x, y, *, seed=0) and fill metadata.json
# 3. Verify locally
python scripts/verify_submission.py submissions/estimators/my_method

# 4. (Optional) Run all 106 official datasets locally and write results.csv
#    Not required for a PR — the maintainer can run them on GitHub Actions after review.
# python scripts/run_submission.py submissions/estimators/my_method
```

If your method needs extra packages, list them in `submissions/estimators/my_method/requirements.txt`.

For AI-assisted or autonomous agent submissions, point your agent to [`AGENTS.md`](../AGENTS.md).
