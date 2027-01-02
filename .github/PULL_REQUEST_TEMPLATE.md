## Submission Type
- [ ] New MI Estimator (`submissions/estimators/<slug>/`)
- [ ] New Benchmark Challenge (`submissions/challenges/<slug>/`)
- [ ] Literature / Documentation Update

## Summary
- **Method / Challenge Name:**
- **Author / Affiliation:**
- **Paper / Reference URL (if any):**
- **Key Assumptions & Limitations:**

## Automated Checks (Run Locally Before PR)
- [ ] `python scripts/verify_submission.py <path>` passes
- [ ] *(Optional)* `python scripts/run_submission.py <path>` wrote `results.csv` for all 106 datasets (otherwise the maintainer can run the full evaluation on GitHub Actions after code review; still recommended if your method requires a GPU)
- [ ] Any use of the official seeds during development is stated
- [ ] Estimator uses only `(x, y, *, seed=0)` with no leakage of case names or truth
- [ ] Signed estimates are preserved (no arbitrary clipping on negative held-out scores)
- [ ] `python scripts/build_site_data.py --check` passes

## Maintainer Verification Checklist (Jeremy Couthures)
- [ ] Mathematical assumptions & implementation audited
- [ ] No generator hard-coding or test leakage
- [ ] Full 106/106 benchmark evaluated (or reproduced with `--check`) and fresh-seed check compared (via `Evaluate Estimator Submission` GitHub Action or `run_submission.py`)
- [ ] `results.csv` committed and metadata `"status"` updated to `"verified"` with `"verified_by": "Jeremy Couthures"`
