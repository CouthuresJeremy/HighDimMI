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
- [ ] `python scripts/run_submission.py <path>` wrote `results.csv` for all 106 datasets (estimators)
- [ ] Any use of the official seeds during development is stated
- [ ] Estimator uses only `(x, y, *, seed=0)` with no leakage of case names or truth
- [ ] Signed estimates are preserved (no arbitrary clipping on negative held-out scores)
- [ ] `python scripts/build_site_data.py --check` passes

## Maintainer Verification Checklist (Jeremy Couthures)
- [ ] Mathematical assumptions & implementation audited
- [ ] No generator hard-coding or test leakage
- [ ] Full 106/106 benchmark results reproduced with `python scripts/run_submission.py <path> --check`
- [ ] Errors on new draws (`python scripts/run_submission.py <path> --fresh-seed`) are close to the official ones
- [ ] Metadata `"status"` updated to `"verified"` with `"verified_by": "Jeremy Couthures"`
