# HANDOFF_CLAUDE.md — Clean Task Split for Follow-Up Work

The repository foundation, verified data pipeline (`scripts/build_site_data.py`), submission verifier (`scripts/verify_submission.py`), `AGENTS.md`, GitHub workflows, and the complete English interactive website (`site/`) are already built and verified.

Here are the highest-leverage mechanical / coding tasks you can safely hand to Claude (Claude Code) without risking regressions:

## Safe, High-Value Tasks for Claude

1. **Implement New Literature Baselines (following `AGENTS.md`):**
   - `InfoNCE / NWJ` neural estimator with proper regularization & cross-fitting in `submissions/estimators/infonce/`.
   - `PECC-MI` (Projection-Error-Corrected Copula MI) integration behind the exact `estimate_mi(x, y, *, seed=0)` contract.
   - `BMI` adapter script to evaluate HighDimMI estimators on `cbg-ethz/bmi` tasks.
   - *Rule:* Always run `python scripts/verify_submission.py submissions/estimators/<slug>` before opening a PR.

2. **Add Runtime & Memory Profiling Support:**
   - Extend the benchmark runner CLI (`src/highdimmi/model_benchmarks.py` and `noise_benchmarks.py`) with optional `--profile` columns (`wall_time_s`, `peak_rss_mb`) and update `scripts/build_site_data.py` to ingest them (the website schema already has `wall_time_s` and `peak_rss_mb` fields ready!).

3. **Fix Cross-Platform Discrete Manifest Dtype (Minor Package Issue):**
   - In `src/highdimmi/benchmarks.py`, discrete ordinal arrays use platform-dependent integer width (`int32` on Windows vs `int64` on Linux), causing `dataset-manifest.csv` SHA-256 verification to differ on Windows for `discrete-ordinal`. Normalizing to explicit `np.int64` (matching Linux archive hashes) makes `benchmark-manifest --verify` pass identically on Windows and Linux.

4. **Update Maintainer Profile & Links:**
   - Replace placeholder contact links (affiliation, email, GitHub username, Scholar/LinkedIn) in `site/src/pages/AboutPage.tsx`, `site/src/components/Layout.tsx`, and `data/literature.json`.

## Guardrails (Do Not Break)
- Never edit `benchmarks/*.csv` directly — they are immutable archived results.
- Always regenerate `site/src/generated/benchmark-data.json` via `python scripts/build_site_data.py --check`.
- Always verify the frontend builds cleanly via `cd site && npm run build`.
