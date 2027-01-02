# AGENTS.md — Guide for AI Coding Agents Contributing to HighDimMI

HighDimMI is a maintainer-verified scientific benchmark for high-dimensional mutual information (MI) estimation ($d_x$ up to $1{,}024$, $N = 20{,}000$, scalar $Y$). This file tells coding agents (Antigravity, Claude Code, Codex, Cursor, etc.) how to formalize, verify, and submit either a **new MI estimator** or a **new benchmark challenge** cleanly.

## 1. Scientific Rules (Strict)

1. **Blind Estimator Contract:** Your estimator MUST expose:
   ```python
   def estimate_mi(x: np.ndarray, y: np.ndarray, *, seed: int = 0) -> float:
       # x: shape (N, d_x), y: shape (N, d_y)
       # Return a single finite signed float in natural-log units (nats).
   ```
   Never inspect filenames, case names, informative feature indices, generator parameters, or true MI.
2. **No Benchmark Gaming:** Do not hard-code detectors for specific synthetic generators in `src/highdimmi/model_benchmarks.py` or `noise_benchmarks.py`. Methods must be general-purpose statistical/ML estimators.
3. **Preserve Signed Estimates:** Do not clip negative finite-sample estimates to `0.0` unless the underlying mathematical model strictly enforces nonnegativity (e.g., exact analytical MI of a fitted joint distribution $Q$). Null bias diagnostics rely on signed values.
4. **Full Coverage:** Select rankings in `metadata.json` and cover every dataset-replicate pair in each selection. The `vector-scalar` ranking has 106 pairs, `vector-low-dim` has 120, and the separate `vector-vector` comparison has 16.

## 2. Where the Current Frontier Has Room to Beat

Inspect `site/src/generated/benchmark-data.json` or `benchmarks/fitted-models.md` before designing an estimator:
- **Overall leader (v0.3.0, four ranked suites):** `gaussian-flow` (`0.338` equal-suite RMSE nats), just ahead of `student-t` and `gaussian` (both `0.345`). `partitioned-copula` is 5th (`0.381`) but leads `fitted-models` and `additive-noise`. The generated JSON always has the current ranking.
- **Hardest open failure modes:**
  - `rare-labels` (true MI `0.0592` nats; almost all methods collapse near `0` or hallucinate high null error).
  - `local-copulas` (true MI `0.8337` nats; best non-histogram method is `partitioned-copula` at `0.601`, RMSE `0.234`).
  - `separate-shear` (true MI `0.5108` nats; beaten by `gaussian-flow` at `0.018` RMSE, while partition methods lag at `~0.35`).
  - `fixed-width` sweep with a spread-out signal (`k = 16` to `1,024` informative features) — `partitioned-copula` loses most of the signal and trails `gaussian-flow` on every channel. At `k = 1` it matches or beats it.
  - `multi-index` interactions (`parity-2`, `parity-3`, `fold-tree-4`, `radial-8`) — the best calibrated RMSE is close to the true MI, so these signals are almost entirely missed.
  - **Null calibration:** keeping `Null RMSE < 0.005` nats at $d_x = 1{,}024$ while retaining high power on dense and nonlinear signals.

## 3. Step-by-Step Workflow for Submitting an Estimator

1. Copy the template:
   ```bash
   cp -r submissions/templates/estimator_template submissions/estimators/<your_slug>
   ```
2. Implement `estimate_mi(x, y, *, seed=0) -> float` in `submissions/estimators/<your_slug>/estimator.py` and complete `metadata.json` (`"status": "pending"`).
3. Run the automated contract & sanity verifier (`--quick` skips the full-size null check while you iterate):
   ```bash
   python scripts/verify_submission.py submissions/estimators/<your_slug>
   ```
   It fails if the estimator:
   - reports more than `0.1` nats in absolute value on independent data, at `N = 512, d_x = 16` or at the benchmark size `N = 20,000, d_x = 1,024`;
   - does not score a strong Gaussian channel at least `0.02` nats above an independent one (a medium channel out of order only gives a warning);
   - changes by more than `0.1` nats when rows are reordered;
   - invents information from a three-level `Y`. Raising `ValueError` for tied outcomes is fine.

   If a null bias is a documented property of a literature baseline, declare it as `known_null_bias_nats` in `metadata.json`.
4. *(Optional)* Run the official datasets locally and write `results.csv`. Each dataset is checked against the manifest first:
   ```bash
   python scripts/run_submission.py submissions/estimators/<your_slug>
   python scripts/run_submission.py submissions/estimators/<your_slug> --check        # rerun and compare
   python scripts/run_submission.py submissions/estimators/<your_slug> --fresh-seed   # errors on new draws
   ```
   **You do not need to run this step before opening a PR** (unless your method needs a GPU or you want local diagnostics): after reviewing your code, the maintainer can run all suites plus a fresh-seed check in parallel on GitHub Actions (`Evaluate Estimator Submission`) and commit the resulting `results.csv`.
   Fill in `year`, `strengths`, and `limitations` in `metadata.json`. The official draws are public, so a method can be tuned to them by accident. If you looked at them while developing, say so in your README, and report the `--fresh-seed` comparison. As a guide, on seed 2027 the overall score of `gaussian` moved by less than `0.001` nats and that of `partitioned-copula` by `0.010`, mostly from `high-mi-channel`.
5. Check repository data integrity:
   ```bash
   python scripts/build_site_data.py --check
   ```
   Submissions with `"status": "verified"` are added to the leaderboard. Pending ones are not.
6. Open a Pull Request using `.github/PULL_REQUEST_TEMPLATE.md`. Maintainer **Jeremy Couthures** reviews the mathematical assumptions, runs official verification, and upgrades `"status"` to `"verified"`.

### Pitfall: Held-Out Points on the Training Rank Grid

Cross-fitting does not protect a rank-based method that snaps held-out values to the nearest training rank. Held-out points then sit on the same grid as the training points, and a model fine enough to resolve that grid can report information in pure noise. A contributor saw about `+0.7` nats on independent benchmark data this way. Interpolate linearly between training ranks, and keep the model's resolution well below the sample size. The effect is weak at small `N`, which is why the verifier also tests the null at full size.

## 4. Submitting a New Benchmark Challenge

1. Copy `submissions/templates/challenge_template` to `submissions/challenges/<your_slug>`.
2. Implement deterministic `generate(n_samples, d_x, d_y, seed) -> (x, y, true_mi_nats)` in `generator.py`. Optionally set `true_mi_nats` in `metadata.json` to its value at `d_x = 1024`. The website displays it, and the verifier checks that both agree.
3. Write the exact analytical or high-precision quadrature proof in `truth_derivation.md`.
4. Verify with:
   ```bash
   python scripts/verify_submission.py submissions/challenges/<your_slug> --kind challenge
   ```
