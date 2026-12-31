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
4. **Full Coverage:** Leaderboard entries must cover all 106 dataset-replicate pairs across the 4 wide suites (`fitted-models`, `multi-index`, `additive-noise`, `fixed-width`).

## 2. Where the Current Frontier Has Room to Beat

Inspect `site/src/generated/benchmark-data.json` or `benchmarks/fitted-models.md` before designing an estimator:
- **Overall leader (v0.3.0):** `partitioned-copula` (`0.2275` equal-suite RMSE nats).
- **Hardest open failure modes:**
  - `rare-labels` (true MI `0.0592` nats; almost all methods collapse near `0` or hallucinate high null error).
  - `local-copulas` (true MI `0.8337` nats; best non-histogram method is `partitioned-copula` at `0.601`, RMSE `0.234`).
  - `separate-shear` (true MI `0.5108` nats; beaten by `gaussian-flow` at `0.018` RMSE, while partition methods lag at `~0.35`).
  - `fixed-width` sparsity sweep (`k = 1` informative feature among `1,024` predictors) — `partitioned-copula` drops sharply compared to `gaussian-flow`.
  - **Null calibration:** keeping `Null RMSE < 0.005` nats at $d_x = 1{,}024$ while retaining high power on dense and nonlinear signals.

## 3. Step-by-Step Workflow for Submitting an Estimator

1. Copy the template:
   ```bash
   cp -r submissions/templates/estimator_template submissions/estimators/<your_slug>
   ```
2. Implement `estimate_mi(x, y, *, seed=0) -> float` in `submissions/estimators/<your_slug>/estimator.py` and complete `metadata.json` (`"status": "pending"`).
3. Run the automated contract & sanity verifier:
   ```bash
   python scripts/verify_submission.py submissions/estimators/<your_slug>
   ```
4. Check repository data integrity:
   ```bash
   python scripts/build_site_data.py --check
   ```
5. Open a Pull Request using `.github/PULL_REQUEST_TEMPLATE.md`. Maintainer **Jeremy Couthures** reviews the mathematical assumptions, runs official verification, and upgrades `"status"` to `"verified"`.

## 4. Submitting a New Benchmark Challenge

1. Copy `submissions/templates/challenge_template` to `submissions/challenges/<your_slug>`.
2. Implement deterministic `generate(n_samples, d_x, d_y, seed) -> (x, y, true_mi_nats)` in `generator.py`. Optionally set `true_mi_nats` in `metadata.json` to its value at `d_x = 1024`. The website displays it, and the verifier checks that both agree.
3. Write the exact analytical or high-precision quadrature proof in `truth_derivation.md`.
4. Verify with:
   ```bash
   python scripts/verify_submission.py submissions/challenges/<your_slug> --kind challenge
   ```
