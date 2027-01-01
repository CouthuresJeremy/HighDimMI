# Benchmark coverage and reproducibility

## What each suite compares

The benchmarks grew around different questions. Their method lists and recorded CSVs reflect the comparison each suite was designed to make.

| CLI suite | Design | Default estimator coverage |
| --- | --- | --- |
| `benchmark` | Small continuous experiments with equal block widths, plus discrete categorical and ordinal channels | Copula and KSG on continuous cases. Screened joins when there are at least eight pairs. Discrete cases compare plug-in and direct Shannon. |
| `benchmark-scalar` | Four wide vector–scalar baselines | All 16 continuous estimators |
| `benchmark-noise` | Add independent predictors while holding the informative block fixed | All 16 continuous estimators |
| `benchmark-noise-fixed` | Vary informative-feature count at fixed total width | All 16 continuous estimators |
| `benchmark-models` | Compare the six baselines and ten fitted-model additions on nine wide vector–scalar cases | All 16 continuous estimators |

All wide commands use a common registry and dispatcher. `--methods` selects a subset. For example, `benchmark-noise-fixed --methods gaussian partitioned-copula` runs those two estimators. Full comparisons need at least 16 paired rows for the partition methods and MINE. The original scalar and noise CSVs record the six estimators available for those runs. The [noise reruns](noise-sweeps-comparison.md) cover all 16 estimators. [CLI registration](../src/highdimmi/__main__.py) · [Wide registry and dispatch](../src/highdimmi/scalar_benchmarks.py)

**The small suite includes genuine compatibility limits.** Ridge copula, FlexCode, and conditional spline flow require a scalar on one side, so a continuous case with two 48-feature blocks lies outside their implemented input shape. The discrete channels contain repeated category labels. KSG, FlexCode, and conditional spline flow reject tied outcomes, and the discrete plug-in and Shannon estimators target the probability masses of the labels. Continuous density estimates on numeric encodings would need a separate model for those categories. The small runner also fixes its estimator lists in code and applies minimum sample sizes, such as eight pairs for Screened. [Small runner](../src/highdimmi/benchmarks.py) · [Scalar shape check](../src/highdimmi/estimators/_scalar.py) · [Rank tie check](../src/highdimmi/estimators/_common.py)

## Reproduce the summaries and figures

Run these commands from the HighDimMI directory. The figure command reads the raw replicate estimates. The fitted-model heatmap shows the signed bias as a percentage of true MI, with the independence control shown as signed bias in nats. The original fixed-width noise plot shows mean estimated MI. The extra noise-comparison figure shows signed relative error for all 16 methods in both reruns.

```sh
python -m pip install -e ".[figures]"
python -m highdimmi benchmark-figures --input-dir benchmarks --output-dir build/figures --noise-comparison
python -m highdimmi benchmark-summary benchmarks/fitted-models.csv > build/fitted-models-summary.csv
```

The table in the fitted-model report rounds RMSE to four decimals. Its findings use the signed mean estimate where stated. The summary command checks the signed errors, rejects duplicate runs and mismatched replicate sets, and exports both metrics at full precision. Use `--relative-error` to add signed relative error for positive references. The original small benchmark already emits summary rows.

## Verify the paired data

```sh
python -m highdimmi benchmark-manifest --verify benchmarks/dataset-manifest.csv
python -m highdimmi benchmark-models --cases label-mixture --methods partitioned-copula --verify-datasets benchmarks/dataset-manifest.csv
```

The [dataset manifest](dataset-manifest.csv) covers the six wide comparisons, including `benchmark-multi-index` and `benchmark-vector-vector`, and the small benchmark's default configuration. Use `--suites` to check some of them. Each row gives the suite, case, seed, replicate, dimensions, and informative-feature count where applicable. SHA-256 covers both paired arrays, including their dtypes, shapes, order, and canonical little-endian bytes. The two array digests are combined in X–Y order. Identical pairs shared by the scalar and fitted-model suites have identical hashes. The manifest fingerprints were reconstructed from the archived configurations and the unchanged seeded generators. The archived runs predate fingerprint recording.

**SHA-256 matches only where every value is rounded identically.** NumPy, SciPy, and BLAS builds round some results differently, and the two newer suites even depend on the number of BLAS threads. The manifest therefore also stores a numerical sketch of each dataset: the root mean square and four random signed sums of each array. A dataset is verified if its SHA-256 matches, or if its sketch agrees within 10⁻⁷ of the root mean square. The command reports how many passed each way. A reordering or a different shape fails both checks. So does changing a single value of a full-size $X$ by more than about 0.0005 root mean squares; smaller isolated changes can pass the sketch. The categorical cases contain text labels and rely on SHA-256 alone.

| Environment (Windows) | SHA-256 matches | Largest sketch difference |
| --- | ---: | ---: |
| Anaconda Python 3.11.5, NumPy 1.26.2, SciPy 1.11.4 | 240 of the 240 in the first five suites | 0 |
| PyPI NumPy 1.26.2, SciPy 1.11.4, 2 BLAS threads | 150 of 274 | 7.3 × 10⁻¹¹ |
| PyPI NumPy 2.5.0, SciPy 1.18.1, 2 BLAS threads | 158 of 274 | 1.9 × 10⁻⁹ |

The recorded hashes come from the first environment. Those of `benchmark-multi-index` and `benchmark-vector-vector` come from the third, with default threads, where all 34 match. Each sketch was computed in the environment that reproduced the recorded hash.

Use `--datasets-only` on any benchmark command to write a manifest for custom settings without running estimators. Save that CSV and pass it to the same suite with `--verify-datasets` to check before fitting. Verification accepts subsets of recorded cases and data settings and reports a mismatch before fitting. The digest covers input data. The numerical estimates also depend on the estimator version, fitting settings, and runtime.

## Versions and archived runs

HighDimMI **0.3.0** uses the full continuous estimator registry for all wide suites and publishes the 16-method noise reruns. Tag `v0.2.1` introduced the fitted-model signed relative error heatmap. Tag `v0.2.0` identifies the original RMSE heatmap and the introduction of the reproduction commands and SHA-256 v1 manifest. `python -m highdimmi --version` reports the package version.

| Archived result | HighDimMI Git revision that introduced it |
| --- | --- |
| `vector-scalar.csv` | `ace04a7` |
| `non-gaussian-noise.csv` | `209e1e6` |
| `non-gaussian-noise-fixed.csv` | `9a50fad` |
| `fitted-models.csv` | `7d59a43` |

The figures were checked byte-for-byte on the project environment with Python 3.11.5, NumPy 1.26.2, SciPy 1.11.4, and Matplotlib 3.8.0. For new fits, consult the linked per-suite reports for flags and the original mix of thread counts. Platform, package, BLAS, font, and renderer differences can affect data hashes, estimates, or image bytes. Verify hashes before comparing new numerical runs.
