# Signed relative error across both noise sweeps

The reruns compare all 16 continuous estimators on the same 20,000 pairs per dataset and two seeded replicates per condition. They use seed 57 and the original archived dataset fingerprints. The [additive sweep](non-gaussian-noise.md) keeps 16 informative predictors and varies total width across 16, 64, 256, and 1,024. The [fixed-width sweep](non-gaussian-noise-fixed.md) keeps 1,024 predictors and reduces the number of informative predictors across 1,024, 512, 256, 64, 16, and 1. The fixed-width design therefore concentrates the same population information into fewer features as the uninformative fraction rises. The two designs use separate seeded draws.

The heatmap shows $100(\overline{\widehat I}-I_{\mathrm{true}})/I_{\mathrm{true}}$ for each estimator and dependent case. Negative values indicate underestimation. Exact MI stays at 0.265555 nats for Student‑t, 0.431946 for Clayton, and 0.571556 for wrapped von Mises. With zero population MI, signed relative error is undefined. For those controls use the signed bias in nats. The additive sweep has one independence control per width, and the fixed-width sweep has one at 1,024. The color scale is linear from −100% to +100% and logarithmic beyond that range.

![Signed relative MI error for all 16 estimators by channel and uninformative fraction in both noise sweeps](noise-sweeps-relative-error.png)

[Additive raw estimates](non-gaussian-noise-all-methods.csv) · [Fixed-width raw estimates](non-gaussian-noise-fixed-all-methods.csv)

## Results

The table ranks methods by the mean absolute value of the three signed relative errors at each noise fraction. Each channel's two replicate estimates are averaged before computing its signed percent error. The heatmap keeps the individual channel results and their signs.

| Uninformative | Additive leader | Mean absolute error | Fixed-width leader | Mean absolute error |
| ---: | --- | ---: | --- | ---: |
| 0% | MINE | 20.3% | Separate Gaussian flow | 40.8% |
| 50% | — | — | Separate Gaussian flow | 41.2% |
| 75% | MINE | 24.0% | Separate Gaussian flow | 40.9% |
| 93.75% | Partitioned copula | 44.6% | Separate Gaussian flow | 41.1% |
| 98.44% | Separate Gaussian flow | 42.1% | Separate Gaussian flow | 40.4% |
| 99.9% | — | — | Partitioned copula | 17.5% |

- In the additive sweep, MINE had the smallest average error at 16 and 64 predictors. Partitioned copula led at 256 predictors, and separate Gaussian flow led at 1,024.
- At 98.44% uninformative features both designs used 16 informative predictors out of 1,024. Separate Gaussian flow led in both. Its signed Student‑t error was −18.6% in the additive sweep and −13.5% in the fixed-width sweep. Its wrapped von Mises error was about −80% in both.
- At fixed width, separate Gaussian flow's average absolute error stayed near 41% through 98.44% noise. With one informative predictor remaining, partitioned copula led at 17.5%. Its signed errors on Student‑t, Clayton, and wrapped von Mises were about −17%, −15%, and −21%, respectively.

### Independence controls

Each cell is signed bias in **nats**, averaged over the two independent replicates. Column headings give the total predictor count.

| Estimator | Additive 16 | Additive 64 | Additive 256 | Additive 1,024 | Fixed 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Copula | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| KSG | -0.0035 | +0.0008 | +0.0010 | 0.0000 | +0.0001 |
| Screened | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Ridge copula | -0.0007 | -0.0026 | -0.0093 | -0.0351 | -0.0381 |
| FlexCode | 0.0000 | -0.0001 | -0.0001 | -0.0003 | -0.0005 |
| Spline flow | -0.0001 | -0.0001 | -0.0002 | -0.0006 | -0.0002 |
| Gaussian | +0.0004 | +0.0016 | +0.0059 | +0.0260 | +0.0246 |
| Student-t | +0.0004 | +0.0016 | +0.0059 | +0.0260 | +0.0246 |
| Separate Gaussian flow | +0.0004 | +0.0016 | +0.0059 | +0.0260 | +0.0246 |
| Histogram | +0.5946 | +0.6931 | +0.6931 | +0.6931 | +0.6931 |
| Product partition | +0.0012 | +0.0011 | +0.0011 | +0.0014 | +0.0012 |
| Partitioned copula | +0.0027 | +0.0025 | +0.0025 | +0.0026 | +0.0028 |
| Partitioned flow | +0.0025 | +0.0025 | +0.0024 | +0.0025 | +0.0028 |
| Gaussian mixture | +0.0001 | +0.0007 | 0.0000 | +0.0007 | -0.0001 |
| Joint flow | +0.0007 | +0.0055 | +0.0034 | +0.0319 | +0.0293 |
| MINE | -0.0092 | -0.0489 | -0.2152 | -0.4314 | -0.4476 |

The histogram assigned roughly 0.693 nats to independent pairs at widths of 64 or more. At 1,024 predictors, MINE's mean null bias was −0.4314 nats in the additive sweep and −0.4476 nats in the fixed-width sweep. These controls matter when interpreting errors on cases with positive reference MI.

The raw files contain 512 additive and 608 fixed-width estimates. Across the six original estimators, the largest difference from the original archives was below 0.0000021 nats. The rankings describe these synthetic channels and two replicates per condition.

## Reproduce the comparison

Run from the HighDimMI directory. The recorded additive run used five benchmark threads, with three threads for the resumed widths below 1,024 in the second replicate. The fixed-width run used seven benchmark threads. Both used the shared exact KSG backend and two OpenMP threads.

```sh
python -m pip install -e ".[fast-benchmark,figures]"
python -m highdimmi benchmark-noise --threads 5 --ksg-backend shared --verify-datasets benchmarks/dataset-manifest.csv > additive.csv
python -m highdimmi benchmark-noise-fixed --threads 7 --ksg-backend shared --verify-datasets benchmarks/dataset-manifest.csv > fixed-width.csv
python -m highdimmi benchmark-summary benchmarks/non-gaussian-noise-all-methods.csv --relative-error
python -m highdimmi benchmark-summary benchmarks/non-gaussian-noise-fixed-all-methods.csv --relative-error
python -m highdimmi benchmark-figures --noise-comparison
```

Set `OMP_NUM_THREADS=2` in the shell environment to match the recorded fits. The two summary commands export a full-precision `signed_relative_error_pct` column, left empty for the independent controls. Read `bias_nats` for those rows. The figure command reads the committed raw CSVs by default.
