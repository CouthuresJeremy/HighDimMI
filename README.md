# HighDimMI

**Live Leaderboard & Explorer:** [https://couthuresjeremy.github.io/HighDimMI/](https://couthuresjeremy.github.io/HighDimMI/)

HighDimMI is an open, reproducible benchmark and Python framework for developing and comparing mutual information (MI) estimators on high-dimensional random vectors ($d_x$ up to 1,024, $N = 20{,}000$). The primary target is continuous, ordered measurements, motivated by proficiency estimation and concept-based interpretability.

- **Interactive Leaderboard:** [couthuresjeremy.github.io/HighDimMI/](https://couthuresjeremy.github.io/HighDimMI/)
- **Failure-Mode Explorer & Noise Curves:** [couthuresjeremy.github.io/HighDimMI/explore/](https://couthuresjeremy.github.io/HighDimMI/explore/)
- **Problem, Proficiency & Metrics:** [couthuresjeremy.github.io/HighDimMI/problem/](https://couthuresjeremy.github.io/HighDimMI/problem/)
- **History & Papers (1948 to 2026):** [couthuresjeremy.github.io/HighDimMI/history/](https://couthuresjeremy.github.io/HighDimMI/history/)
- **Submit an Estimator or Test Case:** [couthuresjeremy.github.io/HighDimMI/submit/](https://couthuresjeremy.github.io/HighDimMI/submit/) (also see [`AGENTS.md`](AGENTS.md))
- **Direct Machine-Readable Data:** [`leaderboard.csv`](https://couthuresjeremy.github.io/HighDimMI/data/leaderboard.csv) · [`benchmark-data.json`](https://couthuresjeremy.github.io/HighDimMI/data/benchmark-data.json)

## Run HighDimMI

The [continuous vector–vector benchmark](benchmarks/vector-low-dim.md) compares outcomes of width 2, 4 and 8 across 120 runs. Its [scores](site/public/data/vector-low-dim.csv) are separate from the vector–scalar ranking and the original 16-run vector comparison.

Run these commands from the `HighDimMI` directory with Python 3.10 or later.

```sh
python -m pip install -e .
python -m highdimmi benchmark --samples 64 256 --dimensions 1 48 --repeats 8 --seed 0 > benchmark.csv
python -m highdimmi estimate paired.npz --kind continuous-ordinal --method screened
python -m highdimmi estimate levels.npz --kind discrete-ordinal --method shannon
python -m highdimmi estimate wide_and_scalar.npz --method spline-flow
python -m highdimmi estimate wide_and_scalar.npz --method partitioned-copula --seed 41
```

For `estimate`, save two arrays named `x` and `y` with `numpy.savez("paired.npz", x=x, y=y)`. Each row is one paired observation. The arrays can have different numbers of feature columns, and a one-dimensional array represents one feature. Use finite real values for continuous inputs, numeric level codes for discrete ordinal inputs, and strings or numeric labels for discrete categorical inputs. The command returns a JSON object with the estimate in nats. From Python, import `gaussian_copula_mi`, `ksg_mi`, `screened_copula_mi`, `discrete_mi`, or `shannon_mi` from `highdimmi`.

## Data types

| Type | Working definition | Example |
| --- | --- | --- |
| Discrete categorical | Observations take one of several labels with no intrinsic order. | Blood type |
| Discrete ordinal | Observations take discrete levels with an intrinsic order. The spacing between levels need not be meaningful. | A rating from 1 to 5 |
| Continuous ordinal | A working term for continuous measurements whose ordering is meaningful. Where the application establishes only order, numerical distances should not be assumed meaningful. | A continuous severity score on a scale where only the ordering is validated |

## Estimators

Each method directory contains its implementation and a README with the derivation, implementation steps, usage, and limitations.

| Method | CLI option | Computation |
| --- | --- | --- |
| [Shrinkage Gaussian copula](src/highdimmi/estimators/copula/README.md) | `copula` (continuous default) | Estimates MI from a regularized covariance of normal scores. |
| [KSG-1](src/highdimmi/estimators/ksg/README.md) | `ksg` | Estimates continuous MI with joint and marginal neighbor counts. |
| [Screened copula](src/highdimmi/estimators/screened/README.md) | `screened` | Screens for a strong feature pair and scores its dependence on held-out rows. |
| [Ridge Gaussian copula](src/highdimmi/estimators/ridge_copula/README.md) | `ridge-copula` | Fits a scalar normal-score conditional mean using ridge regression on the full feature block. |
| [FlexCode](src/highdimmi/estimators/flexcode/README.md) | `flexcode` | Regresses the coefficients of a scalar conditional density on supervised features. |
| [Conditional spline flow](src/highdimmi/estimators/spline_flow/README.md) | `spline-flow` | Fits an increasing scalar spline to model the conditional CDF and likelihood. |
| [Multivariate Gaussian](src/highdimmi/estimators/gaussian/README.md) | `gaussian` | Computes exact Gaussian MI from raw-value covariance. |
| [Elliptical Student-t](src/highdimmi/estimators/student_t/README.md) | `student-t` | Adds a common-tail correction to Gaussian scatter MI. |
| [Separate Gaussian flows](src/highdimmi/estimators/gaussian_flow/README.md) | `gaussian-flow` | Uses separate invertible block maps and computes Gaussian latent MI. |
| [Cartesian histogram](src/highdimmi/estimators/histogram/README.md) | `histogram` | Computes discrete MI of the two Cartesian region labels. |
| [Adaptive product partition](src/highdimmi/estimators/product_partition/README.md) | `product-partition` | Learns disjoint regions and fits their dependence on a separate sample. |
| [Partitioned Gaussian copula](src/highdimmi/estimators/partitioned_copula/README.md) | `partitioned-copula` | Combines region-label MI with local Gaussian-copula MI. |
| [Partitioned Gaussian flows](src/highdimmi/estimators/partitioned_flow/README.md) | `partitioned-flow` | Fits shared invertible marginal maps within regions and uses analytical local MI. |
| [Gaussian mixture](src/highdimmi/estimators/gaussian_mixture/README.md) | `gaussian-mixture` | Integrates the fitted mixture's MI by Monte Carlo. |
| [Joint triangular flow](src/highdimmi/estimators/joint_flow/README.md) | `joint-flow` | Fits a conditional affine coupling and integrates the output marginal numerically. |
| [MINE](src/highdimmi/estimators/mine/README.md) | `mine` | Fits a neural critic and evaluates a variational objective on held-out pairs. |
| [Discrete plug-in](src/highdimmi/estimators/plugin/README.md) | `plugin` (discrete default) | Computes MI directly from the empirical joint and marginal frequencies. |
| [Direct Shannon computation](src/highdimmi/estimators/shannon/README.md) | `shannon` | Computes discrete MI as the sum of the marginal entropies minus the joint entropy. |

The continuous estimators assume independent paired observations and continuous distributions with finite MI. A useful estimate depends on sample size, dimension, and the structure of the dependence.

Ridge copula, FlexCode, and conditional spline flow take a single-column block on either side. They fit the empirical marginal ranks on training folds and report the held-out log-density gain in nats. A negative estimate can occur when the fitted conditional density predicts held-out outcomes worse than the marginal baseline. When measurements carry only ordering information, the original rank-based methods preserve monotone marginal transformations. Raw-value density fits and supervised projection methods can depend on the chosen coordinate scales and transforms.

## Benchmarks

The [proposed analytic neural activation and mixed-type MI challenges](benchmarks/neural-activations.md) cover ReLU atoms, activation masks, low-intrinsic-dimensional neural representations and categorical features with known population MI. They are unranked and do not change the existing leaderboard.

The [full noise-sweep comparison](benchmarks/noise-sweeps-comparison.md) shows signed relative error for all 16 continuous estimators under additive and fixed-width noise.

The [benchmark reproducibility guide](benchmarks/reproducibility.md) explains estimator coverage, CSV metrics, dataset fingerprints, figure regeneration, and release versions.

The benchmark runs seeded replicates and reports population MI in the `true_mi_nats` CSV column, alongside mean estimated MI, bias, sample standard deviation, and RMSE. Within each replicate, all applicable methods use the same observations.

### Benchmark ground truth

| Case | Population MI (nats) |
| --- | ---: |
| Continuous independent blocks | 0 |
| Continuous sparse monotone channel | 0.3366722766 |
| Continuous sparse nonmonotone channel | 0.3366722766 |
| Continuous distributed channel | 0.3366722766 |
| Discrete categorical channel | 0.4595804290 |
| Discrete ordinal channel | 0.4482538266 |

**Continuous cases.** Independence gives zero MI. The dependent cases each contain one Gaussian channel $Y_0=\rho S+\sqrt{1-\rho^2}Z$ with independent standard normals $S,Z$ and $\rho=0.7$. Its marginal output has variance $1$ and its conditional output has variance $1-\rho^2$, so the difference of the Gaussian entropies gives $I=-\tfrac12\log(1-\rho^2)$.

- In the sparse monotone case, the input coordinate is $\exp(S)$. The transform is invertible, so it preserves the channel MI. The other coordinates are independent noise.
- In the sparse nonmonotone case, the input is $\epsilon\Phi(S)$, where $\Phi$ is the standard normal CDF and $\epsilon$ is an independent random sign. The magnitude recovers $S$, while the sign carries no information about the output. The other coordinates are independent noise.
- In the distributed case, the channel input is the projection onto the unit all-ones vector $q=(1,\ldots,1)/\sqrt d$. The output is placed along the same direction. The orthogonal output directions contain independent noise. In the original Gaussian coordinates the cross-covariance is $\rho q q^\mathsf{T}$, so all cross-feature pairs share the signal of one Gaussian channel. The componentwise exponential applied to the input preserves its MI.

**Discrete cases.** The input is uniform on three states. For a conditional transition matrix $T$, the joint probability is $P(X=i,Y=j)=T_{ij}/3$. Each matrix has column sums of one, so the output is uniform as well. Ground truth follows from $\log 3-\tfrac13\sum_i H(T_{i,\cdot})$, with zero probabilities contributing zero to the entropy. [Shannon’s entropy formulation](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf)

| Channel | Conditional output probabilities for the three inputs |
| --- | --- |
| Categorical | `(0.8, 0.1, 0.1)`, `(0.1, 0.8, 0.1)`, `(0.1, 0.1, 0.8)` |
| Ordinal | `(0.8, 0.2, 0)`, `(0.2, 0.6, 0.2)`, `(0, 0.2, 0.8)` |

### Continuous comparison

The table reports RMSE in nats at 48 features per side.

```sh
python -m highdimmi benchmark --samples 64 128 256 --dimensions 48 96 --repeats 32 --seed 41
```

| Continuous case | Samples | True MI | Copula RMSE | KSG RMSE | Screened RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent | 64 | 0.000 | 0.019 | 0.085 | 0.000 |
| Sparse monotone | 64 | 0.337 | 0.322 | 0.278 | 0.134 |
| Sparse nonmonotone | 64 | 0.337 | 0.326 | 0.316 | 0.244 |
| Distributed | 64 | 0.337 | 0.319 | 0.279 | 0.336 |
| Independent | 128 | 0.000 | 0.002 | 0.082 | 0.013 |
| Sparse monotone | 128 | 0.337 | 0.334 | 0.330 | 0.070 |
| Sparse nonmonotone | 128 | 0.337 | 0.336 | 0.339 | 0.126 |
| Distributed | 128 | 0.337 | 0.330 | 0.323 | 0.336 |

Screening reduced error in both sparse cases and still underestimated their MI on average. Its mean estimate was near zero in the distributed case. KSG had the lowest RMSE there.

### Discrete comparison

The plug-in and direct Shannon summaries from the following run agreed within `1.2e-16` nats.

```sh
python -m highdimmi benchmark --samples 64 256 --dimensions 1 --repeats 32 --seed 41
```

| Discrete case | Samples | True MI | Mean MI (both) | RMSE (both) |
| --- | ---: | ---: | ---: | ---: |
| Categorical | 64 | 0.4596 | 0.4861 | 0.0871 |
| Ordinal | 64 | 0.4483 | 0.4800 | 0.0747 |
| Categorical | 256 | 0.4596 | 0.4613 | 0.0466 |
| Ordinal | 256 | 0.4483 | 0.4501 | 0.0284 |

### Vector–scalar comparison

The [vector–scalar benchmark](benchmarks/README.md) uses 20,000 paired observations with 1,024 features on one side and one scalar outcome on the other. It compares all six continuous estimators on the same simulated rows with known reference MI.

The [non-Gaussian noise benchmark](benchmarks/non-gaussian-noise.md) tests Student‑t, Clayton, and wrapped von Mises channels while increasing the fraction of independent input features. It keeps the informative columns and outcomes fixed across widths and includes a fully independent control.

The [fixed-width noise benchmark](benchmarks/non-gaussian-noise-fixed.md) compares the same channels and estimators with 1,024 predictors throughout. It varies the number of informative predictors from 1,024 down to one, with a fully independent control, while keeping each channel's population MI fixed across the dependent conditions.

The [fitted-model benchmark](benchmarks/fitted-models.md) compares the six existing estimators and ten added methods on matched vector–scalar data, including an invertible shear, a common-scale Student-t distribution, and three disjoint-region constructions.

## Project layout

```text
HighDimMI/
├── pyproject.toml               Package and dependencies
├── src/highdimmi/
│   ├── __main__.py              Estimate and benchmark commands
│   ├── benchmarks.py            Data generators and error summaries
│   ├── scalar_benchmarks.py     Known-MI vector–scalar experiments
│   ├── noise_benchmarks.py      Non-Gaussian channels and matched noise padding
│   ├── model_benchmarks.py      Comparison of analytical and numerical fitted models
│   └── estimators/
│       ├── _common.py           Shared ranks, validation, and counts
│       ├── copula/              Gaussian copula
│       ├── ksg/                 KSG-1
│       ├── screened/            Screened copula
│       ├── ridge_copula/        Vector–scalar ridge baseline
│       ├── flexcode/            Conditional density by basis regression
│       ├── spline_flow/         Conditional scalar spline density
│       ├── plugin/              Discrete plug-in
│       └── shannon/             Direct Shannon computation
├── benchmarks/                  Full-scale vector–scalar results
└── tests/                       Estimator and command checks
```

Run the checks with `python -m unittest discover -s tests`.
