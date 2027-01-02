# Continuous vector–vector MI with low-dimensional outcomes

The ranking uses 20,000 pairs, 1,024 predictors and 2, 4 or 8 outcome coordinates.
Each condition has two replicates from seed 89. The 120 runs form a separate
ranking from the [original vector comparison](vector-vector.csv) and the
106-run scalar ranking. Scalar pairs serve as validation checks.

| Suite | Signal | Runs |
| --- | --- | ---: |
| Independence | No signal | 12 |
| Single | One informative coordinate, independent noise elsewhere | 36 |
| Distributed | A distinct predictor direction per outcome | 36 |
| Redundant | One shared direction across all outcomes | 36 |

Each signal suite crosses the three widths with population MI of 0.05, 0.5
and 1.5 nats. Every case has a Gaussian and a matched nonlinear version.
The [raw results](vector-low-dim.csv) and [scores](../site/public/data/vector-low-dim.csv)
report the evaluated methods. The [generator](../src/highdimmi/low_dimensional_benchmarks.py)
uses a shared draw within each matched pair and permutes predictor columns.

## Population references

Let $q$ be the outcome width and $r$ the number of informative directions.
For independent standard normals $Z\in\mathbb R^r$ from the predictors and
$E\in\mathbb R^q$, set

$$
Y=\rho U Z + (I_q+(\sqrt{1-\rho^2}-1)UU^\top)E,\qquad
\rho=\sqrt{1-\exp(-2T/r)}.
$$

The columns of $U$ are orthonormal. Use the first coordinate vector for
the single signal, the identity for distributed signals, and the normalized
all-ones vector for redundant signals. Independence uses $T=0$.
The marginal covariance of $Y$ is the identity. Its conditional covariance
given the predictors is $I_q-\rho^2UU^\top$. Hence
$I(X;Y)=-r\log(1-\rho^2)/2=T$. In the redundant case, each coordinate
carries a noisy observation of the same signal.

The nonlinear version adds $1.5(V^2-1)$ to each signal predictor using a
distinct retained predictor $V$. Subtracting the same term recovers the
original predictor. The invertible transformation preserves MI. For the
distributed suite the same eight pairs are sheared at every width, with
the first $q$ carrying signal. The independence control receives the same
one-pair shear as the single-signal suite.

## Evaluation

Select the ranking in estimator metadata with `"rankings": ["vector-low-dim"]`.
The estimator receives only paired arrays and a seed. Keep signed estimates.
The runner verifies dataset fingerprints before estimation. To reproduce a
submission or verify the new fingerprints from the repository root, run

```bash
python scripts/verify_submission.py submissions/estimators/my_method
python scripts/run_submission.py submissions/estimators/my_method --rankings vector-low-dim
python scripts/run_submission.py submissions/estimators/my_method --rankings vector-low-dim --check
python -m highdimmi benchmark-manifest --verify benchmarks/dataset-manifest.csv
python scripts/build_site_data.py --check
```

The default score is the square root of the mean of the four suite MSEs.
The alternatives are the geometric mean and maximum of the suite RMSEs.
The independence suite contributes 25% of the default MSE despite having
10% of the runs. Per-case means and RMSEs use both replicates. The ranking
requires all 120 results, with no transfer of scores from other rankings.

The initial methods use the package's standard Gaussian and Gaussian-copula
estimators. The benchmark measures MI in nats. Proficiency at a fixed
outcome resolution is planned separately.
