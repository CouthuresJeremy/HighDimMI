# Vector–scalar MI benchmark

The recorded run uses 20,000 independent paired rows, 1,024 continuous predictors, one scalar continuous outcome, and two replicates per scenario. All six estimators see identical pairs within a scenario and replicate. The three vector–scalar estimators share three outer folds and the same empirical marginal rank transform. The benchmark reuses the predictor scores across methods and outcomes within each replicate. Held-out scores can be negative when the fitted conditional density predicts less well than the marginal reference.

## Population ground truth

Independently draw $X\sim N(0,I_{1024})$ and $Z\sim N(0,1)$ for each row.

| Case | Outcome | True MI (nats) |
| --- | --- | ---: |
| Independent | $Y=Z$ | 0 |
| Dense Gaussian | $Y=0.7S+\sqrt{1-0.7^2}Z$, where $S=\sum_jX_j/\sqrt{1024}$ | 0.3366722766 |
| Sparse nonlinear | Same Gaussian channel, with $S=\Phi^{-1}(2\Phi(|X_{1024}|)-1)$ | 0.3366722766 |
| Scale only | $Y=\sigma Z$, where $\sigma=0.5$ or $2$ according to the sign of $X_{1024}$ | 0.2534713551 |

Both Gaussian-channel inputs $S$ are standard normal and measurable functions of $X$. Since the output depends on $X$ through $S$ alone, their MI is $-\log(1-0.7^2)/2$. In the scale-only case the conditional mean is always zero. The outcome density is the equally weighted mixture of the two centered normals. The reference is the average KL divergence of its two components to that mixture, evaluated by one-dimensional quadrature.

## Results

RMSE across the two replicates, in nats. The [full results](vector-scalar.csv) contain all 48 signed estimates and errors.

| Case | True MI | Copula | KSG | Screened | Ridge copula | FlexCode | Spline flow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | 0.0000 | 0.0000 | 0.0003 | 0.0000 | 0.0382 | 0.0003 | 0.0003 |
| Dense Gaussian | 0.3367 | 0.3366 | 0.3360 | 0.3367 | **0.0400** | 0.1179 | 0.1236 |
| Sparse nonlinear | 0.3367 | 0.3367 | 0.3365 | **0.0035** | 0.3755 | 0.0739 | 0.0875 |
| Scale only | 0.2535 | 0.2535 | 0.2538 | 0.1404 | 0.2912 | 0.1273 | **0.1225** |

Ridge copula estimated 0.2967 nats on average in the dense Gaussian case. Screened estimated 0.3332 nats in the sparse nonlinear case. The spline flow had the lowest error in the scale-only case and averaged 0.1310 nats against 0.2535 true. Ridge copula's mean score was −0.0382 nats under independence. These are comparisons on four designed channels with two replicates per channel.

## Reproduce the comparison

Run from the HighDimMI directory.

```sh
python -m pip install -e ".[fast-benchmark]"
python -m highdimmi benchmark-scalar --samples 20000 --features 1024 --repeats 2 --seed 41 --folds 3 --threads 8 --ksg-backend shared --methods copula ksg screened ridge-copula flexcode spline-flow > vector-scalar.csv
```

The shared KSG backend uses the same normal ranks, Chebyshev radii, strict marginal counts, and KSG-1 formula as the SciPy backend. It shares the vector-side distance search across the four scalar outcomes. A distance search may stop when a coordinate difference already exceeds every current joint radius, since the radii only decrease. With `--ksg-backend scipy` the benchmark calls the standard KSG implementation separately for each outcome. The tests compare the two results directly.

The recorded baselines used eight computation threads, and the three cross-fitted estimators used four. The cached predictor-rank benchmark gave the same 24 conditional estimates as a separate full-size run with ranks recomputed per fit.
