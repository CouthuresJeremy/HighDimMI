# Non-Gaussian MI at fixed predictor width

This report records the original six-estimator run. The [16-estimator comparison](noise-sweeps-comparison.md) reruns this sweep and the additive sweep.

Each condition uses 20,000 paired observations, 1,024 continuous predictors, one scalar continuous outcome, and two replicates. The predictor matrix stays the same across conditions within a replicate. Each cross-fitted estimator also reuses its fold assignments across conditions. The number of informative features changes, while the exact population MI for each dependent channel stays fixed.

| Informative | Uninformative | Uninformative fraction |
| ---: | ---: | ---: |
| 1,024 | 0 | 0% |
| 512 | 512 | 50% |
| 256 | 768 | 75% |
| 64 | 960 | 93.75% |
| 16 | 1,008 | 98.4375% |
| 1 | 1,023 | 99.90234375% |
| 0 | 1,024 | 100% |

## Population ground truth

Generate independent standard normals $Z_j$ and observe $X_j=\Phi(Z_j)$, where $\Phi$ is the standard normal CDF. Draw one random permutation of the columns per replicate. For each informative count $m>0$, let $A_m$ be the first $m$ columns under that permutation. The channel input is

$$
U_m=\Phi\left(\frac{1}{\sqrt{m}}\sum_{j\in A_m} Z_j\right).
$$

Every $U_m$ is uniform, and the outcome depends on the predictors only through $U_m$. This gives $I(X;Y)=I(U_m;Y)$ for every informative count. Predictors outside $A_m$ are independent of the informative predictors and of the outcome. The channel innovations are drawn independently of all predictors and reused across informative counts within each family, so changing $m$ changes the outcome through $U_m$ alone. The 100% condition uses a separate independent outcome with exact MI zero.

| Channel | Exact MI (nats) |
| --- | ---: |
| Student‑t | 0.2655549620 |
| Clayton | 0.4319456220 |
| Wrapped von Mises | 0.5715557744 |
| Fully independent | 0 |

The same exact-MI formulas apply because every standardized score is uniform after the CDF transform. As $m$ decreases, the signal concentrates in fewer predictors and each informative predictor has a larger weight in the score. This is complementary to the [additive benchmark and its MI derivations](non-gaussian-noise.md), where the informative block and outcome are fixed as the total width grows.

## Results

The figure shows mean estimates across the two replicates. The horizontal axis gives equal space to each tested condition. The dashed black lines mark the exact MI values.

![Mutual information estimates for six methods across six uninformative-feature fractions at a fixed width of 1,024 predictors](non-gaussian-noise-fixed.png)

The table gives RMSE in nats across both replicates. The [full results](non-gaussian-noise-fixed.csv) contain all 228 estimates and their signed errors.

| Channel | Noise fraction | Copula | KSG | Screened | Ridge copula | FlexCode | Spline flow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Student‑t | 0% | 0.2655 | 0.2648 | 0.2654 | **0.0924** | 0.1406 | 0.1369 |
| Student‑t | 50% | 0.2655 | 0.2648 | 0.2656 | **0.0963** | 0.1458 | 0.1414 |
| Student‑t | 75% | 0.2655 | 0.2652 | 0.2653 | **0.0945** | 0.1456 | 0.1409 |
| Student‑t | 93.75% | 0.2655 | 0.2648 | 0.2632 | **0.0975** | 0.1455 | 0.1398 |
| Student‑t | 98.44% | 0.2655 | 0.2647 | 0.2556 | **0.0908** | 0.1385 | 0.1296 |
| Student‑t | 99.90% | 0.2655 | 0.2640 | 0.0566 | 0.0951 | 0.0703 | **0.0449** |
| Clayton | 0% | 0.4319 | 0.4310 | 0.4319 | **0.1569** | 0.2026 | 0.1963 |
| Clayton | 50% | 0.4319 | 0.4310 | 0.4317 | **0.1611** | 0.2027 | 0.1947 |
| Clayton | 75% | 0.4319 | 0.4311 | 0.4307 | **0.1591** | 0.2030 | 0.1952 |
| Clayton | 93.75% | 0.4319 | 0.4310 | 0.4278 | **0.1609** | 0.1997 | 0.1924 |
| Clayton | 98.44% | 0.4319 | 0.4306 | 0.4165 | **0.1610** | 0.2009 | 0.1866 |
| Clayton | 99.90% | 0.4319 | 0.4308 | 0.1161 | 0.1571 | 0.1224 | **0.0848** |
| Wrapped von Mises | 0% | 0.5716 | 0.5714 | 0.5716 | 0.5451 | **0.4810** | 0.4857 |
| Wrapped von Mises | 50% | 0.5716 | 0.5711 | 0.5716 | 0.5387 | **0.4727** | 0.4808 |
| Wrapped von Mises | 75% | 0.5716 | 0.5711 | 0.5715 | 0.5407 | **0.4793** | 0.4842 |
| Wrapped von Mises | 93.75% | 0.5716 | 0.5718 | 0.5711 | 0.5398 | **0.4762** | 0.4814 |
| Wrapped von Mises | 98.44% | 0.5716 | 0.5709 | 0.5689 | 0.5420 | 0.4717 | **0.4696** |
| Wrapped von Mises | 99.90% | 0.5716 | 0.5711 | 0.3194 | 0.5374 | 0.2171 | **0.2014** |
| Fully independent | 100% | **0.0000** | 0.0005 | **0.0000** | 0.0381 | 0.0006 | 0.0003 |

Ridge copula had the lowest errors on Student‑t and Clayton from 0% through 98.44% uninformative features. FlexCode or spline flow had the lowest error on wrapped von Mises throughout. Copula and KSG gave estimates within 0.002 nats of zero on all three dependent channels at every tested fraction, including the fully informative condition.

Concentrating the signal in one predictor improved Screened, FlexCode, and spline flow on all three channels. At 99.90% uninformative features, spline flow was closest to the exact MI for all three channels. Its pooled RMSE across channels and replicates was 0.129 nats, down from 0.301 with 16 informative predictors. Wrapped von Mises remained the hardest of the three at one informative predictor. The best mean estimate was 0.370 nats against an exact 0.572.

In the fully independent control, ridge copula averaged −0.038 nats and the other five methods averaged within 0.001 nats of zero. These comparisons describe two seeded replicates and three synthetic channels built from the same score construction.

## Reproduce the comparison

Run from the HighDimMI directory. The shared KSG backend reuses the predictor distance search across the outcomes within each replicate.

```sh
python -m pip install -e ".[fast-benchmark]"
python -m highdimmi benchmark-noise-fixed --samples 20000 --features 1024 --active-counts 1024 512 256 64 16 1 --repeats 2 --seed 57 --threads 8 --ksg-backend shared --methods copula ksg screened ridge-copula flexcode spline-flow > non-gaussian-noise-fixed.csv
```
