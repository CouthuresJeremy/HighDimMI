# Fitted-model MI benchmark

Each condition uses 20,000 paired observations, 1,024 continuous predictors, one scalar outcome, and two seeded replicates. The six existing continuous estimators and ten added methods see identical paired rows within each condition and replicate. Parameters use the published code defaults throughout. The fitted-model implementations use the project's existing NumPy, SciPy, and scikit-learn dependencies.

## Model comparisons

The Gaussian, Student-t, separate Gaussian flow, histogram, adaptive product partition, partitioned copula, and partitioned flow evaluate the MI of a fitted model analytically. Gaussian mixture and joint triangular flow integrate fitted-model MI numerically. MINE evaluates the held-out Donsker–Varadhan objective of a fitted critic. The method READMEs describe the estimators and the practical fitting restrictions. [Estimator index](../README.md#estimators)

For the adaptive hybrids, the analytical formula is the probability-table MI plus the weighted sum of local Gaussian MI. The implementation uses one projection axis per block, regularized rank-one local cross-covariances, shared marginal transformations within each region, and two sample-split fits. Those design choices keep the estimator practical at 1,024 predictors. The population construction in the discussion permits general local cross-covariances, which the `partition_model_mi` evaluator also accepts. The fitted implementation reports MI with this fixed region budget and constrained projections.

The separate-flow fit uses invertible additive couplings and scalar tail maps with a joint Gaussian latent. The joint-flow fit uses a conditional affine coupling across blocks with a numerical marginal integral. These lightweight flow implementations test the two architectures discussed. [Normalizing flows for MI estimation](https://arxiv.org/abs/2403.02187) · [MINE](https://proceedings.mlr.press/v80/belghazi18a.html)

## Benchmark ground truth

The independent, dense Gaussian, sparse nonlinear, and scale-only cases use the same generator, seeds, and baseline results as the [existing vector–scalar benchmark](README.md). The scale-only reference is evaluated by one-dimensional quadrature. The five added cases have closed-form references.

- **Separate shear.** A Gaussian channel with correlation $0.8$ uses the final predictor. Before observation, add $1.5(X_1^2-1)$ to that predictor. This invertible within-block shear preserves the Gaussian channel MI of $-\log(1-0.8^2)/2$.
- **Student-t model.** Start with a Gaussian channel whose only nonzero cross-correlation is $0.6$. Multiply every predictor and the outcome by the same independent $\sqrt{3/\chi^2_3}$ scale per row. The entropy difference of the multivariate Student-t distribution gives the reference, including its shared-tail correction. [Student-t correction](https://onlinelibrary.wiley.com/doi/10.1111/sjos.12718)
- **Label mixture.** Let the uniform transform of the last predictor select one of six equally likely regions. Copy the region label to the output with probability $0.75$, otherwise draw the output region independently. Draw uniformly inside the chosen output region. MI is exactly the discrete label MI.
- **Local copulas.** Use two regions with label copy probability $0.6$. Inside each occupied region pair, use a Gaussian copula of correlation magnitude $0.85$, with opposite signs in the two input regions. The weights are diagonal $0.4$ and off-diagonal $0.1$. The exact MI is the label MI plus $-\log(1-0.85^2)/2$.
- **Rare labels.** Use 100,000 equally likely regions and a label copy probability of $0.01$. The continuous marginals are uniform on the channel axes and the joint density concentrates a small extra mass in diagonal cells. This tests the rare-dependence example in the discussion.

For the three region constructions, set $d=\alpha+(1-\alpha)/K$, where $K$ is the number of regions and $\alpha$ is the label copy probability. The exact label contribution is $d\log(Kd)+(1-d)\log(1-\alpha)$. The rare example samples labels directly, with memory proportional to the sample size.

## Results

The table gives **root mean squared error (RMSE)** in nats. The first row gives each reference MI. Bold marks the smallest unrounded RMSE per case. Each `mi_nats` value in the [raw CSV](fitted-models.csv) is a signed estimate from one replicate. The prose findings report mean MI where indicated. The [generated summary](fitted-models-summary.csv) gives the mean estimate, signed bias, and RMSE side by side for every cell.

For partitioned copula on the six-label mixture, the two CSV estimates are **0.920365** and **0.933698** nats, with reference **0.944720**. Their mean is **0.927031**. The square root of the mean of the two squared differences from the reference is **0.018903**, shown as **0.0189** in the table. Pooled RMSE applies that same formula across all 18 case–replicate errors for a method.

The heatmap uses **signed relative error**, computed as $100(\overline{\widehat I}-I_{\mathrm{true}})/I_{\mathrm{true}}$. A negative value indicates underestimation. The partitioned copula on the six-label mixture has a signed relative error of **−1.9%**. The independence control has zero true MI, so its gray column shows signed bias in nats. The color scale is linear from −100% to +100% and logarithmic beyond that range. The cell labels give the actual percentages.

![Signed relative mutual information error for sixteen estimators, with independence bias shown in nats](fitted-models.png)

| Method | Independent | Dense Gaussian | Sparse nonlinear | Scale only | Separate shear | Student-t model | Label mixture | Local copulas | Rare labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Population MI** | 0.0000 | 0.3367 | 0.3367 | 0.2535 | 0.5108 | 0.3927 | 0.9447 | 0.8337 | 0.0592 |
| Copula | **0.0000** | 0.3366 | 0.3367 | 0.2535 | 0.5108 | 0.3927 | 0.9447 | 0.8337 | 0.0592 |
| KSG | 0.0003 | 0.3360 | 0.3365 | 0.2538 | 0.5105 | 0.3148 | 0.9440 | 0.8338 | 0.0590 |
| Screened | **0.0000** | 0.3367 | **0.0035** | 0.1404 | 0.3921 | 0.1815 | 0.6279 | 0.6935 | 0.0592 |
| Ridge copula | 0.0382 | 0.0400 | 0.3755 | 0.2912 | 0.4329 | 0.2449 | 0.6689 | 0.7861 | 0.0970 |
| FlexCode | 0.0003 | 0.1179 | 0.0739 | 0.1273 | 0.3829 | 0.1607 | 0.5504 | 0.3383 | 0.0593 |
| Spline flow | 0.0003 | 0.1236 | 0.0875 | 0.1225 | 0.3665 | 0.1384 | 0.5063 | 0.3499 | 0.0592 |
| Gaussian | 0.0263 | 0.0296 | 0.3103 | 0.2279 | 0.4289 | 0.0235 | 0.5801 | 0.7092 | **0.0335** |
| Student-t | 0.0263 | 0.0296 | 0.3103 | 0.2279 | 0.4289 | **0.0084** | 0.5801 | 0.7092 | **0.0335** |
| Separate Gaussian flow | 0.0263 | 0.0295 | 0.3103 | 0.2278 | **0.0177** | 0.1419 | 0.5806 | 0.7092 | 0.0335 |
| Histogram | 0.6931 | 0.3565 | 0.3565 | 0.4397 | 0.1823 | 0.3004 | 0.2516 | **0.1406** | 0.6339 |
| Product partition | 0.0012 | 0.1211 | 0.0980 | 0.0214 | 0.3531 | 0.1871 | 0.0199 | 0.3241 | 0.0581 |
| Partitioned copula | 0.0030 | 0.1175 | 0.0898 | 0.0199 | 0.3478 | 0.1774 | **0.0189** | 0.2338 | 0.0567 |
| Partitioned flow | 0.0029 | 0.1182 | 0.0914 | **0.0199** | 0.3493 | 0.1790 | 0.0189 | 0.2548 | 0.0567 |
| Gaussian mixture | 0.0003 | 0.2035 | 0.2134 | 0.0899 | 0.4143 | 0.3173 | 0.5190 | 0.5943 | 0.0579 |
| Joint flow | 0.0242 | **0.0273** | 0.1293 | 0.2231 | 0.0576 | 0.1572 | 0.6328 | 0.6684 | 0.0391 |
| MINE | 0.4276 | 0.3399 | 0.4961 | 0.5489 | 0.8853 | 0.3843 | 0.8567 | 0.9609 | 0.4994 |

## Findings

- The separate Gaussian flow recovered the shear channel with a mean estimate of 0.528 nats against 0.511 true. The closest existing estimator, spline flow, averaged 0.144. On the common-tail case, the Student-t fit averaged 0.401 against 0.393 true, and the closest existing estimator averaged 0.254.
- The adaptive partitioned copula averaged 0.927 nats on the six-label mixture against 0.945 true. On local copulas it averaged 0.601 against 0.834 true, compared with 0.510 for the product-only partition and 0.495 for FlexCode, the closest existing estimator. Across all nine cases its pooled RMSE was 0.161 nats, compared with 0.252 for spline flow, the lowest-error existing estimator.
- The three adaptive partition methods were close on the scale-only case, with mean estimates near 0.233 nats against a reference of 0.253. Screened copula retained the lowest error on sparse nonlinear dependence.
- The Cartesian histogram returned about $\log 2$ for every case, including independence, because the predictor grid assigned each sample its own label. The rare-label case remained difficult. The partitioned copula averaged 0.0025 nats against 0.0592 true, while the Gaussian estimate of 0.0258 nats was comparable to its own 0.0263-nat independence estimate. The MINE configuration gave negative held-out scores on several cases, including independence.

These rankings describe the tested generators and two replicates per case. The adaptive methods fit a finite set of projection-based regions. The universal approximation result in the discussion concerns a sequence of increasingly rich partition families. An analytical fitted-model MI can still be biased when the fitted family omits dependence or when empirical region counts are too sparse.

## Reproduce the comparison

Run from the HighDimMI directory.

```sh
python -m pip install -e ".[fast-benchmark]"
python -m highdimmi benchmark-models --samples 20000 --features 1024 --repeats 2 --seed 41 --folds 3 --threads 5 --ksg-backend shared --verify-datasets benchmarks/dataset-manifest.csv > fitted-models.csv
```

The recorded fits used five BLAS threads for the added methods, six for the new baseline cases, and the published settings for the four reused baseline cases. The recorded Gaussian mixture fits reached their convergence criterion within the 150-iteration budget. The benchmark reports signed estimates and errors, including numerical and held-out estimates below zero.

Regenerate the two published figures and the fitted-model summary from the archived CSVs with the [reproduction commands](reproducibility.md#reproduce-the-summaries-and-figures).
