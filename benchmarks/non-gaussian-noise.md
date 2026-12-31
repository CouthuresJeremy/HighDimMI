# Non-Gaussian MI under independent feature padding

This report records the original six-estimator run. The [16-estimator comparison](noise-sweeps-comparison.md) reruns this sweep and the fixed-width sweep.

The comparison uses 20,000 paired observations per replicate, two independently seeded replicates, 16 informative continuous features, and one continuous outcome. The same 16 columns and the same outcome rows appear at every width in a replicate.

The [fixed-width comparison](non-gaussian-noise-fixed.md) varies the fraction of independent features with 1,024 predictors throughout.

| Total predictors | Informative | Independent noise | Noise fraction |
| ---: | ---: | ---: | ---: |
| 16 | 16 | 0 | 0% |
| 64 | 16 | 48 | 75% |
| 256 | 16 | 240 | 93.75% |
| 1,024 | 16 | 1,008 | 98.4375% |

Noise columns are independent uniform draws from a dedicated seeded pseudorandom stream, independent of both the informative features and the outcomes. They share the informative columns' uniform marginal distribution. At each width the feature order is shuffled, and each higher width retains the earlier noise columns. Each width also has a wholly independent outcome to measure null estimates at that dimension.

## Exact population MI

Let $Z_1,\ldots,Z_{16}$ be independent standard normals and let the observed informative columns be $X_j=\Phi(Z_j)$. Use the uniform score $U=\Phi(\sum_j Z_j/\sqrt{16})$. Every channel draws $Y$ from a conditional law depending only on $U$, which is recoverable from the informative block. Thus the channel MI is the MI of the full vector and scalar. If $N$ represents the nuisance columns, then $I((X,N);Y)=I(X;Y)$ because $N$ is independent of $(X,Y)$. The reference value stays fixed as noise is added.

| Channel | Conditional mechanism | True MI (nats) |
| --- | --- | ---: |
| Independent | Independent uniform outcome | 0 |
| Student‑t | Bivariate Student‑t channel with 3 degrees of freedom and dispersion correlation 0.6 | 0.2655549620 |
| Clayton | Clayton copula with parameter 2 and uniform outcome | 0.4319456220 |
| Wrapped von Mises | Uniform input plus von Mises phase noise with concentration 2, wrapped to $[0,1)$ | 0.5715557744 |

**Student‑t.** Let $A=F_{t_3}^{-1}(U)$. Given $A=a$, draw $Y$ from a Student‑t distribution with 4 degrees of freedom, location $\rho a$, and scale $\sqrt{(3+a^2)(1-\rho^2)/4}$. The pair $(A,Y)$ is bivariate Student‑t. The reference is $2h(t_3)-h(t_{3,R})$, where $R$ has diagonal entries 1 and off-diagonal entries $\rho$. The univariate and bivariate entropies have closed forms in gamma and digamma functions. This uses the Student‑t entropy calculation in the *Beyond Normal* benchmark with a single sufficient score for the wide input. [Beyond Normal, multivariate Student benchmark](https://arxiv.org/html/2306.11078#A4.SS1.SSS6)

**Clayton.** For independent $W\sim\mathrm{Uniform}(0,1)$, set

$$
Y=\left[1+U^{-\theta}\left(W^{-\theta/(1+\theta)}-1\right)\right]^{-1/\theta}.
$$

This inverts the conditional CDF of the Clayton copula $C(u,v)=(u^{-\theta}+v^{-\theta}-1)^{-1/\theta}$. For uniform marginals, MI is the expected log copula density. In this family the Kendall distribution is $K(t)=t[1+(1-t^\theta)/\theta]$, so $\mathbb E[-\log C(U,Y)]=\int_0^1K(t)/t\,dt=1+1/(1+\theta)$. Substituting into the log density gives $I=\log(1+\theta)-\theta/(1+\theta)$. [Clayton mutual-information formula](https://www.r-project.org/nosvn/conferences/useR-2015/presentations/84.pdf#page=5)

**Wrapped von Mises.** With independent phase noise $E\sim\mathrm{vonMises}(0,\kappa)$, set $Y=(U+E/(2\pi))\bmod 1$. The output is uniform, and the conditional density at each input is a rotation of the same phase density. The MI is $\log(2\pi)-h(E)=\kappa I_1(\kappa)/I_0(\kappa)-\log I_0(\kappa)$, with $I_j$ the modified Bessel functions. [Von Mises entropy](https://www.scielo.br/scielo.php?pid=S0001-37652025000300301&script=sci_arttext&tlng=en)

## Results

Each cell is the root-mean-square error in nats against the channel's exact population MI, across both replicates. The [full CSV](non-gaussian-noise.csv) contains all 192 estimates and their signed errors.

| Channel | Noise fraction | Copula | KSG | Screened | Ridge copula | FlexCode | Spline flow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Student‑t | 0% | 0.0731 | 0.1177 | 0.2564 | 0.0649 | 0.0798 | **0.0619** |
| Student‑t | 75% | 0.1585 | 0.2315 | 0.2564 | **0.0662** | 0.0857 | 0.0750 |
| Student‑t | 93.75% | 0.2613 | 0.2597 | 0.2564 | **0.0728** | 0.1033 | 0.0963 |
| Student‑t | 98.44% | 0.2655 | 0.2643 | 0.2564 | **0.1049** | 0.1420 | 0.1320 |
| Clayton | 0% | 0.1314 | 0.2253 | 0.4190 | 0.1224 | 0.1405 | **0.0875** |
| Clayton | 75% | 0.2468 | 0.3894 | 0.4190 | 0.1239 | 0.1473 | **0.1060** |
| Clayton | 93.75% | 0.4214 | 0.4259 | 0.4190 | **0.1295** | 0.1604 | 0.1346 |
| Clayton | 98.44% | 0.4319 | 0.4312 | 0.4190 | **0.1592** | 0.1970 | 0.1829 |
| Wrapped von Mises | 0% | 0.5126 | 0.4278 | 0.5689 | 0.5061 | 0.3285 | **0.2965** |
| Wrapped von Mises | 75% | 0.5526 | 0.5586 | 0.5689 | 0.5076 | 0.3446 | **0.3399** |
| Wrapped von Mises | 93.75% | 0.5713 | 0.5690 | 0.5689 | 0.5144 | **0.3843** | 0.3947 |
| Wrapped von Mises | 98.44% | 0.5716 | 0.5715 | 0.5689 | 0.5465 | **0.4682** | 0.4688 |

At 1,024 predictors, Copula and KSG gave estimates within 0.002 nats of zero on all three dependent channels. Ridge copula had the lowest error on Student‑t and Clayton at this width. FlexCode and spline flow retained more of the periodic dependence than the other four methods, and both averaged about 0.103 nats at the widest setting, against a truth of 0.572. Spline flow had the lowest pooled RMSE across the three channels at all four widths, rising from 0.182 to 0.300 nats as padding increased. Screened estimates were effectively constant across widths and close to zero throughout.

### Fully independent control

All predictors are uninformative in these controls. Exact MI is zero at every width.

| Predictors | Copula | KSG | Screened | Ridge copula | FlexCode | Spline flow |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.0000 | 0.0041 | 0.0000 | 0.0008 | 0.0000 | 0.0001 |
| 64 | 0.0000 | 0.0013 | 0.0000 | 0.0026 | 0.0001 | 0.0001 |
| 256 | 0.0000 | 0.0011 | 0.0000 | 0.0093 | 0.0002 | 0.0002 |
| 1,024 | 0.0000 | 0.0002 | 0.0000 | 0.0351 | 0.0003 | 0.0006 |

Ridge copula's null estimates averaged −0.035 nats at 1,024 predictors. The paired sweep measures sensitivity to independent padding for three synthetic channels that share one informative score. The rankings summarize two replicates per condition.

## Reproduce the comparison

Run from the HighDimMI directory. The optional shared KSG backend uses the same strict Chebyshev counts as the SciPy backend and shares the distance search across the four outcomes at a given width.

```sh
python -m pip install -e ".[fast-benchmark]"
python -m highdimmi benchmark-noise --samples 20000 --active-features 16 --widths 16 64 256 1024 --repeats 2 --seed 57 --threads 8 --ksg-backend shared --methods copula ksg screened ridge-copula flexcode spline-flow > non-gaussian-noise.csv
```

The recorded run used four worker threads for widths through 256 and eight for 1,024. The seed fixes the draws and the column order across runs of individual widths.
