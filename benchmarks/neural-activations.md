# Proposed analytic neural activation and mixed-type MI challenges

These **unranked** vector–scalar challenges target mutual information between
post-activation neuron vectors and an external feature (continuous, nominal
categorical, or mixed). All references are population MI in nats, either
closed form or one-dimensional high-accuracy quadrature. They are not scores
of any fitted estimator and do not change the existing leaderboard.

The existing suites cover dense/sparse signals, multi-index dependence and
some anisotropic full-rank distributions. They do not generally cover atoms
from ReLU, information in activation masks, or distributions supported on
lower-dimensional activation regions. A tied-value-rejecting continuous
estimator (e.g. the current KSG implementation) is not applicable to many of
these cases. Adding arbitrary jitter, binning a continuous outcome, or
interpreting nominal category codes as ordinal ranks is not a valid general
fix. A continuous or categorical estimator may require different statistical
assumptions even though the array API is identical.

## Cases and targets

All independently sampled rows use a fixed seed; informative coordinates are
permuted and nuisance coordinates are generated independently unless stated
otherwise. The proposed full-scale design uses N=20,000, d_x=1,024 and d_y=1.
The generators also support other widths and sample sizes (at least two
neurons for paired and multilayer encodings). Optional metadata fields `x_kind` and `y_kind` record the marginal
types and are exported in the public challenge JSON. Mixed denotes a distribution with atoms and a continuous component;
the low-rank multilayer case additionally has singular joint geometry.

| Case | X | Y | True MI (nats) |
| --- | --- | --- | ---: |
| `relu-gaussian` | ReLU (50% zero) | Gaussian | 0.2625204143 |
| `relu-sparse` | ReLU (90% zero) | Gaussian | 0.1033264726 |
| `relu-rare` | ReLU (99% zero) | Gaussian | 0.0192034392 |
| `relu-high-mi` | ReLU (50% zero) | Strong Gaussian channel | 0.8164450472 |
| `relu-null` | ReLU (50% zero) | Independent Gaussian | 0 |
| `clipped-gaussian` | Hard tanh | Gaussian | 0.3090963957 |
| `clipped-feature` | Softplus | Clipped Gaussian | 0.3090963957 |
| `relu-paired` | Paired signed ReLU + nuisance | Gaussian | 0.3366722766 |
| `relu-magnitude-only` | Zero-inflated lognormal | Gaussian | 0.0841680692 |
| `relu-mask-continuous` | ReLU | Continuous, two intervals | 0.4946319372 |
| `relu-mask-mixed` | ReLU | Zero-inflated lognormal | 0.4946319372 |
| `relu-mask-categorical` | ReLU | Binary nominal class | 0.4946319372 |
| `relu-mask-categorical-null` | ReLU | Independent binary class | 0 |
| `activation-invariance` | Softplus / leaky-ReLU compositions | Gaussian | 0.3366722766 |
| `multilayer-low-rank` | Two ReLU layers, latent dimension ≤4 | Gaussian | 0.3366722766 |
| `continuous-categorical` | Softplus | Four nominal classes | 0.7987934300 |
| `binary-activation-gaussian` | Binary threshold neurons | Gaussian | 0.1883685520 |

## Reference derivations

### Censored Gaussian channel

Let S and E be independent standard normals, and set
$Y=\rho S+\sqrt{1-\rho^2}E$, $A=\max(S-b,0)$.
Write $\phi,\Phi$ for the standard normal density and CDF, $p=\Phi(b)$,
$\sigma=\sqrt{1-\rho^2}$ and $q(y)=\Phi((b-\rho y)/\sigma)$.
The conditional atom probability is $P(A=0|Y=y)=q(y)$.

The population MI is a KL divergence between the joint and product marginal
measures, including the point mass at zero as well as the continuous part.
The atom contributes

$$
J(b,\rho)=\int_{-\infty}^{\infty}\phi(y)q(y)\log\frac{q(y)}{p}\,dy.
$$

On the active region, A identifies S precisely. The KL divergence between
$Y|S=s$ and the marginal $Y$ is

$$
D(s)=\frac12[-\log(1-\rho^2)+\rho^2(s^2-1)].
$$

Integrating $\phi(s)D(s)$ over $s>b$, and using
$\int_b^\infty (s^2-1)\phi(s)ds=b\phi(b)$, yields

$$
\boxed{I(A;Y)=J(b,\rho)
-\tfrac12(1-\Phi(b))\log(1-\rho^2)
+\tfrac12\rho^2 b\phi(b).}
$$

The reference implementation uses log-CDF evaluation and adaptive quadrature
with absolute and relative tolerances 2e-13. For $b=0$ the continuous part
equals half the original Gaussian-channel MI. Independent nuisance
activations carry no additional MI. The thresholds are inverse Gaussian
CDFs at zero fractions 0.50, 0.90 and 0.99; the two correlations are 0.7 and
0.95, with an independent control at 0. The binary threshold
challenge replaces $A$ by $B=1\{S>0\}$. By reflection symmetry both atoms
contribute equally, giving $I(B;Y)=2J(0,\rho)$, again unchanged by independent
binary nuisance neurons.

The corresponding population truths decrease as the zero fraction increases
at fixed correlation, by the data processing inequality: the more censored
activation is a deterministic function of the less censored one.

### Two-sided clipping (hard tanh)

Let $A=\operatorname{clip}(S,-c,c)$ with $c=1$. Both tails now yield
point masses. The lower tail contributes $J(-c,\rho)$ and the upper tail
has the same contribution under joint reflection. Integrating the Gaussian
conditional KL over the interior, and using
$\int_{-c}^c(s^2-1)\phi(s)ds=-2c\phi(c)$, gives

$$I(A;Y)=2J(-c,\rho)-\tfrac12(2\Phi(c)-1)\log(1-\rho^2)
-\rho^2c\phi(c).$$

In the reverse-type `clipped-feature` case, the continuous vector is an
invertible softplus of the Gaussian predictors and the Gaussian channel
output T is clipped. Because the standard correlated pair (S,T) is
exchangeable, $I(S;\operatorname{clip}(T,-c,c))$ is exactly the same as
$I(\operatorname{clip}(S,-c,c);T)$. The two cases have the same truth but
different heterogeneous block types.

### Recoverable signal and intrinsic dimension

For `relu-paired`, $A_+=\max(S,0)$ and $A_-=\max(-S,0)$;
$S=A_+-A_-$, so joint MI is the original Gaussian-channel truth
$-\tfrac12\log(1-\rho^2)$ even though neither neuron is invertible alone.

For `multilayer-low-rank`, draw $L\sim N(0,I_r)$ with
$r=\min(4,\lfloor d_x/2\rfloor)$ and generate Y from the first latent
coordinate L1 via the same Gaussian channel. The first hidden layer
$H=(\operatorname{ReLU}(L),\operatorname{ReLU}(-L))$ retains L. Let Q be
a seeded $\lfloor d_x/2\rfloor\times r$ frame with orthonormal columns.
A linear second layer takes signed differences of H to produce preactivations
$QL$ and $-QL$; ReLU then yields the two signed blocks. Their difference
recovers QL, and $Q^TQL=L$. An odd extra neuron is a deterministic
function of L and adds no information. Thus $I(A;Y)=I(L;Y)=I(L_1;Y)$.
The nonlinear representation lives on the image of an r-dimensional
latent variable (not necessarily an r-dimensional linear subspace).
The known weights are never exposed to estimators.

For `activation-invariance`, draw independent Gaussian coordinates Z,
take the dense Gaussian score $S=\sum_j Z_j/\sqrt{d_x}$ and observe
softplus on odd-indexed (zero-based) coordinates and softplus composed
with leaky ReLU (slope 0.1) on even-indexed coordinates. These maps are
componentwise bijections onto their ranges in exact arithmetic. Z and S
are recoverable from A, hence the Gaussian-channel MI is unchanged.
Numerical ties or saturation from finite precision are not part of this
ideal population reference.

### Mask-only information

Take a fair bit $B=1\{S>0\}$ and $A=\operatorname{ReLU}(S)$.
Generate $C=B\oplus F$ with independent $F\sim\operatorname{Bernoulli}(q)$.
Y is either the nominal code of C, $(C+U)/2$ for independent uniform U,
or $C\exp(G)$ for independent standard Gaussian G. In all three cases
C is recoverable from Y, B is recoverable from A, and the magnitude of
A carries no additional information about Y given B. The independent
output innovation also adds no dependence. By the chain rule,

$$I(A;Y)=I(B;C)=\ln 2+q\ln q+(1-q)\ln(1-q).$$

At q=0.05 this is 0.4946319372 nats; at q=0.5 it is exactly zero.
The three variants test continuous, mixed and nominal categorical output
with the same population information, while retaining their genuinely different marginal distribution types.

### Magnitude-only information

Let an independent gate $M\sim\operatorname{Bernoulli}(0.25)$ censor a
standard normal S through $A=M\exp(S)$, with the usual Gaussian Y given S.
The mask M is a function of A (zero iff inactive) but independent of Y.
Given M=0, A is constant; given M=1 it recovers S. The chain rule gives

$$I(A;Y)=I(M;Y)+I(A;Y|M)=0+0.25 I(S;Y).$$

Nuisance neurons use independent identically distributed gates and scores.

### Continuous activations with nominal categorical outcomes

Let Z be independent standard normal coordinates and observe the invertible
softplus of each. The first latent's Gaussian quartiles define a uniform
four-class variable B. With probability 0.85 send B unchanged, otherwise
send one of the other three classes uniformly. The output C is uniform on
four labels; numeric codes are a bijective nominal relabeling, not an
ordinal feature. The conditional law depends only on the recoverable B, so

$$
I(A;Y)=I(B;C)=\ln 4+0.85\ln(0.85)+0.15\ln(0.15/3).
$$

## Reproduce / use

Install the repository as usual (`pip install -e .`), then run

```python
from highdimmi.activation_benchmarks import generate_activation_case

x, y, true_mi_nats = generate_activation_case(
    "relu-gaussian", n_samples=20_000, d_x=1024, d_y=1, seed=41
)
# Give only x, y and a seed to the estimator, never the truth or case name.
```

All cases are also discoverable through the normal submission folders, each
with metadata, a deterministic generator and an individual truth derivation.
For example:

```sh
python scripts/verify_submission.py submissions/challenges/relu-gaussian --kind challenge
python -m unittest discover -s tests -p 'test_activation_benchmarks.py'
python scripts/build_site_data.py --check
```

## Evaluation and scope

Before ranking these cases, collect signed estimates, bias, RMSE, null RMSE,
runtime and unsupported/failure status at multiple sample sizes and seeds,
including widths 16, 256 and 1,024. Consider relative error only for strictly
positive truth; the 99%-zero case particularly requires reporting absolute
error and null calibration. Useful paired tests include permuting Y,
duplicating neurons, bijective marginal transforms, nominal label relabeling
and the matched censoring sweep. Never clip signed estimates or silently
drop unsupported cases when computing a score.

Declare per-estimator support for continuous, discrete and mixed blocks
before designing a separate activation/mixed-type ranking. Mixed-distribution
estimators, classifiers with held-out probabilistic scores for categorical
Y, and singular-support-aware approaches are promising; the PR does not
introduce or evaluate those estimators, change the existing CLI's single
kind argument, or claim that all existing estimators accept these data.
The ordinary estimator contract remains unchanged.

These are deliberately controlled synthetic challenges, not activations of a
trained model. Real model data and truly infinite-MI deterministic continuous
feature relationships should be separately reported: the existing finite
truth and finite signed-estimate contract is not suitable for ranking infinite
MI. No arbitrary jitter is used to turn exact atoms into continuous data.
