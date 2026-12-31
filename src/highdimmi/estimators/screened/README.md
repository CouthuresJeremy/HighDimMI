# Cross-fitted screened copula

Screened copula estimates the dependence recoverable from a strong feature pair across two continuous blocks. Screening reduces the number of nuisance coordinates in the fitted model, and held-out scoring separates pair selection from evaluation.

## Candidate features and folds

After dropping constant columns, randomly partition the paired rows into $\min(4,\lfloor n/4\rfloor)$ folds with the supplied seed. For each fold, all remaining rows form its training set.

1. On the training set, turn each retained feature into normal scores from its ranks, using average ranks for ties. Also rank the absolute values of those normal scores and transform the result into normal scores. These folded ranks describe distance from the middle of the feature order and can reveal the magnitude channel in the benchmark.
2. Center and scale both candidates from each column to unit variance when possible. Compute the cross-block correlation matrix and choose the pair with the largest absolute training correlation. If the two block orders give different winners at an exact tie, evaluate both winners and average their scores.
3. Use the signed training correlation $\rho$ as the Gaussian fit. Clip its magnitude to $1-1/n_{\mathrm{train}}$ to keep the fitted variance positive. For the selected candidates, compute and standardize the corresponding normal or folded scores independently on the held-out rows. A fold whose selected feature is constant on either side gets a zero score.

## Held-out likelihood score

For standardized held-out scores $a,b$, compare the fitted bivariate Gaussian density to two independent standard normals. Averaging the log density ratio and writing $r_{\mathrm{val}}=\operatorname{mean}(ab)$ gives

$$
s=-\tfrac12\log(1-\rho^2)
+\frac{\rho(r_{\mathrm{val}}-\rho)}{1-\rho^2}.
$$

The result is the fold-size-weighted mean of these scores, floored at zero. In particular, a strong training correlation can score poorly if it does not reproduce on held-out rows. If either original feature block contains only constants, the estimator returns zero.

## Interpretation

The approach works best when a single pair carries much of the dependence, including some magnitude-based patterns. It can miss signal distributed across many pairs or visible only through feature interactions. Different folds can select different pairs, and the final finite-sample score has sampling error. [Marginal screening background](https://arxiv.org/abs/0912.2695) · [MI bounds from fitted densities](https://proceedings.mlr.press/v97/poole19a.html)

## Usage

`screened_copula_mi(x, y, seed=0)` returns nats and requires at least eight paired rows. The CLI method is `screened`, with optional `--seed` for the fold assignment.
