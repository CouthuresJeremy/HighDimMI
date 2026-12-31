# Shrinkage Gaussian copula

The Gaussian-copula estimator measures dependence between two blocks of continuous ordered features by fitting a multivariate Gaussian model to their marginal ranks.

## Computation

1. Remove constant columns. If either block is then empty, return zero. Within each remaining column, assign observation $i$ its rank $r_i$ among the $n$ paired observations, using average ranks for ties. Convert ranks to normal scores $z_i=\Phi^{-1}((r_i-\tfrac12)/n)$, where $\Phi$ is the standard normal CDF. This makes the calculation depend on order within each column.
2. Concatenate the score blocks and fit one Ledoit–Wolf covariance estimate. With $S$ the empirical joint covariance, $p$ the total number of retained columns, and $\lambda$ the fitted shrinkage weight, the estimator combines $(1-\lambda)S$ with $\lambda\operatorname{tr}(S)I_p/p$. The implementation adds a small diagonal ridge when $\lambda<10^{-8}$.
3. Extract the two marginal blocks $C_X,C_Y$ from the resulting joint covariance $C$. In the Gaussian entropy identity, the terms proportional to dimension cancel, giving

   $$
   \widehat I=\tfrac12\bigl(\log\det C_X+\log\det C_Y-\log\det C\bigr).
   $$

   The code evaluates each log determinant as twice the sum of the logs of the Cholesky diagonal and floors the result at zero.

## Interpretation

The covariance fit uses all retained features and remains numerically usable when the total feature count exceeds the number of rows. Shrinkage can attenuate genuine correlations along with sampling noise. The fitted Gaussian copula describes correlation among normal scores, so a dependence such as the magnitude channel can carry positive MI even when the population score correlation is zero. [Ince et al. on Gaussian-copula MI](https://onlinelibrary.wiley.com/doi/full/10.1002/hbm.23471) · [Ledoit and Wolf on covariance shrinkage](https://perso.ens-lyon.fr/patrick.flandrin/LedoitWolf_JMA2004.pdf)

## Usage

`gaussian_copula_mi(x, y)` accepts finite real vectors or paired row-by-feature arrays and returns nats. The CLI method is `copula`.
