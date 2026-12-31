# Kraskov–Stögbauer–Grassberger (KSG-1)

KSG-1 uses nearest-neighbor geometry to estimate the density ratio underlying MI. The implementation uses normal scores as coordinates, so it depends on feature order and can detect nonlinear dependence.

## Computation

1. Remove constant columns, then replace each retained value with $\Phi^{-1}((r_i-\tfrac12)/n)$ using its column rank $r_i$. A constant block gives zero MI. Each retained column must have distinct values when both blocks have informative columns.
2. Concatenate the transformed feature blocks. For each row $i$, find the distance $\epsilon_i$ to its $k$-th other row under Chebyshev distance, the maximum absolute difference over coordinates. The joint tree includes the query row, so the code uses the $(k+1)$-st result.
3. Reuse $\epsilon_i$ in each marginal block. Let $n_{Xi}$ and $n_{Yi}$ count **other** rows at distance strictly below $\epsilon_i$. The implementation uses the floating-point distance immediately below $\epsilon_i$ for the two tree queries. Reusing the joint scale makes the marginal and joint density terms comparable.
4. With $\psi$ the digamma function, return

   $$
   \widehat I=\psi(k)+\psi(n)
   -\frac1n\sum_{i=1}^{n}\bigl[\psi(n_{Xi}+1)+\psi(n_{Yi}+1)\bigr].
   $$

   The tree counts already include the query row, supplying each $+1$.

## Interpretation

The neighborhood scale adapts to local sample density. With many features and few observations, the radius can span a large region and estimates can have substantial error. Negative finite-sample values are kept so the benchmark can show their contribution to bias and error. The paper describes how sharing the joint neighborhood scale reduces the mismatch between marginal and joint estimates. [Kraskov, Stögbauer, and Grassberger, estimator I](https://arxiv.org/html/cond-mat/0305641#S2.SS2)

## Usage

`ksg_mi(x, y, k=3, workers=1)` returns nats and requires an integer $1\le k<n$. The CLI method is `ksg`, with optional `--k`.
