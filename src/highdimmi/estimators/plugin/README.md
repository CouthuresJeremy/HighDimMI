# Discrete plug-in mutual information

The plug-in method substitutes observed frequencies into the discrete MI formula. It accepts both categorical labels and ordinal levels.

## Computation

1. Treat the full row from each feature block as one state. If $X$ has two feature columns, for example, $(1,2)$ and $(2,1)$ are distinct states. Count $N_x$ and $N_y$ for the marginal states and $N_{xy}$ for each paired state.
2. With $n$ paired observations, use $N_x/n$, $N_y/n$, and $N_{xy}/n$ as the corresponding probabilities. Substitute these into the log ratio of joint probability to the product of the marginals.

   $$
   \widehat I
   =\sum_{x,y:\,N_{xy}>0}\frac{N_{xy}}n
   \log\!\left(\frac{N_{xy}n}{N_xN_y}\right).
   $$

3. Sum over observed joint states and floor the result at zero. Keeping only observed cells lets the implementation use sparse counts instead of a dense contingency table.

If paired rows are $(A,0),(A,0),(B,1),(B,1)$, each joint probability is $1/2$ and each product of marginals is $1/4$. The estimate is $\log 2$ nats.

## Interpretation

One-to-one relabeling preserves the counts, so the method treats ordered levels as states and gives identical MI after relabeling. Many rare joint states can produce strong upward finite-sample bias, especially when whole-row states make the support large. The [direct Shannon computation](../shannon/README.md) provides the entropy-identity cross-check of the same empirical distribution. [Discrete MI formulation](https://arxiv.org/html/cond-mat/0305641#S1)

## Usage

`discrete_mi(x, y)` accepts paired discrete vectors or arrays and returns nats. The CLI method is `plugin`. For `--kind discrete-ordinal`, represent the levels with numeric codes.
