# Direct Shannon entropy computation

This approach computes the three Shannon entropies of the empirical distribution. It also gives the formula used to define ground truth when the full population joint probability table is known.

## Computation

1. Count the marginal row states and the paired row states. For any one of these three state spaces, estimate the probability of an observed state $s$ as $\hat p(s)=N_s/n$.
2. Compute the entropy of each distribution with natural logarithms. A state of zero probability contributes zero.

   $$
   H(p)=-\sum_{s:p(s)>0} p(s)\log p(s).
   $$

3. Add the marginal entropies and subtract the joint entropy. The implementation sums each entropy with `math.fsum` and floors the final result at zero.

   $$
   \widehat I=H(\hat p_X)+H(\hat p_Y)-H(\hat p_{XY}).
   $$

Expanding the sum gives $\sum_{x,y}\hat p_{XY}(x,y)\log(\hat p_{XY}(x,y)/(\hat p_X(x)\hat p_Y(y)))$, so the output agrees with [discrete plug-in MI](../plugin/README.md) to rounding. [Shannon’s entropy formulation](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf)

## Sample estimate and population ground truth

In the benchmark, the transition matrix specifies the conditional probabilities and the input probabilities are uniform. Multiplying each transition row by $1/3$ gives the population joint table. Applying the entropy identity to this table yields ground truth. Applying it to the sampled counts yields the estimator, which shares the sparse-state sampling bias of the plug-in formula.

## Usage

`shannon_mi(x, y)` accepts paired discrete vectors or arrays and returns nats. The CLI method is `shannon`. For `--kind discrete-ordinal`, represent the levels with numeric codes.
