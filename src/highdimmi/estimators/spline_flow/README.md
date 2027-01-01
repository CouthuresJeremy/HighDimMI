# Conditional cubic spline flow for a scalar outcome

The flow maps the outcome's marginal rank $u$ to a uniform base through a conditional increasing cubic spline. Its derivative, the conditional density of $u$, is a convex mixture of normalized quadratic B-spline basis functions and a small uniform component. Let $B_j$ denote the basis functions, $a_j=\int_0^1B_j(t)\,dt$, and $w_j(x)$ their softmax weights. The conditional transformation is

$$
T_x(u)=\epsilon u+(1-\epsilon)\sum_j w_j(x)
        \frac{\int_0^u B_j(t)\,dt}{a_j}.
$$

`T` maps the endpoints to zero and one and has a strictly positive derivative, so the change-of-variables log likelihood is $\log T'_x(u)$. This uses integrated B-splines with a uniform base. [B-spline normalizing flows](https://arxiv.org/abs/2304.04555)

Each outer training fold uses the [same discovery representation as FlexCode](../flexcode/README.md), with dense ridge projections and screened raw and folded normal scores. A separate fitting partition estimates the weight logits as regularized linear functions of the standardized context and its squares. L-BFGS minimizes the exact scalar negative log likelihood with its analytic gradient. Another partition calibrates a mixture with uniform density. Evaluation averages the resulting log density on the untouched test folds.

The rank CDF is learned on the outer training rows. Dependence that the compact conditioning representation discards cannot contribute to the estimate. Use `spline_flow_mi(x, y, seed=0, folds=3)` or `estimate --method spline-flow`.

The outcome must be continuous. Repeated values raise `ValueError`: their ranks are not uniform, so the fitted density would gain log score from the positions of the ties and report information even under independence. A constant outcome returns zero.
