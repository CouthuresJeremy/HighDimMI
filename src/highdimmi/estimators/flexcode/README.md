# Rank-based FlexCode for a scalar outcome

FlexCode estimates a conditional density by regressing the coefficients of an orthogonal series on the input. This implementation uses a cosine basis on $u=F_Y(y)$, which is uniform for a continuous outcome when the marginal CDF is known. Each outer training fold estimates the rank transforms of the input and outcome separately. [Izbicki and Lee, FlexCode](https://arxiv.org/abs/1704.08095)

The training fold separates three jobs.

1. **Discovery** fits ridge projections from all normal-score predictors and a few screened absolute normal-score columns to six outcome-basis targets. It also screens individual raw and absolute scores. The projections can pool signal distributed across the original features. The screened absolute scores can capture effects related to the distance from a feature's median rank.
2. **Density fitting** regresses eight cosine coefficients on the standardized discovery features and their squares. The constant term is one. The fitted density is clipped to nonnegative values, normalized on a 129-point grid, and mixed with a small uniform density to keep its log score finite.
3. **Calibration** selects how much of the fitted density to mix with the uniform marginal by maximizing the log score on separate training rows. The final estimate averages the log score of this mixture on the untouched outer test folds.

The empirical CDF estimates the ordering instead of using the original measurement scale. The discovery representation and finite cosine expansion limit which dependencies the model can represent. Held-out scoring measures the improvement from that fitted representation and density. Use `flexcode_mi(x, y, seed=0, folds=3)` or `estimate --method flexcode`.

The outcome must be continuous. Repeated values raise `ValueError`: their ranks are not uniform, so the fitted density would gain log score from the positions of the ties and report information even under independence. A constant outcome returns zero.
