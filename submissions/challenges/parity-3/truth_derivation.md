# Ground-Truth MI: Three-Feature Parity

## Reduction to a known channel

Let $X \sim \mathcal{N}(0, I_{d_x})$ and $S = g(X)$, with $Y$ depending on $X$ only through $S$. By the chain rule,

$$I(X;Y) = I(X,S;Y) = I(S;Y) + I(X;Y \mid S) = I(S;Y),$$

because $S$ is a function of $X$ and $X - S - Y$ is a Markov chain. This holds for any measurable $g$.

## Sufficient statistic

$S = B = \mathbf{1}\{X_a X_b X_c > 0\}$ for three distinct random columns. The signs are independent and fair, so $B$ is fair. Given any two of the features the third sign is still fair, so every pair of features is independent of $Y$.

## Channel

$B$ is a fair bit. It is flipped with probability $q = 0.05$ to give $B'$, and $Y = (B' + U)/2$ with $U \sim \mathrm{Uniform}(0,1)$ independent. $B'$ is a function of $Y$, and $U$ carries no information about $X$, so $I(X;Y) = I(B;B')$. The output bit is also fair, which gives

$$I(X;Y) = \ln 2 + q\ln q + (1-q)\ln(1-q) \approx 0.4946319 \text{ nats}.$$
