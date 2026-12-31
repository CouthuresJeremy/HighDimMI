# Ground-Truth MI: Hidden Radius

## Reduction to a known channel

Let $X \sim \mathcal{N}(0, I_{d_x})$ and $S = g(X)$, with $Y$ depending on $X$ only through $S$. By the chain rule,

$$I(X;Y) = I(X,S;Y) = I(S;Y) + I(X;Y \mid S) = I(S;Y),$$

because $S$ is a function of $X$ and $X - S - Y$ is a Markov chain. This holds for any measurable $g$.

## Sufficient statistic

Let $Q$ be a random orthonormal $d_x \times 8$ frame, independent of the rows. Then $Q^\top X \sim \mathcal{N}(0, I_8)$ and $R^2 = \lVert Q^\top X\rVert^2 \sim \chi^2_8$. By the probability integral transform, $S = \Phi^{-1}(F_{\chi^2_8}(R^2)) \sim \mathcal{N}(0,1)$. The code clips the uniform value to $[10^{-15}, 1-10^{-15}]$ to keep $S$ finite, which affects a row with probability of about $2\times10^{-15}$.

## Channel

$Y = \rho S + \sqrt{1-\rho^2}\,\varepsilon$ with $\varepsilon \sim \mathcal{N}(0,1)$ independent of $X$ and $\rho = 0.8$. Since $S \sim \mathcal{N}(0,1)$, $(S,Y)$ is bivariate normal and

$$I(X;Y) = -\tfrac{1}{2}\ln(1-\rho^2) \approx 0.5108256238 \text{ nats}.$$
