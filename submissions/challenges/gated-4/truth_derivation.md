# Ground-Truth MI: Gated Feature Selection

## Reduction to a known channel

Let $X \sim \mathcal{N}(0, I_{d_x})$ and $S = g(X)$, with $Y$ depending on $X$ only through $S$. By the chain rule,

$$I(X;Y) = I(X,S;Y) = I(S;Y) + I(X;Y \mid S) = I(S;Y),$$

because $S$ is a function of $X$ and $X - S - Y$ is a Markov chain. This holds for any measurable $g$.

## Sufficient statistic

Let $G \in \{0,1,2,3\}$ be given by the signs of two gate features and let $Z_0,\dots,Z_3$ be four other features. Set $S = Z_G$. $G$ is independent of $(Z_0,\dots,Z_3)$ and every $Z_j \sim \mathcal{N}(0,1)$, so $S \mid G \sim \mathcal{N}(0,1)$ for each $G$, and therefore $S \sim \mathcal{N}(0,1)$.

## Channel

$Y = \rho S + \sqrt{1-\rho^2}\,\varepsilon$ with $\varepsilon \sim \mathcal{N}(0,1)$ independent of $X$ and $\rho = 0.8$. Since $S \sim \mathcal{N}(0,1)$, $(S,Y)$ is bivariate normal and

$$I(X;Y) = -\tfrac{1}{2}\ln(1-\rho^2) \approx 0.5108256238 \text{ nats}.$$
