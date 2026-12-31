# Ground-Truth MI: Folded Composition Tree

## Reduction to a known channel

Let $X \sim \mathcal{N}(0, I_{d_x})$ and $S = g(X)$, with $Y$ depending on $X$ only through $S$. By the chain rule,

$$I(X;Y) = I(X,S;Y) = I(S;Y) + I(X;Y \mid S) = I(S;Y),$$

because $S$ is a function of $X$ and $X - S - Y$ is a Markov chain. This holds for any measurable $g$.

## Sufficient statistic

Let $\psi(z) = \Phi^{-1}(2\Phi(|z|) - 1)$. If $Z \sim \mathcal{N}(0,1)$ then $2\Phi(|Z|)-1$ is uniform, so $\psi(Z) \sim \mathcal{N}(0,1)$. With four distinct random columns set $L = \psi((X_a+X_b)/\sqrt2)$, $R = \psi((X_c+X_d)/\sqrt2)$ and $S = \psi((L+R)/\sqrt2)$. $L$ and $R$ are independent standard normals because they use disjoint features, so $(L+R)/\sqrt2$ and $S$ are standard normal. The code evaluates the equivalent form $-\Phi^{-1}(2\Phi(-|z|))$ for tail accuracy.

## Channel

$Y = \rho S + \sqrt{1-\rho^2}\,\varepsilon$ with $\varepsilon \sim \mathcal{N}(0,1)$ independent of $X$ and $\rho = 0.8$. Since $S \sim \mathcal{N}(0,1)$, $(S,Y)$ is bivariate normal and

$$I(X;Y) = -\tfrac{1}{2}\ln(1-\rho^2) \approx 0.5108256238 \text{ nats}.$$
