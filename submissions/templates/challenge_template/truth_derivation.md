# Ground-Truth MI Derivation (Template)

Let $X \sim \mathcal{N}(0, I_{d_x})$ and $S = \frac{1}{\sqrt{d_x}}\sum_{j=1}^{d_x} X_j \sim \mathcal{N}(0, 1)$.
With $Y = \rho S + \sqrt{1-\rho^2}\varepsilon$ and $\varepsilon \perp X$, the pair $(S, Y)$ is bivariate normal with correlation $\rho = 0.7$, giving:

$$I(X; Y) = I(S; Y) = -\frac{1}{2}\ln(1 - \rho^2) \approx 0.3366722766\text{ nats}.$$

Because $x \mapsto \sinh(0.4 x)$ is strictly increasing and invertible coordinate-wise, $I(\tilde{X}; Y) = I(X; Y)$ exactly.
