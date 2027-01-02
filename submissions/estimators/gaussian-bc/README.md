# Bias-Corrected Multivariate Gaussian (`gaussian-bc`)

Literature baseline implementing exact Bartlett–Wishart finite-sample bias correction for multivariate Gaussian mutual information (Cai, Liang & Zhou, *Journal of Multivariate Analysis*, 2015, [doi:10.1016/j.jmva.2015.02.003](https://doi.org/10.1016/j.jmva.2015.02.003)).

## Method

For centered blocks $X \in \mathbb{R}^{n \times d_x}$ and $Y \in \mathbb{R}^{n \times d_y}$ with numerical ranks $r_x, r_y$ satisfying $r_x + r_y < n - 2$, the plug-in Gaussian MLE is

$$\widehat{I}_{\text{MLE}} = -\frac{1}{2}\sum_{i=1}^{\min(r_x, r_y)} \log(1 - \hat{\rho}_i^2),$$

whose finite-sample expectation bias under joint normality is exactly

$$\Delta(n, r_x, r_y) = \frac{1}{2}\sum_{j=1}^{r_y}\left[\psi\!\left(\frac{n - j}{2}\right) - \psi\!\left(\frac{n - r_x - j}{2}\right)\right].$$

Subtracting $\Delta(n, r_x, r_y)$ analytically removes the `~0.0263` nat scalar null bias and `~0.4214` nat vector–vector ($d_y = 16$) null bias seen in raw `gaussian` at $n = 20{,}000, d_x = 1{,}024$. When $r_x + r_y \ge n - 2$, the estimator falls back to 4-fold cross-fitted ridge-CCA Gaussian MI.
