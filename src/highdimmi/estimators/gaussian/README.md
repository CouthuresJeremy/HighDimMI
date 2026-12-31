# Multivariate Gaussian MI

`gaussian_mi(x, y, ridge=0.001)` fits a joint Gaussian to the observed continuous values. It removes constant columns, standardizes each remaining coordinate, and adds a relative ridge to the covariance diagonal. After Cholesky whitening of the two marginal blocks, the singular values of the cross-block matrix are the fitted canonical correlations $\rho_i$.

$$I=-\tfrac12\sum_i\log(1-\rho_i^2).$$

This is the exact MI of the fitted Gaussian and accepts multivariate inputs on either side. The fitted covariance can assign positive MI under finite-sample independence, especially when predictor count approaches sample count. Dependence with zero population cross-covariance is invisible to the Gaussian model. Use `--method gaussian` on the CLI.
