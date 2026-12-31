# Gaussian mixture MI

`gaussian_mixture_mi(x, y, components=4, draws=2048, max_iter=150, seed=0)` fits a joint Gaussian mixture by EM to standardized continuous observations. It uses full component covariances up to 12 combined dimensions and diagonal component covariances above that width. In the diagonal case, component membership can still couple the variable blocks. Both model marginals are obtained by taking the corresponding sub-block of every mixture component while retaining its weight.

The MI estimate averages the joint minus marginal log densities on draws from the fitted mixture, with log-sum-exp evaluation. This numerical integral includes sampling error in addition to the fitting error. The diagonal wide configuration limits within-component dependence. Use `--method gaussian-mixture` on the CLI.
