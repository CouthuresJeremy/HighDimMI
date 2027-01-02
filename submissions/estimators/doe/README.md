# Difference of Entropies (`doe`)

Literature baseline implementing the Difference of Entropies (DoE) mutual information estimator (McAllester & Stratos, AISTATS 2020) in pure NumPy/SciPy.

## Method

1. **Cross-fitted rank normal scores & whitening.** Across 4 folds, `X` and `Y` are mapped to training-fold normal scores with linear CDF interpolation on held-out folds (and uniform tie-spreading for discrete `Y`). `Y` is whitened by the training-fold Cholesky factor so the marginal Gaussian reference is $\mathcal{N}(0, I_{d_y})$.
2. **Heteroscedastic residual-MLP conditional model.** A 64-unit `tanh` MLP with a linear skip predicts conditional mean $\mu_\theta(X)$ and bounded log-scale $\log \sigma_\theta(X) \in (-4, 4)$, trained by exact Gaussian NLL with AdamW, L2 weight decay, and inner-validation early stopping (starting from the exact zero-gain marginal baseline).
3. **Held-out entropy difference.** Returns the 4-fold average of $\mathbb{E}_{\text{te}}[\log q_\theta(\tilde{Y} \mid X) - \log \mathcal{N}(\tilde{Y}; 0, I_{d_y})]$.
