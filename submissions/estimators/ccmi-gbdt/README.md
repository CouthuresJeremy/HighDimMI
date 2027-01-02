# Classifier-Based Density-Ratio MI (`ccmi-gbdt`)

Literature baseline implementing Classifier-Based Mutual Information Estimation (Mukherjee, Asnani & Kannan, UAI 2019 / PMLR v115, 2020) with `HistGradientBoostingClassifier`.

## Method

1. **Cross-fitted rank normal scores.** Across 4 folds, `X` and `Y` are mapped to training-fold normal scores with linear CDF interpolation on held-out folds (and uniform tie-spreading for discrete `Y`).
2. **Balanced binary density-ratio classification.** On each training fold, `HistGradientBoostingClassifier` is trained with early stopping on log-loss to distinguish joint pairs $(X_i, Y_i)$ (label 1) from $2\times$ derangement-shuffled product pairs $(X_i, Y_{\pi(i)})$ (label 0, weighted $0.5$ so prior odds are 1:1).
3. **Held-out Donsker–Varadhan scoring.** Clipped held-out log-odds $\hat{f}(x, y) \in [-12, 12]$ are scored with the exact shift-invariant DV lower bound against $4\times$ held-out shuffled negatives, averaged across folds.
