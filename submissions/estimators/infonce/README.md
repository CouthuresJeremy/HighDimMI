# Cross-Fitted Regularized InfoNCE / CPC (`infonce`)

Literature baseline implementing the multi-sample contrastive mutual information lower bound (van den Oord et al., 2018; Poole et al., ICML 2019) in pure NumPy/SciPy.

## Method

1. **Cross-fitted rank normal scores.** Across 4 folds, coordinates are mapped to normal scores on training folds and linearly interpolated on held-out folds (with uniform tie-spreading for discrete $Y$).
2. **Separable residual-MLP critic.** Encoders $u_\theta(x), v_\phi(y) \in \mathbb{R}^{32}$ combine a 64-unit `tanh` hidden layer with a linear skip connection, scoring all $B \times B$ pairs in a minibatch via $S = u_\theta(X) v_\phi(Y)^\top / \sqrt{32}$.
3. **Regularization & early stopping.** Trained with AdamW, cosine LR decay, gradient clipping, and L2 weight decay on 85% of each training fold, checkpointing the best symmetric InfoNCE score on the remaining 15% validation split (including the zero-output initialization so independent data stops cleanly near zero).
4. **Held-out lower bound.** Scored on held-out folds with minibatch size $B_{\text{eval}} = 512$ ($\log B_{\text{eval}} \approx 6.24$ nats ceiling), averaged across 4 evaluation shuffles per fold.
