# Mutual Information Neural Estimation

`mine_mi(x, y, epochs=16, batch_size=256, hidden=32, seed=0)` trains a one-hidden-layer critic to maximize the Donsker–Varadhan objective. It uses standardized coordinates and a small set of selected squared features. Joint minibatches use the original pairs, and product minibatches shuffle the second block. A NumPy Adam optimizer updates the critic using the joint average and log-sum-exp of its shuffled scores.

The returned estimate evaluates the trained critic on held-out joint and shuffled pairs, with four permutations to average the product contribution. The population objective for a fixed critic lower-bounds MI. Its finite-sample evaluation can fall below zero or exceed the population MI. Use `--method mine` on the CLI. [MINE paper](https://proceedings.mlr.press/v80/belghazi18a.html)
