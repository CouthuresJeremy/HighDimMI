# Partitioned Gaussian flows

`partitioned_flow_mi(x, y, regions=6, seed=0)` uses the same interval selection, weight fit, and local correlation regularization as the [partitioned copula](../partitioned_copula/README.md). The regional flow sends a bounded interval to the real line by a logit ratio of distances to its endpoints. At an outer interval it uses the appropriate signed log distance. It then applies an affine normalization and a selected invertible asinh tail map. Every region's map is fitted on that block's pooled observations, independently of the partner region label.

The resulting regional Gaussian model has the same exact label-plus-local MI formula. The estimator returns MI for a model whose cross-block dependence lies on the two partition axes. Sampling full-dimensional observations would also require local density models for the remaining coordinates. Use `--method partitioned-flow` on the CLI.
