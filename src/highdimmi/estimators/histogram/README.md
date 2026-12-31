# Cartesian histogram MI

`histogram_mi(x, y, bins=2)` learns quantile cutpoints coordinate by coordinate, with two bins per coordinate by default. Within each block, a region label is the complete tuple of per-coordinate bin indices. The estimator computes the maximum-likelihood joint probabilities from the occupied pairs of labels and returns their discrete MI in nats. The analytical model assumes the local distribution in each block depends only on that block's region label.

The sparse counts avoid allocating the entire Cartesian grid. In high dimensions many rows become unique even with two bins, and the empirical MI can saturate at the scalar histogram entropy under independence. The partition-refinement consistency argument requires controlling the number of cells relative to sample size. Use `--method histogram` on the CLI.
