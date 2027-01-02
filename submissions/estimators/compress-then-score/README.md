# Compress-then-Score (`compress-then-score`)

Jeremy Couthures and Anthony Couthures. AI-assisted: the method, code and text were
developed with an AI coding assistant.

Estimates the mutual information `I(X; Y)` when `X` has many columns.

1. **Compress.** Learn a few numbers `T(X)` that keep as much as possible of
   what `X` says about `Y`.
2. **Score.** On rows that were *not* used to learn `T`, measure how much better
   `Y` is predicted when `T(X)` is known than when it is not. That average gain
   in log-likelihood, in nats, is the estimate.

```python
from estimator import estimate_mi
estimate_mi(x, y, seed=0)                       # x: (n, d), y: (n,) or (n, k)
estimate_mi(x, y, cfg={"n_jobs": 4})            # limit the number of cores
```

## The name

Versions 1.x were called *Cross-Fitted Sufficient Summary*. Both halves are
statistics jargon for the two steps above:

| old term | meaning |
|---|---|
| sufficient summary | `T(X)`: a compression that loses nothing relevant to `Y` |
| cross-fitted | learned on some rows, scored on others, rotating over four quarters of the data |

## Why the score can be trusted

Compressing can only lose information, so `I(T; Y) <= I(X; Y)`. For any
predictive density `q`, the gain `E[log q(Y|T) - log p(Y)]` is at most `I(T; Y)`.
Scoring on unseen rows keeps both statements honest: a compression or a model
that has latched on to noise gains nothing there.

The gain on unseen rows is the whole estimate, so it is a lower bound in
expectation. A single estimate can still exceed the true value by sampling error.

The gain on the training rows is not used. Version 2.0 averaged the two when the
held-out gain was significant, because one is a little low and the other a little
high. That lowers the error on this benchmark (see Results), but it can report
information that is not there: in a check on 144 mostly weak synthetic signals it
gave 0.144 nats where the truth was 0.110, against 0.040 on unseen rows alone.

## How `T` is found

| step | looks for | how |
|---|---|---|
| order 1 | directions and single columns | ridge CCA against a basis of functions of `Y`; forward screening; signed sums of the best 4 to 256 columns |
| order 2 | pairs and quadratic subspaces | eigenvectors and large entries of `E[psi(Y) z z']` |
| order 3 | triples with no lower-order trace | contractions of `E[psi(Y) s_i s_j s_k]`; only run when orders 1 and 2 find nothing |
| learner | any nonlinear combination of the above | boosted trees |

Each yields candidate compressions; held-out likelihood picks among them and
among the density models (Gaussian, location-scale, histograms, tensor splines,
circular shift, additive multinomial, and per-level tables for categorical `Y`).

## Limits

- The estimate is often low, because it only counts what was found and confirmed
  on unseen rows.
- Order 3 is searched only when orders 1 and 2 explain less than 0.02 nats
  (`cfg["escalate_below"]`). In `Y = 0.35 X0 + sign(X1 X2 X3) + 0.5 e` the linear
  part is enough to skip that search, and the three-way part is missed.
- Model selection reuses held-out rows a little: the first quarter drops clearly
  beaten models, and all quarters choose which compressions are fitted in full.
  The final choice among those is made on one half of the rows and scored on the
  other. The effect is negligible at 20,000 rows and may matter at small samples.
- Missing or infinite values, and different numbers of rows, raise `ValueError`.
- `Y` with several columns is reduced to its first principal component, so
  information carried by the others is missed.
- The order-3 search costs `O(n d^3)` and is skipped above 2,048 columns
  (`cfg["triple_max_d"]`).

## Results

RMSE in nats, with the datasets and seeds of `scripts/run_submission.py`. The
fresh draws use seed 1083744217, picked at random for version 2.0.

| suite | official | fresh draws |
|---|---|---|
| fitted-models | 0.0558 | 0.0576 |
| multi-index | 0.2627 | 0.2549 |
| additive-noise | 0.0113 | 0.0045 |
| fixed-width | 0.1300 | 0.1322 |
| **overall** | **0.1493** | **0.1464** |

- Version 2.0, which averaged in the training gain, scored 0.1255 on the official
  datasets.
- Largest absolute estimate on the official independent datasets: 0.0006 nats.
- Largest overestimate on the 212 datasets: 0.008 nats (`student-t`).
- Median time per official dataset: 11 s (12-core laptop, all cores, one
  dataset at a time).

## Use of the official seeds

Development used seeds 101 and 103. The official seeds were not untouched:

- Results of version 1 on the official seeds were seen while version 1 was being
  developed, and three changes were made afterwards (a bug fix in the third-order
  pass, the order of the response basis, and the sparse directions).
- Version 2 was written knowing version 1's errors per case on the official seeds
  and on seeds 2027 / 2028. The low estimates on `parity-3` there prompted the new
  third-order search. Version 2.0 was not changed after it was first run
  on the official seeds.
- Version 2.1 followed the review of 2.0, with all of these results known. It
  reports held-out rows only, normalises the spline densities more accurately,
  removes density models that had never run, and checks its inputs. None of
  these changes was chosen to improve the score.

