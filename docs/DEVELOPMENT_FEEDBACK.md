# Development feedback

## 2026-12-11 · Project development workflow

| User intent | How it was addressed |
| --- | --- |
| Commit changes for each task and stage only that task’s changes. Leave unrelated working-tree changes out of the commit. | `AGENTS.md` requires a task-scoped commit and calls for checking both the working tree and the index. The project rules and feedback log were committed after the user requested Git initialization. |
| Record feedback as it arrives, consult it for related changes, preserve the original intent, and document how each item was addressed. | `AGENTS.md` points to this log and requires recording, consulting, and updating entries. |
| Implement only the requested scope. Suggest extra changes and wait for approval. | `AGENTS.md` requires approval before implementing changes beyond the requested scope. |
| Turn feedback about a specific example into general rules. | `AGENTS.md` calls for rules that cover equivalent cases and preserves useful examples in this log. |
| Check feedback against the governing authority. When a suggestion would change behavior, explain the conflict with a concrete example and propose a faithful alternative. | `AGENTS.md` calls for checking the project’s authoritative requirements and approved behavior, then showing the conflict and proposing an alternative that preserves that behavior and serves the user’s intent. |

## 2026-12-12 · Git setup and HighDimMI

| User intent | How it was addressed |
| --- | --- |
| Initialize Git and commit the existing project files. | The initial parent commit tracks `AGENTS.md` and this log. |
| Develop HighDimMI as a Git submodule for reliable mutual information estimation in high dimensions. | The parent repository tracks `HighDimMI` as a submodule. Its README defines the research goal. |
| Use discrete distributions as possible benchmarks and make continuous, ordinal distributions the ultimate target. Distinguish discrete categorical, discrete ordinal, and continuous ordinal data. | The HighDimMI README defines the three data types and describes how discrete benchmarks support development toward the continuous target. |

## 2026-12-13 · HighDimMI implementation

| User intent | How it was addressed |
| --- | --- |
| Deliver a runnable script aligned with HighDimMI’s research goal. | Added estimation on paired arrays and seeded benchmarks with known MI, including tests at high dimension and a nonlinear dependence case. |
| Give the project a sensible directory structure. | Grouped package code under `src/highdimmi`, kept tests under `tests`, and documented the entry points and layout in the submodule README. |

## 2026-12-13 · High-dimensional estimation and direct Shannon comparison

| User intent | How it was addressed |
| --- | --- |
| Improve MI estimation for high-dimensional continuous ordinal data and compare with Copula and KSG. | Added cross-fitted rank screening and compared all three methods on identical data. Benchmarks cover independence, dependence concentrated in one pair, and dependence spread across features. The README records both improvements and limitations. |
| Determine whether HighDimMI can have its own Git history inside the parent. | Verified that HighDimMI already has an independent history as a Git submodule. The parent records the child commit through its submodule entry. |
| Compare discrete MI with a direct Shannon computation. | Added the entropy-sum formula for categorical and ordinal data and benchmarked it beside the plug-in formula on the same samples against exact population MI. |

## 2026-12-13 · Ground truth and estimator documentation

| User intent | How it was addressed |
| --- | --- |
| Include the ground truth with the benchmark results. | Listed the population MI for each generator beside the comparisons and documented the Gaussian-channel and discrete-entropy derivations. |
| Keep each approach in its own folder with a detailed README. | Gave every estimator a directory containing its implementation and a README describing the method, assumptions, and usage. Shared validation and preprocessing stay in one place. |

## 2026-12-13 · HighDimMI target data regime

| User intent | How it was addressed |
| --- | --- |
| Target tens of thousands of paired observations with more than 1,000 features in one variable block and one scalar in the other, in the established continuous ordered setting. | Corrected the literature review to focus on high-dimensional vector–scalar MI, including scalar conditional-density estimation and benchmarks with comparable sample counts or predictor dimensions. Treat the existing small, symmetric synthetic cases as estimator checks. Use the specified asymmetric regime when choosing methods and designing future benchmarks. |

## 2026-12-13 · Full-scale vector–scalar estimation

| User intent | How it was addressed |
| --- | --- |
| Implement the shortlist from the revised literature review and evaluate it against the existing estimators at the target scale. | Added vector–scalar Gaussian-copula ridge, FlexCode, and conditional spline flow. The benchmark uses identical paired data for all six continuous estimators, with 20,000 rows, 1,024 predictors, one scalar, and population MI references for dense, sparse nonlinear, variance-only, and independent cases. |

## 2026-12-13 · Non-Gaussian channels and uninformative features

| User intent | How it was addressed |
| --- | --- |
| Compare the estimators on additional continuous, non-Gaussian distributions with exact MI. | Added Student‑t, Clayton, and wrapped von Mises channels with closed-form references. Compared all six continuous estimators on the same simulated pairs. |
| Test several fractions of genuinely uninformative features. | Added independent, marginally matched noise columns while fixing the informative inputs and outcomes in each replicate. The sweep covers 0%, 75%, 93.75%, and 98.4375% noise, with a fully independent control at each width. |

For future noise robustness benchmarks, hold the signal and population MI fixed across matched runs. Draw uninformative columns independently of the informative inputs and outputs, and report both the noise fraction and total predictor count.

## 2026-12-13 · Fixed-width uninformative-feature benchmarks

| User intent | How it was addressed |
| --- | --- |
| Complement additive noise padding with comparisons that vary the uninformative fraction at a constant predictor count. | Kept 1,024 predictors and compared all six estimators on three non-Gaussian channels at six informative counts plus full independence. Used the same observed predictor matrix and channel innovations within each replicate and held each dependent channel's exact MI fixed. |

To measure the effect of informative-feature prevalence at fixed dimension, vary the informative subset while holding total width, sample size, channel parameters, and population MI fixed across dependent conditions. Report the informative count as well as the fraction.

## 2026-12-13 · Analytical and numerical MI models

| User intent | How it was addressed |
| --- | --- |
| Implement the approaches described in the attached discussion. | Added Gaussian and Student-t fits, separate Gaussian flows, a Cartesian histogram, disjoint product partitions, partitioned Gaussian copulas and flows, Gaussian mixtures, a joint triangular flow, and MINE. Each has a separate method directory and README. |
| Benchmark the additions against the estimators already implemented. | Compared all ten additions with the six previous estimators on matched 20,000-by-1,024 vector–scalar data. Kept the original four channels and added five cases with exact references for separate transforms, common tails, region labels, local copulas, and rare dependence. |

Distinguish exact MI of a fitted model, numerical integration of fitted-model MI, and variational estimates from the known population MI of a benchmark. Include cases that test both the model assumptions and their failure modes.

## 2026-12-14 · Benchmark reproducibility and coverage

| User intent | How it was addressed |
| --- | --- |
| Reconcile the fitted-model Markdown results with the CSV. | Verified all 144 RMSE cells, documented one calculation from its two raw rows, and added a generated summary with mean MI, bias, and RMSE together. |
| Reproduce all benchmark figures and associate a hash with each dataset. | Added commands to regenerate both published figures from the archived CSVs and to record and verify SHA-256 hashes of the paired arrays before fitting. Archived fingerprints for the published comparisons. |
| Version the code where relevant and explain which methods each benchmark includes. | Documented the coverage and selection logic of all five suites, their archived Git revisions, and the 0.2.0 reproducibility release. |

Keep the raw estimates, the aggregation formulas, plot generation, and dataset identity reproducible as separate steps. Document the compatibility and experimental scope that determine each suite's method list.

## 2026-12-14 · Benchmark eligibility and signed relative error

| User intent | How it was addressed |
| --- | --- |
| Explain exactly what prevents using every approach in every benchmark. | Documented the wide runner's registration and dispatch restriction separately from genuine estimator requirements for scalar, continuous, and discrete inputs. Verified that all 16 continuous methods can estimate MI on the same small fixed-width noise dataset. |
| Compare the fitted-model cases on a common scale while preserving the sign of the error. | Revised the heatmap to show mean signed error as a percentage of each positive reference. Displayed signed bias in nats for the zero-reference independence case. Tagged the figure update as 0.2.1. |

When cases have different positive reference values, use signed relative error to show proportional underestimation and overestimation. Show the zero-reference case separately in the original units.

## 2026-12-14 · All continuous estimators in the noise sweeps

| User intent | How it was addressed |
| --- | --- |
| Let the three wide benchmarks run all 16 continuous estimators. | The scalar, additive-noise, fixed-width-noise, and fitted-model drivers now use a shared estimator registry and comparison function. All registered methods are enabled by default, and `--methods` accepts subsets. |
| Rerun both noise sweeps and compare them using signed relative error. | Reused the verified datasets and original noise conditions for the two reruns. Added a comparison figure from the raw CSVs and a signed-relative-error output option for the summary command. |

Use the common estimator registry for experiments with compatible input shapes. Check the original dataset fingerprints before expanding the estimator coverage of an existing benchmark.
