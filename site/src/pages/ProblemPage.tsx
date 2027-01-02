import type { BenchmarkPayload, UnitMode } from "../types";
import { MathTex } from "../components/MathTex";
import { convertMiValue, formatNum, linfootRho, unitLabel } from "../utils/metrics";

interface ProblemPageProps {
  data: BenchmarkPayload;
  unit: UnitMode;
}

export function ProblemPage({ data, unit }: ProblemPageProps) {
  const uLabel = unitLabel(unit);

  return (
    <div className="space-y-10 max-w-5xl mx-auto">
      <header className="space-y-3">
        <div className="text-xs font-mono-num uppercase tracking-wider text-[var(--accent-primary)] font-semibold">
          Problem &amp; Evaluation Design
        </div>
        <h1 className="font-editorial text-3xl sm:text-4xl font-medium tracking-tight">
          What We Measure, Why It Is Hard, and How We Score
        </h1>
        <p className="text-sm sm:text-base text-[var(--ink-secondary)] leading-relaxed max-w-3xl">
          Suppose you have <MathTex latex="N" /> paired samples <MathTex latex="(x_i, y_i)" /> where{" "}
          <MathTex latex="X \in \mathbb{R}^{d_x}" /> has up to 1,024 features and{" "}
          <MathTex latex="Y" /> is either a scalar (<MathTex latex="d_y = 1" />) or a concept
          vector (<MathTex latex="d_y = 16" />). How accurately can you measure the amount of
          shared information between <MathTex latex="X" /> and <MathTex latex="Y" />?
        </p>
      </header>

      {/* Section 1: MI & Proficiency */}
      <section className="surface-card rounded-2xl p-6 sm:p-8 space-y-5">
        <h2 className="font-editorial text-2xl font-semibold">
          1. Mutual Information and Proficiency
        </h2>

        <p className="text-sm text-[var(--ink-secondary)] leading-relaxed">
          Mutual information (MI) measures total statistical dependence between two random
          variables. It is the KL divergence between their joint distribution and the product of
          their marginals:
        </p>

        <div className="subtle-panel rounded-xl px-5 py-3">
          <MathTex
            block
            latex="I(X; Y) = D_{\mathrm{KL}}\!\left(P_{XY} \,\|\, P_X \otimes P_Y\right) = \mathbb{E}_{P_{XY}}\!\left[\ln \frac{p_{XY}(X, Y)}{p_X(X)\,p_Y(Y)}\right]"
          />
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm text-[var(--ink-secondary)]">
          <div className="p-4 rounded-xl subtle-panel space-y-2">
            <h3 className="font-semibold text-[var(--ink-primary)] text-xs uppercase tracking-wide">
              Why MI beats plain correlation
            </h3>
            <p className="text-xs leading-relaxed">
              MI is symmetric, nonnegative, and equals zero only when{" "}
              <MathTex latex="X" /> and <MathTex latex="Y" /> are independent. It stays unchanged
              under separate invertible transforms of <MathTex latex="X" /> and{" "}
              <MathTex latex="Y" />. Unlike linear correlation, MI detects curves, magnitude-only
              effects, variance shifts, and cluster rules.
            </p>
          </div>

          <div className="p-4 rounded-xl subtle-panel space-y-2">
            <h3 className="font-semibold text-[var(--ink-primary)] text-xs uppercase tracking-wide">
              Units: nats vs. bits
            </h3>
            <p className="text-xs leading-relaxed">
              HighDimMI scores methods in natural log units (<strong>nats</strong>). Divide by{" "}
              <MathTex latex="\ln 2 \approx 0.6931" /> to get <strong>bits</strong>. Because
              real-world data rarely has known true MI, we test estimators on simulated distributions
              where population MI is known exactly.
            </p>
          </div>
        </div>

        {/* Concept-Based Interpretability & Proficiency */}
        <div className="p-5 rounded-xl accent-callout space-y-3">
          <h3 className="font-semibold text-sm text-[var(--ink-primary)]">
            Why We Care: Concept-Based Interpretability and Proficiency (
            <MathTex latex="U(Y \mid X)" /> and <MathTex latex="\rho_I" />)
          </h3>
          <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">
            A main goal of HighDimMI is to support <strong>concept-based interpretability</strong>{" "}
            in machine learning. When we inspect a neural network, we often want to know how much of
            a concept <MathTex latex="Y" /> is present inside a wide layer representation{" "}
            <MathTex latex="X \in \mathbb{R}^{1024}" />. A natural bounded score in{" "}
            <MathTex latex="[0, 1]" /> is <strong>proficiency</strong> (Theil&apos;s uncertainty
            coefficient, 1970):
          </p>
          <MathTex block latex="U(Y \mid X) = \frac{I(X; Y)}{H(Y)} \in [0, 1]" />
          <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">
            For a discrete outcome with positive finite entropy, this is the fraction of outcome
            uncertainty explained by X. For the planned proficiency benchmark, each continuous
            outcome coordinate will be grouped into quartiles. The denominator will use the joint
            entropy of the resulting vector.
          </p>
          <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">
            For a <strong>continuous</strong> variable <MathTex latex="Y" />, dividing by
            differential entropy <MathTex latex="h(Y)" /> does not work because{" "}
            <MathTex latex="h(Y)" /> can be negative or zero and depends on units. The site also
            offers <strong>Linfoot&apos;s informational correlation</strong> (1957),
            which stays in <MathTex latex="[0, 1]" />, stays invariant to invertible transforms, and
            matches <MathTex latex="|\rho|" /> for Gaussian pairs:
          </p>
          <MathTex block latex="\rho_I(X; Y) = \sqrt{1 - e^{-2 I(X; Y)}} \in [0, 1]" />
          <p className="text-xs text-[var(--ink-muted)] leading-relaxed">
            You can switch to the{" "}
            <span className="font-medium text-[var(--ink-primary)]">
              Linfoot <MathTex latex="\rho_I" />
            </span>{" "}
            scale anywhere on the site. Negative finite-sample estimates keep their sign as{" "}
            <MathTex latex="\mathrm{sign}(\hat{I})\sqrt{1 - e^{-2|\hat{I}|}}" />.
          </p>
        </div>
      </section>

      {/* Section 2: Why It Is Hard */}
      <section className="surface-card rounded-2xl p-6 sm:p-8 space-y-5">
        <h2 className="font-editorial text-2xl font-semibold">
          2. Why High Dimensions Break Classic Estimators
        </h2>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs sm:text-sm text-[var(--ink-secondary)]">
          <div className="p-4 rounded-xl subtle-panel space-y-1.5">
            <h3 className="font-semibold text-[var(--ink-primary)]">Sparse grids and k-NN collapse</h3>
            <p className="leading-relaxed">
              In <MathTex latex="\mathbb{R}^{1024}" />, histograms put almost every point in its own
              bin and report <MathTex latex="\ln 2" /> even for pure noise. Nearest-neighbor
              distances all look similar, so KSG-1 drops close to zero when noise columns are added.
            </p>
          </div>
          <div className="p-4 rounded-xl subtle-panel space-y-1.5">
            <h3 className="font-semibold text-[var(--ink-primary)]">Zero linear correlation</h3>
            <p className="leading-relaxed">
              Gaussian covariance and ridge models miss magnitude-only signals (
              <span className="font-mono-num">sparse-nonlinear</span>), variance-only shifts (
              <span className="font-mono-num">scale-only</span>), and opposing local correlations (
              <span className="font-mono-num">local-copulas</span>) where global correlation cancels
              out.
            </p>
          </div>
          <div className="p-4 rounded-xl subtle-panel space-y-1.5">
            <h3 className="font-semibold text-[var(--ink-primary)]">Distributed vs. sparse signals</h3>
            <p className="leading-relaxed">
              Single-feature screening (<span className="font-mono-num">screened</span>) works great
              when one column holds the signal. It fails on{" "}
              <span className="font-mono-num">dense-gaussian</span>, where the signal is spread
              thinly across all 1,024 features.
            </p>
          </div>
          <div className="p-4 rounded-xl subtle-panel space-y-1.5">
            <h3 className="font-semibold text-[var(--ink-primary)]">Fundamental sample limits</h3>
            <p className="leading-relaxed">
              McAllester and Stratos (2020) proved that distribution-free lower bounds need sample
              sizes exponential in MI. Rare localized signals (
              <span className="font-mono-num">rare-labels</span>) show this limit directly.
            </p>
          </div>
        </div>
      </section>

      {/* Section 3: Metric Justification */}
      <section className="surface-card rounded-2xl p-6 sm:p-8 space-y-5">
        <h2 className="font-editorial text-2xl font-semibold">
          3. Why Our Leaderboard Metric Makes Sense
        </h2>

        <p className="text-sm text-[var(--ink-secondary)] leading-relaxed">
          Ranking MI estimators with a single careless number can be misleading. Average signed
          error cancels positive and negative mistakes. Relative error divides by zero on
          independent data. Pooling all raw rows gives too much weight to whichever suite has the
          most rows. We solve this with one balanced main score plus clear safety diagnostics:
        </p>

        <div className="subtle-panel rounded-xl p-5 space-y-3">
          <div className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-primary)]">
            Main Score: Equal-Suite Pooled RMSE across 4 Suites (nats)
          </div>
          <MathTex
            block
            latex="\mathrm{Score}_m = \sqrt{\frac{\mathrm{MSE}_{\mathrm{models},\,m} + \mathrm{MSE}_{\mathrm{multi},\,m} + \mathrm{MSE}_{\mathrm{additive},\,m} + \mathrm{MSE}_{\mathrm{fixed},\,m}}{4}}"
          />
          <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">
            All four suites (fitted models, hard and multi-index regimes, additive noise, and
            fixed-width sparsity) get equal one-quarter weight. The score stays in nats and
            penalizes large failures on any suite.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs text-[var(--ink-secondary)]">
          <div className="p-4 rounded-xl border border-[var(--border-hairline)] space-y-1.5">
            <div className="font-semibold text-[var(--ink-primary)]">
              Geometric Mean &amp; Max Toggles
            </div>
            <p className="leading-relaxed">
              On the leaderboard, you can switch to{" "}
              <MathTex latex="(\prod_{s=1}^{4} \mathrm{RMSE}_s)^{1/4}" />{" "}
              or worst-suite max RMSE. Equal-suite RMSE is the default because a geometric mean can
              drop toward zero if one suite has tiny error while others fail.
            </p>
          </div>
          <div className="p-4 rounded-xl border border-[var(--border-hairline)] space-y-1.5">
            <div className="font-semibold text-[var(--ink-primary)]">
              Always-Visible Null Check
            </div>
            <p className="leading-relaxed">
              Each ranking includes an <MathTex latex="I = 0" /> control. Showing{" "}
              <strong>Null RMSE</strong> right next to the main score catches false positives from
              wide histograms or overfit neural critics immediately.
            </p>
          </div>
          <div className="p-4 rounded-xl border border-[var(--border-hairline)] space-y-1.5">
            <div className="font-semibold text-[var(--ink-primary)]">
              Signed Errors &amp; Full Coverage
            </div>
            <p className="leading-relaxed">
              Held-out estimators can return negative values. We keep the exact signed numbers
              rather than clipping at zero. Ranked methods must run every matched dataset in
              each ranking they enter.
            </p>
          </div>
        </div>
      </section>

      {/* Section 4: Benchmark Cases & Exact Truths */}
      <section className="space-y-4">
        <div className="space-y-1">
          <h2 className="font-editorial text-2xl font-semibold">
            4. Benchmark Suites and Ground-Truth Formulas
          </h2>
          <p className="text-sm text-[var(--ink-secondary)]">
            Every estimator receives the same seeded arrays, checked against recorded dataset
            fingerprints. The first four suites form the core vector-scalar ranking (
            {data.meta.method_count} methods); the fifth is a dedicated vector-vector track (
            {data.meta.vector_method_count} vector-capable methods). The separate ranking for
            2, 4 and 8 outcomes uses four equally weighted suites across 120 runs. Each Gaussian
            channel has a matched nonlinear predictor shear with identical population MI.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4">
          {data.benchmarks.suites.map((s) => (
            <div key={s.id} className="surface-card rounded-xl p-5 space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="font-semibold text-sm">{s.name}</h3>
                <span className="font-mono-num text-[11px] px-2 py-0.5 rounded subtle-panel">
                  seed {s.seed}
                </span>
              </div>
              <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">{s.description}</p>
              <div className="pt-2 border-t border-[var(--border-hairline)] font-mono-num text-[11px] text-[var(--ink-muted)]">
                N = {s.n_samples.toLocaleString()} · {s.conditions} cases × {s.replicates} reps
              </div>
            </div>
          ))}
        </div>

        {/* 9 Fitted Model Cases Table */}
        <div className="surface-card rounded-2xl overflow-hidden">
          <div className="px-5 py-3.5 bg-[var(--bg-subtle)] border-b border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide">
              Nine Fitted-Model Cases (<MathTex latex="N = 20{,}000,\; d_x = 1{,}024,\; d_y = 1" />)
            </span>
            <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
              Shown in {unit === "linfoot" ? <MathTex latex="\rho_I" /> : uLabel} and{" "}
              <MathTex latex="\rho_I" />
            </span>
          </div>
          <div className="divide-y divide-[var(--border-hairline)]">
            {data.benchmarks.fitted_model_cases.map((c) => (
              <div
                key={c.id}
                className="p-4 sm:px-5 grid grid-cols-1 lg:grid-cols-12 gap-3 items-center"
              >
                <div className="lg:col-span-3">
                  <div className="font-semibold text-sm">{c.name}</div>
                  <div className="font-mono-num text-[11px] text-[var(--ink-muted)]">{c.id}</div>
                </div>
                <div className="lg:col-span-5 text-xs overflow-x-auto">
                  <MathTex latex={c.formula_latex} />
                  <p className="text-[var(--ink-secondary)] mt-1 leading-relaxed">{c.challenge}</p>
                </div>
                <div className="lg:col-span-4 lg:text-right font-mono-num text-xs space-y-0.5">
                  <div className="font-semibold text-[var(--ink-primary)]">
                    Truth: {formatNum(convertMiValue(c.true_mi_nats, unit), 6)} {uLabel}
                  </div>
                  <div className="text-[11px] text-[var(--ink-muted)]">
                    <MathTex latex="\rho_I" /> = {formatNum(linfootRho(c.true_mi_nats), 4)}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* 9 Hard & Multi-Index Cases Table */}
        <div className="surface-card rounded-2xl overflow-hidden">
          <div className="px-5 py-3.5 bg-[var(--bg-subtle)] border-b border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide">
              Nine Hard &amp; Multi-Index Cases (
              <MathTex latex="N = 20{,}000,\; d_x = 1{,}024,\; d_y = 1" />)
            </span>
            <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
              Includes Best 1-D Projection Ceiling on Multi-Index Cases
            </span>
          </div>
          <div className="divide-y divide-[var(--border-hairline)]">
            {data.benchmarks.multi_index_cases.map((c) => (
              <div
                key={c.id}
                className="p-4 sm:px-5 grid grid-cols-1 lg:grid-cols-12 gap-3 items-center"
              >
                <div className="lg:col-span-3 space-y-1">
                  <div className="font-semibold text-sm">{c.name}</div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
                      {c.id}
                    </span>
                    {c.best_1d_pct !== undefined && (
                      <span className="font-mono-num text-[10px] px-1.5 py-0.5 rounded bg-amber-500/12 text-amber-700 dark:text-amber-400">
                        1-D ceiling ~{c.best_1d_pct}%
                      </span>
                    )}
                  </div>
                </div>
                <div className="lg:col-span-5 text-xs overflow-x-auto">
                  <MathTex latex={c.formula_latex} />
                  <p className="text-[var(--ink-secondary)] mt-1 leading-relaxed">{c.challenge}</p>
                </div>
                <div className="lg:col-span-4 lg:text-right font-mono-num text-xs space-y-0.5">
                  <div className="font-semibold text-[var(--ink-primary)]">
                    Truth: {formatNum(convertMiValue(c.true_mi_nats, unit), 6)} {uLabel}
                  </div>
                  <div className="text-[11px] text-[var(--ink-muted)]">
                    <MathTex latex="\rho_I" /> = {formatNum(linfootRho(c.true_mi_nats), 4)}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* 8 Vector-Vector Cases Table */}
        <div className="surface-card rounded-2xl overflow-hidden">
          <div className="px-5 py-3.5 bg-[var(--bg-subtle)] border-b border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide">
              Eight Vector-Vector Track Cases (
              <MathTex latex="N = 20{,}000,\; d_x = 1{,}024,\; d_y = 16" />)
            </span>
            <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
              Dedicated track for 13 vector-capable estimators (scalar-Y methods excluded)
            </span>
          </div>
          <div className="divide-y divide-[var(--border-hairline)]">
            {data.benchmarks.vector_vector_cases.map((c) => (
              <div
                key={c.id}
                className="p-4 sm:px-5 grid grid-cols-1 lg:grid-cols-12 gap-3 items-center"
              >
                <div className="lg:col-span-3">
                  <div className="font-semibold text-sm">{c.name}</div>
                  <div className="font-mono-num text-[11px] text-[var(--ink-muted)]">{c.id}</div>
                </div>
                <div className="lg:col-span-5 text-xs overflow-x-auto">
                  <MathTex latex={c.formula_latex} />
                  <p className="text-[var(--ink-secondary)] mt-1 leading-relaxed">{c.challenge}</p>
                </div>
                <div className="lg:col-span-4 lg:text-right font-mono-num text-xs space-y-0.5">
                  <div className="font-semibold text-[var(--ink-primary)]">
                    Truth: {formatNum(convertMiValue(c.true_mi_nats, unit), 6)} {uLabel}
                  </div>
                  <div className="text-[11px] text-[var(--ink-muted)]">
                    <MathTex latex="\rho_I" /> = {formatNum(linfootRho(c.true_mi_nats), 4)}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* 4 Noise Channels */}
        <div className="surface-card rounded-2xl p-5 space-y-3">
          <div className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-primary)]">
            Four Noise-Sweep Channels (True MI Stays Constant Across Noise Levels)
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {data.benchmarks.noise_channels.map((ch) => (
              <div key={ch.id} className="p-3.5 rounded-xl subtle-panel space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold">{ch.name}</span>
                  <span className="font-mono-num font-semibold text-[var(--accent-verified)]">
                    {formatNum(convertMiValue(ch.true_mi_nats, unit), 4)} {uLabel}
                  </span>
                </div>
                <div className="text-xs overflow-x-auto">
                  <MathTex latex={ch.formula_latex} />
                </div>
                <div className="text-[11px] text-[var(--ink-muted)] font-mono-num">{ch.params}</div>
              </div>
            ))}
          </div>
        </div>

        {/* Community challenges: displayed only, never ranked */}
        {data.challenges.length > 0 && (
          <div className="surface-card rounded-2xl p-5 space-y-3">
            <h3 className="text-sm font-semibold">
              Proposed Challenges (Unranked, {data.challenges.length})
            </h3>
            <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">
              New cases with exact MI, submitted for review. They do not count toward any
              leaderboard score. Each one links to its generator and derivation.
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {data.challenges.map((c) => (
                <div key={c.folder} className="p-3.5 rounded-xl subtle-panel space-y-1.5">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <a
                      href={`https://github.com/CouthuresJeremy/HighDimMI/tree/main/submissions/challenges/${c.folder}`}
                      target="_blank"
                      rel="noreferrer"
                      className="font-semibold text-[var(--accent-primary)] hover:underline"
                    >
                      {c.name}
                    </a>
                    {c.true_mi_nats !== null && (
                      <span className="font-mono-num font-semibold whitespace-nowrap">
                        {formatNum(convertMiValue(c.true_mi_nats, unit), 4)} {uLabel}
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">
                    {c.summary} {c.challenge}
                  </p>
                  <div className="text-[11px] text-[var(--ink-muted)] font-mono-num">
                    {c.family} · {c.status === "pending" ? "pending review" : c.status}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* SHA-256 Dataset Manifest Preview */}
        <div className="surface-card rounded-2xl p-5 space-y-3">
          <h3 className="text-sm font-semibold">
            SHA-256 Dataset Fingerprints ({data.meta.manifest.total_datasets} hashed datasets)
          </h3>
          <p className="text-xs text-[var(--ink-secondary)]">
            You can check the <MathTex latex="(X, Y)" /> arrays before running any estimator
            with{" "}
            <code className="px-1.5 py-0.5 rounded subtle-panel">
              python -m highdimmi benchmark-manifest --verify benchmarks/dataset-manifest.csv
            </code>
            . Where your libraries round differently from ours, the hash changes, so the command
            compares a numerical fingerprint instead.
          </p>
          <div className="overflow-x-auto rounded-lg border border-[var(--border-hairline)]">
            <table className="w-full text-[11px] font-mono-num">
              <thead className="bg-[var(--bg-subtle)] text-[var(--ink-muted)] text-left">
                <tr>
                  <th className="py-2 px-3">Case</th>
                  <th className="py-2 px-3">Shape</th>
                  <th className="py-2 px-3">SHA-256 Digest (Canonical X, Y Bytes)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {data.meta.manifest.models_rep0_hashes.map((h) => (
                  <tr key={h.case}>
                    <td className="py-1.5 px-3 font-medium text-[var(--ink-primary)]">{h.case}</td>
                    <td className="py-1.5 px-3 text-[var(--ink-muted)]">
                      {h.n_samples}×{h.x_features}
                    </td>
                    <td className="py-1.5 px-3 text-[var(--ink-secondary)] break-all">
                      {h.sha256}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
