import { useMemo, useState } from "react";
import { ExternalLink, GitPullRequest } from "lucide-react";
import type { BenchmarkPayload, PageId, UnitMode } from "../types";
import { MathTex } from "../components/MathTex";
import { HistoryChart, type HistoryMetric } from "../components/HistoryChart";
import { convertErrorScale, errorUnitLabel, formatNum } from "../utils/metrics";
import { routeHref } from "../utils/routes";

interface LiteraturePageProps {
  data: BenchmarkPayload;
  unit: UnitMode;
  onNavigate: (page: PageId) => void;
}

export function LiteraturePage({ data, unit, onNavigate }: LiteraturePageProps) {
  const [category, setCategory] = useState<string>("All");
  const [historyMetric, setHistoryMetric] = useState<HistoryMetric>("models");
  const eLabel = errorUnitLabel(unit);

  const categories = useMemo(() => {
    const uniq = Array.from(new Set(data.literature.papers.map((p) => p.category)));
    return ["All", ...uniq];
  }, [data.literature.papers]);

  const filteredPapers = useMemo(() => {
    const list =
      category === "All"
        ? data.literature.papers
        : data.literature.papers.filter((p) => p.category === category);
    return [...list].sort((a, b) => b.year - a.year);
  }, [data.literature.papers, category]);

  const recordMilestones = useMemo(() => {
    const getVal = (p: (typeof data.historical_points)[number]): number | null => {
      if (historyMetric === "models") return p.models_rmse_nats;
      if (historyMetric === "multi-index") return p.multi_index_rmse_nats;
      if (historyMetric === "additive") return p.additive_rmse_nats;
      if (historyMetric === "fixed") return p.fixed_rmse_nats;
      if (historyMetric === "vector-vector") return p.vector_vector_rmse_nats;
      return p.overall_rmse_nats;
    };
    const valid = data.historical_points.filter((p) => getVal(p) !== null);
    const ordered = [...valid].sort((a, b) =>
      a.year !== b.year ? a.year - b.year : (getVal(a) ?? 0) - (getVal(b) ?? 0)
    );
    let best = Number.POSITIVE_INFINITY;
    const recs: Array<{ pt: (typeof ordered)[number]; score: number }> = [];
    for (const pt of ordered) {
      const s = getVal(pt) ?? 0;
      if (s < best - 1e-12) {
        best = s;
        recs.push({ pt, score: s });
      }
    }
    return recs;
  }, [data.historical_points, historyMetric]);

  const metricLabel =
    historyMetric === "models"
      ? "Fitted Models (9 Nonlinear & Diverse Cases)"
      : historyMetric === "multi-index"
        ? "Hard & Multi-Index (9 Cases)"
        : historyMetric === "additive"
          ? "Additive Noise (16 to 1,024)"
          : historyMetric === "fixed"
            ? "Fixed-Width Sparsity"
            : historyMetric === "vector-vector"
              ? "Vector-Vector Track (1,024 X, 16 Y)"
              : "Overall Equal-Suite Average (4 Core Suites)";

  return (
    <div className="space-y-10 max-w-5xl mx-auto">
      <header className="space-y-3">
        <div className="text-xs font-mono-num uppercase tracking-wider text-[var(--accent-primary)] font-semibold">
          Field History &amp; Research Credit
        </div>
        <h1 className="font-editorial text-3xl sm:text-4xl font-medium tracking-tight">
          History of Performance &amp; Literature
        </h1>
        <p className="text-sm sm:text-base text-[var(--ink-secondary)] leading-relaxed max-w-3xl">
          High-dimensional mutual information estimation builds on nearly 80 years of work in
          information theory, statistics, and machine learning. Here we track how methods from 1948
          to 2026 perform on the exact same <MathTex latex="d_x = 1{,}024" /> benchmark, alongside
          related benchmarks like BMI and mutinfo.
        </p>
      </header>

      {/* Historical Performance Chart (1948 to 2026) */}
      <section className="surface-card rounded-2xl p-5 sm:p-7 space-y-6">
        <HistoryChart
          points={data.historical_points}
          unit={unit}
          metric={historyMetric}
          onMetricChange={setHistoryMetric}
        />

        {/* Record-Breaking Milestones Table */}
        <div className="pt-4 border-t border-[var(--border-hairline)] space-y-3">
          <h3 className="text-sm font-semibold">
            Record Progression: {metricLabel}
          </h3>
          <div className="overflow-x-auto rounded-xl border border-[var(--border-hairline)]">
            <table className="w-full text-xs text-left">
              <thead className="bg-[var(--bg-subtle)] text-[var(--ink-muted)]">
                <tr>
                  <th className="py-2.5 px-3 font-medium">Year</th>
                  <th className="py-2.5 px-3 font-medium">Method</th>
                  <th className="py-2.5 px-3 font-medium">Authors / Credit</th>
                  <th className="py-2.5 px-3 font-medium">Family</th>
                  <th className="py-2.5 px-3 text-right font-medium">Suite RMSE ({eLabel})</th>
                  <th className="py-2.5 px-3 text-right font-medium">Null RMSE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {recordMilestones.map(({ pt: m, score }) => (
                  <tr key={m.method} className="hover:bg-[var(--bg-subtle)]/50">
                    <td className="py-2.5 px-3 font-mono-num font-semibold text-[var(--accent-verified)]">
                      {m.year}
                    </td>
                    <td className="py-2.5 px-3 font-semibold text-[var(--ink-primary)]">
                      {m.name}
                    </td>
                    <td className="py-2.5 px-3 text-[var(--ink-secondary)]">{m.author}</td>
                    <td className="py-2.5 px-3 text-[var(--ink-muted)]">{m.family}</td>
                    <td className="py-2.5 px-3 text-right font-mono-num font-semibold">
                      {formatNum(convertErrorScale(score, unit), 4)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono-num text-[var(--ink-muted)]">
                      {formatNum(convertErrorScale(m.null_rmse_nats, unit), 4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-[var(--ink-muted)] leading-relaxed">
            Why does <strong>Overall</strong> only show two records (1948 and 2024) while{" "}
            <strong>Models</strong> shows steady drops (1948 → 2017 → 2023 → 2026)? Because the
            Overall average includes the linear 3-nat High-MI test, where linear Gaussian models
            score well even though they miss nonlinear and multi-index cases by 90%. Use the suite
            tabs above the chart to inspect progress on each type of problem.
          </p>
        </div>
      </section>

      {/* HighDimMI Benchmark Development Timeline (from Git history) */}
      <section className="surface-card rounded-2xl p-6 sm:p-7 space-y-4">
        <h2 className="font-editorial text-2xl font-semibold">
          HighDimMI Benchmark Release History
        </h2>
        <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">
          Key milestones recorded in the HighDimMI Git history and development log (preserved in{" "}
          <code className="px-1 py-0.5 rounded subtle-panel">docs/DEVELOPMENT_FEEDBACK.md</code>).
        </p>
        <ol className="space-y-3 border-l-2 border-[var(--border-hairline)] pl-4 ml-2">
          {data.literature.benchmark_history.map((item) => (
            <li key={`${item.date}-${item.commit}`} className="relative">
              <span
                className="w-2.5 h-2.5 rounded-full absolute -left-[22px] top-1.5"
                style={{ backgroundColor: "var(--accent-primary)" }}
              />
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="font-mono-num font-semibold text-[var(--ink-primary)]">
                  {item.date}
                </span>
                <code className="text-[11px] px-1.5 py-0.5 rounded subtle-panel text-[var(--ink-muted)]">
                  {item.commit}
                </code>
                <span className="font-semibold text-[var(--ink-primary)]">{item.title}</span>
              </div>
              <p className="text-xs text-[var(--ink-secondary)] mt-1 leading-relaxed">
                {item.summary}
              </p>
            </li>
          ))}
        </ol>
      </section>

      {/* Benchmark comparison matrix */}
      <section className="surface-card rounded-2xl overflow-hidden">
        <div className="px-5 py-4 bg-[var(--bg-subtle)] border-b border-[var(--border-hairline)]">
          <h2 className="font-editorial text-xl font-semibold">
            How HighDimMI Fits Alongside Existing Benchmarks
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs sm:text-sm text-left">
            <thead className="border-b border-[var(--border-hairline)] text-[var(--ink-muted)] text-xs">
              <tr>
                <th className="py-3 px-4 font-medium">Benchmark</th>
                <th className="py-3 px-4 font-medium">Main Focus</th>
                <th className="py-3 px-4 font-medium">Typical Dimension</th>
                <th className="py-3 px-4 font-medium">Web Leaderboard</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)]">
              {data.literature.benchmark_comparison.map((b) => (
                <tr key={b.name} className="hover:bg-[var(--bg-subtle)]/50">
                  <td className="py-3.5 px-4 font-semibold">
                    <a
                      href={b.repo}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 hover:text-[var(--accent-primary)]"
                    >
                      {b.name}
                      <ExternalLink className="w-3 h-3 opacity-60" />
                    </a>
                    <div className="text-[11px] font-normal text-[var(--ink-muted)] mt-0.5">
                      {b.format}
                    </div>
                  </td>
                  <td className="py-3.5 px-4 text-xs text-[var(--ink-secondary)] leading-relaxed">
                    {b.focus}
                  </td>
                  <td className="py-3.5 px-4 font-mono-num text-xs whitespace-nowrap">
                    {b.max_dim}
                  </td>
                  <td className="py-3.5 px-4 text-xs whitespace-nowrap">
                    <span
                      className={`px-2 py-0.5 rounded-full font-medium ${
                        b.live_leaderboard.startsWith("Yes")
                          ? "verified-soft"
                          : "subtle-panel text-[var(--ink-muted)]"
                      }`}
                    >
                      {b.live_leaderboard}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Curated Literature List */}
      <section className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <h2 className="font-editorial text-2xl font-semibold">Key Papers</h2>
          <div className="flex flex-wrap gap-1.5">
            {categories.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCategory(cat)}
                className={`px-2.5 py-1 rounded-full text-xs font-medium border cursor-pointer ${
                  category === cat
                    ? "bg-[var(--ink-primary)] text-[var(--bg-canvas)] border-transparent"
                    : "surface-card text-[var(--ink-secondary)] hover:border-[var(--ink-muted)]"
                }`}
              >
                {cat}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-3">
          {filteredPapers.map((p) => (
            <article
              key={p.id}
              className="surface-card rounded-xl p-5 flex flex-col sm:flex-row sm:items-start justify-between gap-4 hover:border-[var(--accent-primary)]/50 transition-colors"
            >
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="font-mono-num font-semibold text-[var(--accent-primary)]">
                    {p.year}
                  </span>
                  <span className="px-2 py-0.5 rounded-full subtle-panel text-[11px] text-[var(--ink-secondary)]">
                    {p.category}
                  </span>
                  <span className="text-[var(--ink-muted)]">{p.venue}</span>
                </div>
                <h3 className="font-semibold text-base leading-snug">
                  <a
                    href={p.url}
                    target="_blank"
                    rel="noreferrer"
                    className="hover:text-[var(--accent-primary)] inline-flex items-center gap-1.5"
                  >
                    {p.title}
                    <ExternalLink className="w-3.5 h-3.5 opacity-60 shrink-0" />
                  </a>
                </h3>
                <div className="text-xs text-[var(--ink-muted)]">{p.authors}</div>
                <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed pt-1">
                  {p.summary}
                </p>
                {p.methods_linked.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5 pt-2">
                    <span className="text-[11px] text-[var(--ink-muted)]">Tested here as:</span>
                    {p.methods_linked.map((m) => (
                      <code
                        key={m}
                        className="text-[11px] px-1.5 py-0.5 rounded subtle-panel text-[var(--ink-primary)]"
                      >
                        {m}
                      </code>
                    ))}
                  </div>
                )}
              </div>
            </article>
          ))}
        </div>
      </section>

      {/* Open Baselines */}
      <section className="surface-card rounded-2xl p-6 sm:p-8 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="space-y-1">
            <div className="text-[var(--accent-verified)] text-xs font-semibold uppercase tracking-wide">
              Open Baselines Wishlist
            </div>
            <h2 className="font-editorial text-2xl font-semibold">
              Published Methods We Want to Add Next
            </h2>
          </div>
          <a
            href={routeHref("submit")}
            onClick={(e) => {
              e.preventDefault();
              onNavigate("submit");
            }}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium text-white shrink-0"
            style={{ backgroundColor: "var(--accent-primary)" }}
          >
            <GitPullRequest className="w-3.5 h-3.5" />
            Submit a Baseline
          </a>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {data.literature.wanted_baselines.map((w) => (
            <div key={w.name} className="p-4 rounded-xl subtle-panel space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-semibold text-sm">{w.name}</h3>
                <span className="font-mono-num text-[10px] px-2 py-0.5 rounded surface-card text-[var(--ink-muted)]">
                  {w.family}
                </span>
              </div>
              <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">{w.reason}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
