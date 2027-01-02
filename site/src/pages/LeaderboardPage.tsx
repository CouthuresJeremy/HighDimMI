import { useMemo, useState } from "react";
import {
  ArrowRight,
  ArrowUpDown,
  Award,
  BarChart3,
  CheckCircle2,
  Download,
  GitPullRequest,
  HelpCircle,
  History,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import type {
  AggregationMode,
  BenchmarkPayload,
  LeaderboardEntry,
  PageId,
  SuiteTab,
  UnitMode,
} from "../types";
import {
  FAMILY_COLORS,
  convertErrorScale,
  convertMiValue,
  errorUnitLabel,
  formatNum,
  getNullRmseForSuite,
  getPrimaryScoreNats,
  unitLabel,
} from "../utils/metrics";
import { MethodDrawer } from "../components/MethodDrawer";
import { MathTex } from "../components/MathTex";
import { HistoryChart } from "../components/HistoryChart";
import { LowDimRanking } from "../components/LowDimRanking";
import { assetHref, routeHref } from "../utils/routes";

interface LeaderboardPageProps {
  data: BenchmarkPayload;
  unit: UnitMode;
  onChangeUnit: (u: UnitMode) => void;
  onNavigate: (page: PageId, methodId?: string) => void;
}

type SortKey = "primary" | "models" | "multi" | "additive" | "fixed" | "null" | "mae" | "time";

const SUITE_EXPLANATIONS: Record<SuiteTab, string> = {
  overall:
    "Balanced average across all 4 test suites below (106 matched datasets per method). Lower RMSE means closer to the exact ground truth.",
  "fitted-models":
    "9 single-index test shapes at 1,024 features: linear, magnitude-only, variance-only, nonlinear shear, heavy tails, region mixtures, local copulas, rare events, and pure noise.",
  "multi-index":
    "9 hardest open tests at 1,024 features: 6 multi-feature interactions (XOR parity, gates, trees, 8-D radius), correlated features, high MI (3 nats), and pure noise.",
  "additive-noise":
    "Noise-invariance test: 16 informative features stay fixed while we append random junk columns up to 1,024 total features. True MI never changes.",
  "fixed-width":
    "Sparsity test: total width stays fixed at 1,024 features while the exact same signal is squeezed into fewer columns (1,024 down to 1).",
  "vector-vector":
    "Dedicated Vector-Vector track (1,024 X features paired with 16 Y features, 8 exact-MI cases): tests vector-capable estimators on multi-dimensional concepts, nonlinear bijections, and high-MI subspaces. Scalar-Y-only methods are listed as N/A without affecting their Overall score.",
  "vector-low-dim":
    "Continuous vector–vector MI with 2, 4 or 8 outcomes. Each of the four dependence patterns has equal weight in the default score. Every method covers 120 runs.",
  frontier:
    "Best individual estimator on each test case across Fitted Models, Hard & Multi-Index, and Vector-Vector, showing that no single method wins on every distribution.",
};

const UNIT_EXPLANATIONS: Record<UnitMode, string> = {
  nats: "Nats (natural log): standard unit in statistics and ML. 0 = independent, higher = stronger dependence (unbounded).",
  bits: "Bits (log base 2): same MI divided by ln(2) ≈ 0.693. 1 bit means knowing X cuts uncertainty in Y in half.",
  linfoot:
    "Linfoot correlation (0 to 1): rescales MI onto a correlation-like [0, 1] scale where 0 = independent and 1 = deterministic. Ranking errors stay in nats.",
};

export function LeaderboardPage({
  data,
  unit,
  onChangeUnit,
  onNavigate,
}: LeaderboardPageProps) {
  const [suiteTab, setSuiteTab] = useState<SuiteTab>("overall");
  const [aggregation, setAggregation] = useState<AggregationMode>("equal-suite");
  const [familyFilter, setFamilyFilter] = useState<string>("All");
  const [calibratedOnly, setCalibratedOnly] = useState<boolean>(false);
  const [sortKey, setSortKey] = useState<SortKey>("primary");
  const [sortAsc, setSortAsc] = useState<boolean>(true);
  const [selectedMethod, setSelectedMethod] = useState<LeaderboardEntry | null>(null);

  const families = useMemo(() => {
    const uniq = Array.from(new Set(data.leaderboard.map((m) => m.family)));
    return ["All", ...uniq];
  }, [data.leaderboard]);

  const papersById = useMemo(() => {
    return Object.fromEntries(data.literature.papers.map((p) => [p.id, p]));
  }, [data.literature.papers]);

  const suiteRankMap = useMemo(() => {
    const eligible =
      suiteTab === "vector-vector"
        ? data.leaderboard.filter((m) => m.vector_vector_supported)
        : data.leaderboard;
    const ordered = [...eligible].sort(
      (a, b) =>
        getPrimaryScoreNats(a, suiteTab, aggregation) -
        getPrimaryScoreNats(b, suiteTab, aggregation)
    );
    return Object.fromEntries(ordered.map((m, i) => [m.method, i + 1]));
  }, [data.leaderboard, suiteTab, aggregation]);

  const sortedRows = useMemo(() => {
    let filtered =
      familyFilter === "All"
        ? data.leaderboard
        : data.leaderboard.filter((m) => m.family === familyFilter);
    if (calibratedOnly) {
      filtered = filtered.filter((m) => {
        const nr = getNullRmseForSuite(m, suiteTab);
        return Number.isFinite(nr) && nr < 0.05;
      });
    }

    const getVal = (m: LeaderboardEntry): number => {
      switch (sortKey) {
        case "models":
          return m.models_rmse_nats;
        case "multi":
          return m.multi_index_rmse_nats;
        case "additive":
          return m.additive_rmse_nats;
        case "fixed":
          return m.fixed_rmse_nats;
        case "null":
          return getNullRmseForSuite(m, suiteTab);
        case "mae":
          return m.overall_equal_suite_mae_nats;
        case "time":
          return m.wall_time_s ?? Number.POSITIVE_INFINITY;
        default:
          return getPrimaryScoreNats(m, suiteTab, aggregation);
      }
    };

    return [...filtered].sort((a, b) => {
      const va = getVal(a);
      const vb = getVal(b);
      if (!Number.isFinite(va) && !Number.isFinite(vb)) return a.rank - b.rank;
      if (!Number.isFinite(va)) return 1;
      if (!Number.isFinite(vb)) return -1;
      const diff = va - vb;
      return sortAsc ? diff : -diff;
    });
  }, [data.leaderboard, familyFilter, calibratedOnly, sortKey, sortAsc, suiteTab, aggregation]);

  const maxBarScore = useMemo(() => {
    const finiteScores = data.leaderboard
      .map((m) => getPrimaryScoreNats(m, suiteTab, aggregation))
      .filter((v) => Number.isFinite(v));
    return Math.max(...finiteScores, 0.01);
  }, [data.leaderboard, suiteTab, aggregation]);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortKey(key);
      setSortAsc(true);
    }
  };

  const maxYear = useMemo(() => {
    return Math.max(...data.leaderboard.map((m) => m.year), 2026);
  }, [data.leaderboard]);

  const uniqueCaseWinners = useMemo(() => {
    return new Set(data.per_case_frontier.map((x) => x.winner_method)).size;
  }, [data.per_case_frontier]);

  const eLabel = errorUnitLabel(unit);
  const uLabel = unitLabel(unit);

  const primaryHeaderLabel =
    suiteTab === "fitted-models"
      ? "Models RMSE"
      : suiteTab === "multi-index"
        ? "Multi-Idx RMSE"
        : suiteTab === "additive-noise"
          ? "Additive RMSE"
          : suiteTab === "fixed-width"
            ? "Fixed-Width RMSE"
            : suiteTab === "vector-vector"
              ? "Vec-Vec RMSE"
              : aggregation === "geom-mean"
                ? "Geom. Mean RMSE"
                : aggregation === "max-suite"
                  ? "Worst-Suite RMSE"
                  : "Equal-Suite RMSE";

  return (
    <div className="space-y-8">
      {/* Hero section */}
      <section className="surface-card rounded-2xl p-6 sm:p-8 lg:p-10 relative overflow-hidden">
        <div className="max-w-3xl space-y-4">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-medium verified-soft border border-emerald-500/20">
            <ShieldCheck className="w-3.5 h-3.5 shrink-0" />
            <span>
              {data.meta.protocol_status} · SHA-256 Verified · Maintainer: {data.meta.maintainer}
            </span>
          </div>

          <h1 className="font-editorial text-3xl sm:text-4xl lg:text-[42px] font-medium tracking-tight leading-[1.12]">
            Benchmarking High-Dimensional Mutual Information Estimation
          </h1>

          <p className="text-sm sm:text-base text-[var(--ink-secondary)] leading-relaxed">
            Standard k-NN, histogram, and simple neural estimators often fail when a signal is
            hidden inside <MathTex latex="d_x = 1{,}024" /> input features. Reliable high-dimensional{" "}
            <MathTex latex="I(X;Y)" /> estimation is needed for concept-based interpretability and
            proficiency scores. HighDimMI tests methods from 1948 to {maxYear} on exact known truths to
            show where each method works and where it breaks.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <a
              href={routeHref("explore")}
              onClick={(e) => {
                e.preventDefault();
                onNavigate("explore");
              }}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium text-white shadow-sm hover:opacity-95 transition-opacity"
              style={{ backgroundColor: "var(--accent-primary)" }}
            >
              <BarChart3 className="w-4 h-4" />
              Explore Failure Modes
            </a>
            <a
              href={routeHref("submit")}
              onClick={(e) => {
                e.preventDefault();
                onNavigate("submit");
              }}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium surface-card hover:border-[var(--accent-primary)] transition-colors"
            >
              <GitPullRequest className="w-4 h-4" />
              Submit a Method or Test
            </a>
            <a
              href={routeHref("literature")}
              onClick={(e) => {
                e.preventDefault();
                onNavigate("literature");
              }}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-sm font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              <History className="w-3.5 h-3.5" />
              See Full History
              <ArrowRight className="w-3.5 h-3.5" />
            </a>
          </div>
        </div>

        {/* Stat Strip */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 mt-8 pt-6 border-t border-[var(--border-hairline)]">
          <div className="p-3.5 rounded-xl subtle-panel">
            <div className="text-[11px] uppercase tracking-wider text-[var(--ink-muted)] font-medium">
              Benchmarked Methods
            </div>
            <div className="font-mono-num text-2xl font-semibold mt-1">
              {data.meta.method_count}
            </div>
            <div className="text-xs text-[var(--ink-muted)] mt-0.5">
              1948 to {maxYear} literature + community
            </div>
          </div>
          <div className="p-3.5 rounded-xl subtle-panel">
            <div className="text-[11px] uppercase tracking-wider text-[var(--ink-muted)] font-medium">
              Verified Evaluations
            </div>
            <div className="font-mono-num text-2xl font-semibold mt-1">
              {data.meta.total_evaluations.toLocaleString()}
            </div>
            <div className="text-xs text-[var(--ink-muted)] mt-0.5">
              106 scalar · 120 low-dimensional · {data.meta.vector_coverage_expected} other vector runs
            </div>
          </div>
          <div className="p-3.5 rounded-xl subtle-panel">
            <div className="text-[11px] uppercase tracking-wider text-[var(--ink-muted)] font-medium">
              Benchmark Scale
            </div>
            <div className="font-mono-num text-2xl font-semibold mt-1">1,024 × 20k</div>
            <div className="text-xs text-[var(--ink-muted)] mt-0.5">
              Scalar Y &amp; Vector Y (<MathTex latex="d_y = 2, 4, 8, 16" />)
            </div>
          </div>
          <div className="p-3.5 rounded-xl subtle-panel">
            <div className="text-[11px] uppercase tracking-wider text-[var(--ink-muted)] font-medium">
              Main Finding
            </div>
            <div className="font-editorial text-xl font-semibold mt-1 leading-tight">
              No Single Winner
            </div>
            <div className="text-xs text-[var(--ink-muted)] mt-0.5">
              {uniqueCaseWinners} distinct leaders across {data.per_case_frontier.length} cases
            </div>
          </div>
        </div>
      </section>

      {/* Controls Bar */}
      <section className="space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          {/* Suite Tabs */}
          <div className="flex flex-wrap items-center gap-1.5 p-1 rounded-xl subtle-panel">
            {(
              [
                { id: "overall", label: "Vector–Scalar" },
                { id: "vector-low-dim", label: "Vector–Vector (2, 4, 8)" },
                { id: "vector-vector", label: "Vector–Vector (16)" },
                { id: "fitted-models", label: "Fitted Models (9)" },
                { id: "multi-index", label: "Hard & Multi-Index (9)" },
                { id: "additive-noise", label: "Additive Noise" },
                { id: "fixed-width", label: "Fixed Width" },
                { id: "frontier", label: "Per-Case Frontier" },
              ] as Array<{ id: SuiteTab; label: string }>
            ).map((tab) => {
              const active = suiteTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => {
                    setSuiteTab(tab.id);
                    setSortKey("primary");
                    setSortAsc(true);
                  }}
                  className={`px-3 py-1.5 rounded-lg text-xs sm:text-sm font-medium whitespace-nowrap transition-all cursor-pointer ${
                    active
                      ? "surface-card shadow-xs text-[var(--ink-primary)]"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          {/* Right controls: Aggregation + Unit Toggle */}
          <div className="flex flex-wrap items-center gap-3">
            {(suiteTab === "overall" || suiteTab === "vector-low-dim") && (
              <div className="flex items-center gap-1.5 text-xs">
                <span className="text-[var(--ink-muted)]">Aggregation:</span>
                <select
                  aria-label="Global score aggregation"
                  value={aggregation}
                  onChange={(e) => setAggregation(e.target.value as AggregationMode)}
                  className="surface-card rounded-lg px-2.5 py-1.5 text-xs font-medium text-[var(--ink-primary)] cursor-pointer"
                >
                  <option value="equal-suite">Equal-Suite RMSE (Default)</option>
                  <option value="geom-mean">Geometric Mean RMSE</option>
                  <option value="max-suite">Worst-Suite (Max RMSE)</option>
                </select>
              </div>
            )}

            <div className="flex items-center gap-1 p-1 rounded-lg subtle-panel text-xs">
              {(
                [
                  { id: "nats", label: "Nats", tip: "Natural log units (standard math/ML scale)" },
                  { id: "bits", label: "Bits", tip: "Base-2 log units (nats / 0.693)" },
                  {
                    id: "linfoot",
                    label: "Linfoot",
                    tip: "Normalized 0-to-1 correlation scale: sqrt(1 - exp(-2*MI))",
                  },
                ] as Array<{ id: UnitMode; label: string; tip: string }>
              ).map((u) => (
                <button
                  key={u.id}
                  type="button"
                  title={u.tip}
                  onClick={() => onChangeUnit(u.id)}
                  className={`px-2.5 py-1 rounded-md font-medium transition-all cursor-pointer inline-flex items-center gap-1 whitespace-nowrap ${
                    unit === u.id
                      ? "surface-card shadow-xs text-[var(--accent-primary)]"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  {u.id === "linfoot" ? (
                    <>
                      <span>Linfoot</span>
                      <MathTex latex="\rho_I" />
                    </>
                  ) : (
                    <span className="font-mono-num">{u.label}</span>
                  )}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Plain-English suite & unit explanation strip */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 px-4 py-2.5 rounded-xl subtle-panel text-xs text-[var(--ink-secondary)]">
          <div className="flex items-start gap-2">
            <HelpCircle className="w-3.5 h-3.5 text-[var(--accent-primary)] shrink-0 mt-0.5" />
            <span>{SUITE_EXPLANATIONS[suiteTab]}</span>
          </div>
          <span className="text-[11px] text-[var(--ink-muted)] sm:text-right shrink-0">
            {unit === "nats"
              ? "Unit: Nats (natural log, 0 = indep.)"
              : unit === "bits"
                ? "Unit: Bits (base-2 log, nats / 0.693)"
                : "Scale: Linfoot 0 to 1 (errors in nats)"}
          </span>
        </div>

        {/* Detailed unit help banner when Bits or Linfoot is selected */}
        {unit !== "nats" && (
          <div className="flex items-start gap-2.5 px-4 py-3 rounded-xl accent-callout text-xs text-[var(--ink-secondary)] leading-relaxed">
            <HelpCircle className="w-4 h-4 text-[var(--accent-primary)] shrink-0 mt-0.5" />
            <p>
              {unit === "bits" ? (
                <>
                  <strong>Bits (<MathTex latex="\log_2" />):</strong> {UNIT_EXPLANATIONS.bits}
                </>
              ) : (
                <>
                  <strong>
                    Linfoot correlation (<MathTex latex="\rho_I" />):
                  </strong>{" "}
                  Shows MI estimates and true values on the invariant <MathTex latex="[0, 1]" />{" "}
                  scale <MathTex latex="\rho_I(X;Y) = \sqrt{1 - e^{-2I(X;Y)}}" /> (0 = independent,
                  1 = deterministic, matches <MathTex latex="|\rho|" /> for scalar Gaussian pairs).
                  Ranking errors stay in nats.
                </>
              )}
            </p>
          </div>
        )}

        {/* Family filter pills + Null-Calibrated Only toggle */}
        {suiteTab !== "frontier" && suiteTab !== "vector-low-dim" &&
          !(suiteTab === "vector-vector" && data.vector_only.length) && (
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {families.map((fam) => {
                const active = familyFilter === fam;
                return (
                  <button
                    key={fam}
                    type="button"
                    onClick={() => setFamilyFilter(fam)}
                    className={`px-2.5 py-1 rounded-full text-xs font-medium transition-colors cursor-pointer border ${
                      active
                        ? "bg-[var(--ink-primary)] text-[var(--bg-canvas)] border-transparent"
                        : "surface-card text-[var(--ink-secondary)] hover:border-[var(--ink-muted)]"
                    }`}
                  >
                    {fam}
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={() => setCalibratedOnly((v) => !v)}
              className={`px-3 py-1 rounded-full text-xs font-medium border transition-colors cursor-pointer whitespace-nowrap ${
                calibratedOnly
                  ? "verified-soft border-emerald-500/40"
                  : "surface-card text-[var(--ink-secondary)] hover:border-[var(--accent-verified)]"
              }`}
              title="Hide methods whose Null RMSE on independent data is >= 0.05 nats (e.g. Cartesian Histogram, unregularized MINE)"
            >
              {calibratedOnly ? "Showing Null-Calibrated (< 0.05)" : "Filter: Null-Calibrated (< 0.05)"}
            </button>
          </div>
        )}

        {/* Main Content: Table OR Per-Case Frontier */}
        {suiteTab === "vector-low-dim" ? (
          <LowDimRanking entries={data.low_dim_leaderboard} aggregation={aggregation} unit={unit} />
        ) : suiteTab === "vector-vector" && data.vector_only.length ? (
          <div className="surface-card rounded-xl p-4 overflow-x-auto">
            <table className="text-sm w-full text-right">
              <thead>
                <tr>
                  <th className="text-left p-2">Rank</th>
                  <th className="text-left p-2">Method</th>
                  <th className="p-2">RMSE ({eLabel})</th>
                  <th className="p-2">Null RMSE ({eLabel})</th>
                  <th className="p-2">Coverage</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ...data.vector_only,
                  ...data.leaderboard.filter(m => m.vector_vector_supported).map(m => ({
                    method: m.method, name: m.name,
                    rmse_nats: m.vector_vector_rmse_nats!,
                    null_rmse_nats: m.vector_vector_null_rmse_nats!,
                  })),
                ].sort((a, b) => a.rmse_nats - b.rmse_nats).map((m, i) => (
                  <tr key={m.method} className="border-t border-[var(--border-hairline)]">
                    <td className="p-2 text-left">{i + 1}</td>
                    <th scope="row" className="p-2 text-left">{m.name}</th>
                    <td className="p-2">{formatNum(convertErrorScale(m.rmse_nats, unit))}</td>
                    <td className="p-2">{formatNum(convertErrorScale(m.null_rmse_nats, unit))}</td>
                    <td className="p-2">{data.meta.vector_coverage_expected}/{data.meta.vector_coverage_expected}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : suiteTab === "frontier" ? (
          <div className="space-y-8">
            <div className="space-y-3">
              <h2 className="font-editorial text-2xl font-semibold">
                Fitted-Model Suite Frontier (9 Cases)
              </h2>
              <p className="text-sm text-[var(--ink-secondary)]">
                Lowest RMSE estimator on each wide fitted-model challenge (
                <MathTex latex="N = 20{,}000,\; d_x = 1{,}024" />). Click any card to inspect the
                winning method.
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                {data.per_case_frontier.map((item) => {
                  const winnerObj = data.leaderboard.find((m) => m.method === item.winner_method);
                  return (
                    <button
                      key={item.case}
                      type="button"
                      onClick={() => winnerObj && setSelectedMethod(winnerObj)}
                      className="surface-card rounded-xl p-5 text-left hover:border-[var(--accent-primary)] transition-all flex flex-col justify-between gap-4 cursor-pointer group"
                    >
                      <div className="space-y-2">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono-num text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">
                            {item.case}
                          </span>
                          <span className="font-mono-num text-xs px-2 py-0.5 rounded subtle-panel">
                            Truth: {formatNum(convertMiValue(item.true_mi_nats, unit), 4)} {uLabel}
                          </span>
                        </div>
                        <h3 className="font-editorial text-xl font-semibold group-hover:text-[var(--accent-primary)] transition-colors">
                          {item.case_name}
                        </h3>
                        <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">
                          {item.challenge}
                        </p>
                      </div>

                      <div className="pt-3 border-t border-[var(--border-hairline)] flex items-end justify-between gap-2">
                        <div>
                          <div className="flex items-center gap-1.5 text-[11px] text-[var(--accent-verified)] font-medium">
                            <Award className="w-3.5 h-3.5" />
                            Current Leader
                          </div>
                          <div className="font-semibold text-sm mt-0.5">{item.winner_name}</div>
                          <div className="font-mono-num text-[11px] text-[var(--ink-muted)]">
                            Est: {formatNum(convertMiValue(item.mean_mi_nats, unit), 4)} {uLabel}
                          </div>
                        </div>
                        <div className="text-right">
                          <div className="text-[10px] text-[var(--ink-muted)] uppercase">RMSE</div>
                          <div className="font-mono-num text-base font-semibold text-[var(--accent-primary)]">
                            {formatNum(convertErrorScale(item.rmse_nats, unit), 4)}
                          </div>
                          <div className="text-[10px] text-[var(--ink-muted)]">{eLabel}</div>
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-3">
              <h2 className="font-editorial text-2xl font-semibold">
                Hard &amp; Multi-Index Frontier (9 Cases, Null-Calibrated Leaders)
              </h2>
              <p className="text-sm text-[var(--ink-secondary)]">
                Best null-calibrated estimator (<MathTex latex="\text{Null RMSE} < 0.05" />) on each
                multi-index, correlated-anisotropic, and high-MI challenge.
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                {data.multi_index_frontier.map((item) => {
                  const winnerObj = data.leaderboard.find((m) => m.method === item.winner_method);
                  return (
                    <button
                      key={`mi-${item.case}`}
                      type="button"
                      onClick={() => winnerObj && setSelectedMethod(winnerObj)}
                      className="surface-card rounded-xl p-5 text-left hover:border-[var(--accent-primary)] transition-all flex flex-col justify-between gap-4 cursor-pointer group"
                    >
                      <div className="space-y-2">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono-num text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">
                            {item.case}
                          </span>
                          <span className="font-mono-num text-xs px-2 py-0.5 rounded subtle-panel">
                            Truth: {formatNum(convertMiValue(item.true_mi_nats, unit), 4)} {uLabel}
                          </span>
                        </div>
                        <h3 className="font-editorial text-xl font-semibold group-hover:text-[var(--accent-primary)] transition-colors">
                          {item.case_name}
                        </h3>
                        <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">
                          {item.challenge}
                        </p>
                      </div>

                      <div className="pt-3 border-t border-[var(--border-hairline)] flex items-end justify-between gap-2">
                        <div>
                          <div className="flex items-center gap-1.5 text-[11px] text-[var(--accent-verified)] font-medium">
                            <Award className="w-3.5 h-3.5" />
                            Best Calibrated
                          </div>
                          <div className="font-semibold text-sm mt-0.5">{item.winner_name}</div>
                          <div className="font-mono-num text-[11px] text-[var(--ink-muted)]">
                            Est: {formatNum(convertMiValue(item.mean_mi_nats, unit), 4)} {uLabel}
                          </div>
                        </div>
                        <div className="text-right">
                          <div className="text-[10px] text-[var(--ink-muted)] uppercase">RMSE</div>
                          <div className="font-mono-num text-base font-semibold text-[var(--accent-primary)]">
                            {formatNum(convertErrorScale(item.rmse_nats, unit), 4)}
                          </div>
                          <div className="text-[10px] text-[var(--ink-muted)]">{eLabel}</div>
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-3">
              <h2 className="font-editorial text-2xl font-semibold">
                Vector-Vector Track Frontier (8 Cases, <MathTex latex="d_x = 1{,}024,\; d_y = 16" />)
              </h2>
              <p className="text-sm text-[var(--ink-secondary)]">
                Best null-calibrated vector-capable estimator (<MathTex latex="\text{Null RMSE} < 0.05" />
                , or lowest RMSE when all methods exceed 0.05) on each multi-dimensional target case.
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                {data.vector_vector_frontier.map((item) => {
                  const winnerObj = data.leaderboard.find((m) => m.method === item.winner_method);
                  return (
                    <button
                      key={`vv-${item.case}`}
                      type="button"
                      onClick={() => winnerObj && setSelectedMethod(winnerObj)}
                      className="surface-card rounded-xl p-5 text-left hover:border-[var(--accent-primary)] transition-all flex flex-col justify-between gap-4 cursor-pointer group"
                    >
                      <div className="space-y-2">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono-num text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">
                            {item.case}
                          </span>
                          <span className="font-mono-num text-xs px-2 py-0.5 rounded subtle-panel">
                            Truth: {formatNum(convertMiValue(item.true_mi_nats, unit), 4)} {uLabel}
                          </span>
                        </div>
                        <h3 className="font-editorial text-lg font-semibold group-hover:text-[var(--accent-primary)] transition-colors">
                          {item.case_name}
                        </h3>
                        <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">
                          {item.challenge}
                        </p>
                      </div>

                      <div className="pt-3 border-t border-[var(--border-hairline)] flex items-end justify-between gap-2">
                        <div>
                          <div className="flex items-center gap-1.5 text-[11px] text-[var(--accent-verified)] font-medium">
                            <Award className="w-3.5 h-3.5" />
                            Track Leader
                          </div>
                          <div className="font-semibold text-sm mt-0.5">{item.winner_name}</div>
                          <div className="font-mono-num text-[11px] text-[var(--ink-muted)]">
                            Est: {formatNum(convertMiValue(item.mean_mi_nats, unit), 4)} {uLabel}
                          </div>
                        </div>
                        <div className="text-right">
                          <div className="text-[10px] text-[var(--ink-muted)] uppercase">RMSE</div>
                          <div className="font-mono-num text-base font-semibold text-[var(--accent-primary)]">
                            {formatNum(convertErrorScale(item.rmse_nats, unit), 4)}
                          </div>
                          <div className="text-[10px] text-[var(--ink-muted)]">{eLabel}</div>
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        ) : (
          <div className="surface-card rounded-2xl overflow-hidden shadow-xs">
            <div className="overflow-x-auto">
              <table className="w-full text-sm border-collapse">
                <thead>
                  <tr className="bg-[var(--bg-subtle)] text-[var(--ink-muted)] text-xs border-b border-[var(--border-hairline)]">
                    <th className="py-3 pl-3 sm:pl-4 pr-1.5 sm:pr-2 text-left font-medium w-9 sm:w-12">
                      #
                    </th>
                    <th className="py-3 px-2 sm:px-3 text-left font-medium min-w-[165px] sm:min-w-[205px]">
                      Estimator &amp; Family
                    </th>
                    <th className="py-3 px-3 text-left font-medium hidden sm:table-cell min-w-[165px]">
                      Author / Year
                    </th>
                    <th className="py-3 px-3 text-right font-medium">
                      <button
                        type="button"
                        onClick={() => handleSort("primary")}
                        className="inline-flex items-center gap-1 hover:text-[var(--ink-primary)] cursor-pointer font-semibold text-[var(--ink-primary)] whitespace-nowrap"
                      >
                        {primaryHeaderLabel} ({eLabel})
                        <ArrowUpDown className="w-3 h-3" />
                      </button>
                    </th>
                    <th className="py-3 px-2.5 text-right font-medium hidden md:table-cell">
                      <button
                        type="button"
                        onClick={() => handleSort("models")}
                        className="inline-flex items-center gap-1 hover:text-[var(--ink-primary)] cursor-pointer"
                      >
                        Models
                        <ArrowUpDown className="w-3 h-3 opacity-60" />
                      </button>
                    </th>
                    <th className="py-3 px-2.5 text-right font-medium hidden md:table-cell">
                      <button
                        type="button"
                        onClick={() => handleSort("multi")}
                        className="inline-flex items-center gap-1 hover:text-[var(--ink-primary)] cursor-pointer whitespace-nowrap"
                      >
                        Multi-Idx
                        <ArrowUpDown className="w-3 h-3 opacity-60" />
                      </button>
                    </th>
                    <th className="py-3 px-2.5 text-right font-medium hidden lg:table-cell">
                      <button
                        type="button"
                        onClick={() => handleSort("additive")}
                        className="inline-flex items-center gap-1 hover:text-[var(--ink-primary)] cursor-pointer"
                      >
                        Additive
                        <ArrowUpDown className="w-3 h-3 opacity-60" />
                      </button>
                    </th>
                    <th className="py-3 px-2.5 text-right font-medium hidden lg:table-cell">
                      <button
                        type="button"
                        onClick={() => handleSort("fixed")}
                        className="inline-flex items-center gap-1 hover:text-[var(--ink-primary)] cursor-pointer"
                      >
                        Fixed
                        <ArrowUpDown className="w-3 h-3 opacity-60" />
                      </button>
                    </th>
                    <th className="py-3 px-3 text-right font-medium">
                      <button
                        type="button"
                        onClick={() => handleSort("null")}
                        className="inline-flex items-center gap-1 hover:text-[var(--ink-primary)] cursor-pointer whitespace-nowrap"
                        title="RMSE on pure independence (I = 0) controls"
                      >
                        Null RMSE
                        <ArrowUpDown className="w-3 h-3 opacity-60" />
                      </button>
                    </th>
                    <th className="py-3 px-2.5 text-right font-medium hidden xl:table-cell">
                      <button
                        type="button"
                        onClick={() => handleSort("mae")}
                        className="inline-flex items-center gap-1 hover:text-[var(--ink-primary)] cursor-pointer"
                      >
                        MAE
                        <ArrowUpDown className="w-3 h-3 opacity-60" />
                      </button>
                    </th>
                    <th className="py-3 px-2.5 text-right font-medium hidden xl:table-cell">
                      <button
                        type="button"
                        onClick={() => handleSort("time")}
                        className="inline-flex items-center gap-1 hover:text-[var(--ink-primary)] cursor-pointer whitespace-nowrap"
                        title="Median wall-clock runtime across all 106 ranked datasets (N=20,000, d up to 1,024)"
                      >
                        Time
                        <ArrowUpDown className="w-3 h-3 opacity-60" />
                      </button>
                    </th>
                    <th className="py-3 pl-2 pr-4 text-right font-medium hidden sm:table-cell">
                      Coverage
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-hairline)]">
                  {sortedRows.map((row) => {
                    const isUnsupportedVV =
                      suiteTab === "vector-vector" && !row.vector_vector_supported;
                    const primaryRaw = getPrimaryScoreNats(row, suiteTab, aggregation);
                    const primaryDisp = convertErrorScale(primaryRaw, unit);
                    const nullRaw = getNullRmseForSuite(row, suiteTab);
                    const nullDisp = convertErrorScale(nullRaw, unit);
                    const barPct = isUnsupportedVV
                      ? 0
                      : Math.min(100, (primaryRaw / maxBarScore) * 100);
                    const realRank = isUnsupportedVV ? null : (suiteRankMap[row.method] ?? row.rank);
                    const isTop3 = realRank !== null && realRank <= 3;

                    return (
                      <tr
                        key={row.method}
                        onClick={() => setSelectedMethod(row)}
                        className={`hover:bg-[var(--bg-subtle)]/75 transition-colors cursor-pointer group ${
                          isUnsupportedVV ? "opacity-55" : ""
                        }`}
                      >
                        <td className="py-3.5 pl-3 sm:pl-4 pr-1.5 sm:pr-2 font-mono-num text-xs">
                          <span
                            className={`inline-flex items-center justify-center w-6 h-6 rounded-full font-semibold ${
                              isTop3 && realRank === 1
                                ? "bg-amber-400/20 text-amber-700 dark:text-amber-300"
                                : isTop3 && realRank === 2
                                  ? "bg-slate-400/20 text-slate-700 dark:text-slate-300"
                                  : isTop3 && realRank === 3
                                    ? "bg-orange-400/20 text-orange-700 dark:text-orange-300"
                                    : "text-[var(--ink-muted)]"
                            }`}
                          >
                            {realRank ?? "-"}
                          </span>
                        </td>

                        <td className="py-3.5 px-2 sm:px-3">
                          <div className="flex items-center gap-2">
                            <span
                              className="w-2 h-2 rounded-full shrink-0"
                              style={{ backgroundColor: FAMILY_COLORS[row.family] ?? "#64748b" }}
                            />
                            <a
                              href={routeHref("method", row.method)}
                              onClick={(e) => {
                                e.preventDefault();
                                e.stopPropagation();
                                onNavigate("method", row.method);
                              }}
                              className="font-semibold text-[var(--ink-primary)] hover:text-[var(--accent-primary)] hover:underline transition-colors"
                            >
                              {row.name}
                            </a>
                          </div>
                          <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 mt-0.5 pl-4 text-[11px] text-[var(--ink-muted)]">
                            <span className="font-mono-num">{row.method}</span>
                            <span>·</span>
                            <span>{row.family}</span>
                            {row.origin.toLowerCase().includes("ai-assisted") && (
                              <span className="font-mono-num text-[10px] px-1.5 py-0.5 rounded bg-violet-500/12 text-violet-700 dark:text-violet-300 border border-violet-500/20">
                                AI-assisted
                              </span>
                            )}
                            {row.fresh_delta_nats !== null && (
                              <span
                                className={`font-mono-num text-[10px] px-1.5 py-0.5 rounded border ${
                                  Math.abs(row.fresh_delta_nats) <= 0.02
                                    ? "verified-soft border-emerald-500/25"
                                    : "bg-amber-500/12 text-amber-700 dark:text-amber-300 border-amber-500/25"
                                }`}
                                title={`Fresh-seed generalization check (seed ${row.fresh_seed}): ${formatNum(convertErrorScale(row.fresh_equal_suite_rmse_nats ?? 0, unit), 4)} ${eLabel} vs ${formatNum(convertErrorScale(row.overall_equal_suite_rmse_nats, unit), 4)} ${eLabel} official`}
                              >
                                Fresh Δ {row.fresh_delta_nats >= 0 ? "+" : ""}
                                {formatNum(convertErrorScale(row.fresh_delta_nats, unit), 3)}
                              </span>
                            )}
                          </div>
                          {/* Show author & year inline on mobile screens */}
                          <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 mt-1 pl-4 text-[11px] sm:hidden">
                            <span className="font-medium text-[var(--ink-secondary)]">
                              {row.author}
                            </span>
                            <span className="font-mono-num text-[10px] text-[var(--ink-muted)]">
                              {row.year}
                            </span>
                            {row.author_handle.startsWith("@") ? (
                              <a
                                href={`https://github.com/${row.author_handle.slice(1)}`}
                                target="_blank"
                                rel="noreferrer"
                                onClick={(e) => e.stopPropagation()}
                                className="font-mono-num text-[10px] text-[var(--accent-primary)] hover:underline"
                              >
                                {row.author_handle}
                              </a>
                            ) : row.origin === "Literature Baseline" ||
                              row.author_handle === "literature" ? (
                              <span className="font-mono-num text-[10px] px-1.5 py-0.5 rounded subtle-panel text-[var(--ink-muted)]">
                                Literature
                              </span>
                            ) : (
                              <span className="font-mono-num text-[10px] px-1.5 py-0.5 rounded subtle-panel text-[var(--ink-muted)]">
                                Community
                              </span>
                            )}
                          </div>
                        </td>

                        <td className="py-3.5 px-3 hidden sm:table-cell">
                          <div className="text-xs font-medium text-[var(--ink-primary)]">
                            {row.author}
                          </div>
                          <div className="mt-0.5 flex flex-wrap items-center gap-1.5">
                            <span className="font-mono-num text-[10px] text-[var(--ink-muted)]">
                              {row.year}
                            </span>
                            {row.author_handle.startsWith("@") ? (
                              <a
                                href={`https://github.com/${row.author_handle.slice(1)}`}
                                target="_blank"
                                rel="noreferrer"
                                onClick={(e) => e.stopPropagation()}
                                className="font-mono-num text-[11px] text-[var(--accent-primary)] hover:underline"
                              >
                                {row.author_handle}
                              </a>
                            ) : row.origin === "Literature Baseline" ||
                              row.author_handle === "literature" ? (
                              <span className="font-mono-num text-[10px] px-1.5 py-0.5 rounded subtle-panel text-[var(--ink-muted)]">
                                Literature
                              </span>
                            ) : (
                              <span className="font-mono-num text-[10px] px-1.5 py-0.5 rounded subtle-panel text-[var(--ink-muted)]">
                                Community
                              </span>
                            )}
                          </div>
                        </td>

                        <td className="py-3.5 px-2 sm:px-3 text-right">
                          {isUnsupportedVV ? (
                            <span className="font-mono-num text-xs px-2 py-0.5 rounded subtle-panel text-[var(--ink-muted)]">
                              Scalar-Y only
                            </span>
                          ) : (
                            <div className="inline-flex flex-col items-end min-w-[74px] sm:min-w-[96px]">
                              <span className="font-mono-num font-semibold text-[var(--ink-primary)]">
                                {formatNum(primaryDisp, 4)}
                              </span>
                              <div className="w-16 sm:w-24 h-1.5 rounded-full bg-[var(--bg-subtle)] mt-1 overflow-hidden">
                                <div
                                  className="h-full rounded-full"
                                  style={{
                                    width: `${barPct}%`,
                                    backgroundColor:
                                      realRank === 1
                                        ? "var(--accent-verified)"
                                        : "var(--accent-primary)",
                                    opacity: 0.78,
                                  }}
                                />
                              </div>
                            </div>
                          )}
                        </td>

                        <td className="py-3.5 px-2.5 text-right font-mono-num text-xs text-[var(--ink-secondary)] hidden md:table-cell">
                          {formatNum(convertErrorScale(row.models_rmse_nats, unit), 4)}
                        </td>
                        <td className="py-3.5 px-2.5 text-right font-mono-num text-xs text-[var(--ink-secondary)] hidden md:table-cell">
                          {formatNum(convertErrorScale(row.multi_index_rmse_nats, unit), 4)}
                        </td>
                        <td className="py-3.5 px-2.5 text-right font-mono-num text-xs text-[var(--ink-secondary)] hidden lg:table-cell">
                          {formatNum(convertErrorScale(row.additive_rmse_nats, unit), 4)}
                        </td>
                        <td className="py-3.5 px-2.5 text-right font-mono-num text-xs text-[var(--ink-secondary)] hidden lg:table-cell">
                          {formatNum(convertErrorScale(row.fixed_rmse_nats, unit), 4)}
                        </td>

                        <td className="py-3.5 px-3 text-right font-mono-num text-xs">
                          {isUnsupportedVV ? (
                            <span className="text-[var(--ink-muted)]">-</span>
                          ) : (
                            <span
                              className={`inline-flex px-2 py-0.5 rounded-md font-medium ${
                                nullRaw >= 0.05
                                  ? "bg-red-500/12 text-red-700 dark:text-red-400"
                                  : nullRaw >= 0.01
                                    ? "bg-amber-500/12 text-amber-700 dark:text-amber-400"
                                    : "verified-soft"
                              }`}
                            >
                              {formatNum(nullDisp, 4)}
                            </span>
                          )}
                        </td>

                        <td className="py-3.5 px-2.5 text-right font-mono-num text-xs text-[var(--ink-muted)] hidden xl:table-cell">
                          {formatNum(convertErrorScale(row.overall_equal_suite_mae_nats, unit), 4)}
                        </td>

                        <td className="py-3.5 px-2.5 text-right font-mono-num text-xs text-[var(--ink-muted)] hidden xl:table-cell whitespace-nowrap">
                          {row.wall_time_s !== null ? `${row.wall_time_s.toFixed(1)}s` : "-"}
                        </td>

                        <td className="py-3.5 pl-2 pr-4 text-right hidden sm:table-cell">
                          {suiteTab === "vector-vector" ? (
                            row.vector_vector_supported ? (
                              <div className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--accent-verified)]">
                                <CheckCircle2 className="w-3.5 h-3.5" />
                                <span>
                                  {row.vector_vector_count}/{data.meta.vector_coverage_expected}
                                </span>
                              </div>
                            ) : (
                              <span className="text-[11px] text-[var(--ink-muted)]">N/A</span>
                            )
                          ) : (
                            <div className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--accent-verified)]">
                              <CheckCircle2 className="w-3.5 h-3.5" />
                              <span>
                                {row.coverage_count}/{row.coverage_expected}
                              </span>
                            </div>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="px-4 py-3 bg-[var(--bg-subtle)] border-t border-[var(--border-hairline)] flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs text-[var(--ink-muted)]">
              <div className="flex items-center gap-2">
                <Sparkles className="w-3.5 h-3.5 text-[var(--accent-primary)] shrink-0" />
                <span>
                  Click any row to see per-case scores, assumptions, limits, and paper reference.
                  Lower RMSE is better.
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-3 font-mono-num">
                <a
                  href={assetHref("data/leaderboard.csv")}
                  download
                  className="inline-flex items-center gap-1 text-[var(--accent-primary)] hover:underline"
                >
                  <Download className="w-3 h-3" />
                  CSV
                </a>
                <a
                  href={assetHref("data/benchmark-data.json")}
                  download
                  className="inline-flex items-center gap-1 text-[var(--accent-primary)] hover:underline"
                >
                  <Download className="w-3 h-3" />
                  JSON
                </a>
                <span>· 2 replicates/condition · Seeds 41 &amp; 57</span>
              </div>
            </div>
          </div>
        )}

        {suiteTab !== "vector-low-dim" && suiteTab !== "vector-vector" && (
        <>
        {/* Historical Performance Across the Ages (visible right on the main page!) */}
        <div className="surface-card rounded-2xl p-5 sm:p-6">
          <HistoryChart
            points={data.historical_points}
            unit={unit}
            compact
            onSelectMethod={(mId) => {
              const found = data.leaderboard.find((m) => m.method === mId);
              if (found) setSelectedMethod(found);
            }}
          />
        </div>

        {/* Quick Scientific Takeaways Callout */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-1">
          <div className="surface-card rounded-xl p-4 space-y-1.5">
            <div className="text-xs font-semibold uppercase tracking-wide text-[var(--accent-primary)]">
              Why Null Checks Matter
            </div>
            <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">
              At <MathTex latex="d_x = 1{,}024" />, Cartesian histograms give almost every row its
              own bin and report <MathTex latex="\ln 2 \approx 0.693" /> nats on pure noise. Raw
              Gaussian covariance also adds <MathTex latex="+0.026" /> nats of finite-sample bias.
            </p>
          </div>
          <div className="surface-card rounded-xl p-4 space-y-1.5">
            <div className="text-xs font-semibold uppercase tracking-wide text-[var(--accent-verified)]">
              Different Suites, Different Leaders
            </div>
            <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">
              <span className="font-mono-num">partitioned-copula</span> leads Fitted Models (
              {formatNum(convertErrorScale(0.1609, unit), 3)}) and Additive Noise (
              {formatNum(convertErrorScale(0.2022, unit), 3)}).{" "}
              <span className="font-mono-num">gaussian-flow</span> leads Fixed-Width Sparsity (
              {formatNum(convertErrorScale(0.2619, unit), 3)}) and nonlinear shears.
            </p>
          </div>
          <div className="surface-card rounded-xl p-4 space-y-1.5">
            <div className="text-xs font-semibold uppercase tracking-wide text-amber-700 dark:text-amber-400">
              Hard Open Cases to Beat
            </div>
            <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">
              <span className="font-mono-num">rare-labels</span> (0.0592 nats hidden in rare
              events) and <span className="font-mono-num">local-copulas</span> (opposing ±0.85
              local correlations) are still wide open for new community or AI-agent estimators.
            </p>
          </div>
        </div>
        </>
        )}
      </section>

      <MethodDrawer
        entry={selectedMethod}
        cases={data.benchmarks.fitted_model_cases}
        fittedRow={selectedMethod ? data.fitted_matrix[selectedMethod.method] : undefined}
        paper={selectedMethod ? papersById[selectedMethod.paper_id] : undefined}
        unit={unit}
        onClose={() => setSelectedMethod(null)}
        onNavigate={onNavigate}
      />
    </div>
  );
}
