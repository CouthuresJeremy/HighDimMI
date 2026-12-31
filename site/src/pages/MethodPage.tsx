import { ArrowLeft, ExternalLink, ShieldCheck } from "lucide-react";
import type { BenchmarkPayload, PageId, UnitMode } from "../types";
import {
  FAMILY_COLORS,
  convertErrorScale,
  convertMiValue,
  errorUnitLabel,
  formatNum,
  formatSigned,
  unitLabel,
} from "../utils/metrics";
import { routeHref } from "../utils/routes";
import { MathTex } from "../components/MathTex";

interface MethodPageProps {
  data: BenchmarkPayload;
  methodId: string;
  unit: UnitMode;
  onChangeUnit: (u: UnitMode) => void;
  onNavigate: (page: PageId, methodId?: string) => void;
}

export function MethodPage({
  data,
  methodId,
  unit,
  onChangeUnit,
  onNavigate,
}: MethodPageProps) {
  const entry = data.leaderboard.find((m) => m.method === methodId);

  if (!entry) {
    return (
      <div className="surface-card rounded-2xl p-8 max-w-2xl mx-auto space-y-4">
        <h1 className="font-editorial text-2xl font-semibold">Estimator not found</h1>
        <p className="text-sm text-[var(--ink-secondary)]">
          No benchmarked estimator matches <code>{methodId}</code>.
        </p>
        <a
          href={routeHref("leaderboard")}
          onClick={(e) => {
            e.preventDefault();
            onNavigate("leaderboard");
          }}
          className="inline-flex items-center gap-1.5 text-sm font-medium text-[var(--accent-primary)] hover:underline"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Leaderboard
        </a>
      </div>
    );
  }

  const fittedRow = data.fitted_matrix[entry.method];
  const multiRow = data.multi_index_matrix[entry.method];
  const vectorRow = data.vector_vector_matrix[entry.method];
  const paper = data.literature.papers.find((p) => p.id === entry.paper_id);
  const peerMethods = data.leaderboard.filter(
    (m) => m.family === entry.family && m.method !== entry.method
  );

  const uLabel = unitLabel(unit);
  const eLabel = errorUnitLabel(unit);

  return (
    <div className="space-y-8 max-w-5xl mx-auto">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <a
          href={routeHref("leaderboard")}
          onClick={(e) => {
            e.preventDefault();
            onNavigate("leaderboard");
          }}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--ink-secondary)] hover:text-[var(--accent-primary)]"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          Back to Leaderboard
        </a>

        <div className="flex items-center gap-1 p-1 rounded-lg subtle-panel text-xs">
          {(["nats", "bits", "linfoot"] as UnitMode[]).map((u) => (
            <button
              key={u}
              type="button"
              onClick={() => onChangeUnit(u)}
              className={`px-2.5 py-1 rounded font-medium cursor-pointer ${
                unit === u
                  ? "surface-card text-[var(--accent-primary)]"
                  : "text-[var(--ink-muted)]"
              }`}
            >
              {u === "linfoot" ? <MathTex latex="\rho_I" /> : <span className="font-mono-num">{u}</span>}
            </button>
          ))}
        </div>
      </div>

      {/* Header card */}
      <header className="surface-card rounded-2xl p-6 sm:p-8 space-y-5">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium text-white"
            style={{ backgroundColor: FAMILY_COLORS[entry.family] ?? "#475569" }}
          >
            {entry.family}
          </span>
          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium verified-soft">
            <ShieldCheck className="w-3.5 h-3.5" />
            Verified by {entry.verified_by}
          </span>
          <span className="font-mono-num text-xs px-2 py-0.5 rounded subtle-panel text-[var(--ink-secondary)]">
            {entry.year} · Rank #{entry.rank} of {data.meta.method_count}
          </span>
        </div>

        <div className="space-y-2">
          <h1 className="font-editorial text-3xl sm:text-4xl font-medium tracking-tight">
            {entry.name}
          </h1>
          <p className="text-xs font-mono-num text-[var(--ink-muted)]">
            Registry ID: <code className="text-[var(--ink-primary)]">{entry.method}</code> ·
            Author: <span className="text-[var(--ink-primary)]">{entry.author}</span>
            {entry.author_handle.startsWith("@") ? ` (${entry.author_handle})` : ""} ·{" "}
            {entry.supported_shapes}
          </p>
          <p className="text-sm sm:text-base text-[var(--ink-secondary)] leading-relaxed pt-1">
            {entry.summary}
          </p>
        </div>

        {/* KPI Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 pt-2">
          {[
            {
              label: "Equal-Suite RMSE",
              val: formatNum(convertErrorScale(entry.overall_equal_suite_rmse_nats, unit), 4),
              sub: eLabel,
            },
            {
              label: "Geom. Mean RMSE",
              val: formatNum(convertErrorScale(entry.overall_geom_mean_rmse_nats, unit), 4),
              sub: eLabel,
            },
            {
              label: "Fitted Models",
              val: formatNum(convertErrorScale(entry.models_rmse_nats, unit), 4),
              sub: eLabel,
            },
            {
              label: "Hard & Multi-Idx",
              val: formatNum(convertErrorScale(entry.multi_index_rmse_nats, unit), 4),
              sub: eLabel,
            },
            {
              label: "Additive Noise",
              val: formatNum(convertErrorScale(entry.additive_rmse_nats, unit), 4),
              sub: eLabel,
            },
            {
              label: "Fixed Width",
              val: formatNum(convertErrorScale(entry.fixed_rmse_nats, unit), 4),
              sub: eLabel,
            },
            {
              label: "Vector-Vector",
              val:
                entry.vector_vector_rmse_nats !== null
                  ? formatNum(convertErrorScale(entry.vector_vector_rmse_nats, unit), 4)
                  : "Scalar-Y",
              sub:
                entry.vector_vector_rmse_nats !== null
                  ? `${eLabel} (16-D Y)`
                  : "1-D Y only",
            },
            {
              label: "Null RMSE (I=0)",
              val: formatNum(convertErrorScale(entry.overall_null_rmse_nats, unit), 4),
              sub: `${entry.coverage_count}/${entry.coverage_expected} core`,
            },
          ].map((k) => (
            <div key={k.label} className="p-3 rounded-xl subtle-panel">
              <div className="text-[11px] text-[var(--ink-muted)]">{k.label}</div>
              <div className="font-mono-num text-base font-semibold mt-0.5">{k.val}</div>
              <div className="text-[10px] text-[var(--ink-muted)]">{k.sub}</div>
            </div>
          ))}
        </div>

        {/* Strengths, Limitations, Assumptions */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2 text-xs leading-relaxed">
          <div className="p-4 rounded-xl border border-emerald-500/25 bg-emerald-500/5 space-y-1">
            <div className="font-semibold text-[var(--accent-verified)] uppercase tracking-wide">
              Strengths
            </div>
            <p className="text-[var(--ink-secondary)]">{entry.strengths}</p>
          </div>
          <div className="p-4 rounded-xl border border-amber-500/25 bg-amber-500/5 space-y-1">
            <div className="font-semibold text-amber-700 dark:text-amber-400 uppercase tracking-wide">
              Known Limitations
            </div>
            <p className="text-[var(--ink-secondary)]">{entry.limitations}</p>
          </div>
          <div className="p-4 rounded-xl subtle-panel space-y-1">
            <div className="font-semibold text-[var(--ink-primary)] uppercase tracking-wide">
              Key Assumptions
            </div>
            <p className="text-[var(--ink-secondary)]">{entry.assumptions}</p>
          </div>
        </div>

        <div className="pt-3 border-t border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-3 text-xs">
          <a
            href={`https://github.com/CouthuresJeremy/HighDimMI/blob/main/${entry.code_path}`}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 font-mono-num text-[var(--ink-secondary)] hover:text-[var(--accent-primary)]"
          >
            Source: {entry.code_path}
            <ExternalLink className="w-3 h-3 opacity-60" />
          </a>
          {paper && (
            <a
              href={paper.url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-[var(--accent-primary)] hover:underline font-medium"
            >
              Reference: {paper.authors} ({paper.year})
              <ExternalLink className="w-3 h-3" />
            </a>
          )}
        </div>
      </header>

      {/* Fitted-model 9-case table */}
      {fittedRow && (
        <section className="surface-card rounded-2xl overflow-hidden">
          <div className="px-5 py-3.5 bg-[var(--bg-subtle)] border-b border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-editorial text-xl font-semibold">
              Fitted-Model Results (<MathTex latex="N = 20{,}000,\; d_x = 1{,}024" />)
            </h2>
            <span className="font-mono-num text-xs text-[var(--ink-muted)]">
              Estimates in {uLabel} · RMSE in {eLabel}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="border-b border-[var(--border-hairline)] text-[var(--ink-muted)] text-left">
                <tr>
                  <th className="py-2.5 px-4 font-medium">Case</th>
                  <th className="py-2.5 px-3 text-right font-medium">True MI ({uLabel})</th>
                  <th className="py-2.5 px-3 text-right font-medium">Mean Estimate</th>
                  <th className="py-2.5 px-3 text-right font-medium">Replicates</th>
                  <th className="py-2.5 px-3 text-right font-medium">Signed Rel. Bias</th>
                  <th className="py-2.5 px-4 text-right font-medium">RMSE ({eLabel})</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {data.benchmarks.fitted_model_cases.map((c) => {
                  const cell = fittedRow[c.id];
                  if (!cell) return null;
                  return (
                    <tr key={c.id} className="hover:bg-[var(--bg-subtle)]/50">
                      <td className="py-2.5 px-4">
                        <div className="font-semibold text-[var(--ink-primary)]">{c.name}</div>
                        <div className="font-mono-num text-[10px] text-[var(--ink-muted)]">
                          {c.id}
                        </div>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num text-[var(--ink-muted)]">
                        {formatNum(convertMiValue(cell.true_mi_nats, unit), 4)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num font-medium">
                        {formatNum(convertMiValue(cell.mean_mi_nats, unit), 4)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num text-[var(--ink-muted)]">
                        [
                        {cell.replicates
                          .map((r) => formatNum(convertMiValue(r, unit), 3))
                          .join(", ")}
                        ]
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num">
                        {cell.signed_rel_error_pct === null
                          ? `${formatSigned(convertErrorScale(cell.bias_nats, unit), 4)} ${eLabel}`
                          : `${formatSigned(cell.signed_rel_error_pct, 1)}%`}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono-num font-semibold">
                        {formatNum(convertErrorScale(cell.rmse_nats, unit), 4)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Hard & Multi-Index 9-case table */}
      {multiRow && (
        <section className="surface-card rounded-2xl overflow-hidden">
          <div className="px-5 py-3.5 bg-[var(--bg-subtle)] border-b border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-editorial text-xl font-semibold">
              Hard &amp; Multi-Index Results (<MathTex latex="N = 20{,}000,\; d_x = 1{,}024" />)
            </h2>
            <span className="font-mono-num text-xs text-[var(--ink-muted)]">
              Estimates in {uLabel} · RMSE in {eLabel}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="border-b border-[var(--border-hairline)] text-[var(--ink-muted)] text-left">
                <tr>
                  <th className="py-2.5 px-4 font-medium">Case</th>
                  <th className="py-2.5 px-3 text-right font-medium">True MI ({uLabel})</th>
                  <th className="py-2.5 px-3 text-right font-medium">Mean Estimate</th>
                  <th className="py-2.5 px-3 text-right font-medium">Replicates</th>
                  <th className="py-2.5 px-3 text-right font-medium">Signed Rel. Bias</th>
                  <th className="py-2.5 px-4 text-right font-medium">RMSE ({eLabel})</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {data.benchmarks.multi_index_cases.map((c) => {
                  const cell = multiRow[c.id];
                  if (!cell) return null;
                  return (
                    <tr key={c.id} className="hover:bg-[var(--bg-subtle)]/50">
                      <td className="py-2.5 px-4">
                        <div className="font-semibold text-[var(--ink-primary)]">{c.name}</div>
                        <div className="font-mono-num text-[10px] text-[var(--ink-muted)]">
                          {c.id}
                        </div>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num text-[var(--ink-muted)]">
                        {formatNum(convertMiValue(cell.true_mi_nats, unit), 4)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num font-medium">
                        {formatNum(convertMiValue(cell.mean_mi_nats, unit), 4)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num text-[var(--ink-muted)]">
                        [
                        {cell.replicates
                          .map((r) => formatNum(convertMiValue(r, unit), 3))
                          .join(", ")}
                        ]
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num">
                        {cell.signed_rel_error_pct === null
                          ? `${formatSigned(convertErrorScale(cell.bias_nats, unit), 4)} ${eLabel}`
                          : `${formatSigned(cell.signed_rel_error_pct, 1)}%`}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono-num font-semibold">
                        {formatNum(convertErrorScale(cell.rmse_nats, unit), 4)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Vector-Vector 8-case table */}
      {vectorRow ? (
        <section className="surface-card rounded-2xl overflow-hidden">
          <div className="px-5 py-3.5 bg-[var(--bg-subtle)] border-b border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-editorial text-xl font-semibold">
              Vector-Vector Track Results (
              <MathTex latex="N = 20{,}000,\; d_x = 1{,}024,\; d_y = 16" />)
            </h2>
            <span className="font-mono-num text-xs text-[var(--ink-muted)]">
              Estimates in {uLabel} · RMSE in {eLabel}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="border-b border-[var(--border-hairline)] text-[var(--ink-muted)] text-left">
                <tr>
                  <th className="py-2.5 px-4 font-medium">Case</th>
                  <th className="py-2.5 px-3 text-right font-medium">True MI ({uLabel})</th>
                  <th className="py-2.5 px-3 text-right font-medium">Mean Estimate</th>
                  <th className="py-2.5 px-3 text-right font-medium">Replicates</th>
                  <th className="py-2.5 px-3 text-right font-medium">Signed Rel. Bias</th>
                  <th className="py-2.5 px-4 text-right font-medium">RMSE ({eLabel})</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {data.benchmarks.vector_vector_cases.map((c) => {
                  const cell = vectorRow[c.id];
                  if (!cell) return null;
                  return (
                    <tr key={c.id} className="hover:bg-[var(--bg-subtle)]/50">
                      <td className="py-2.5 px-4">
                        <div className="font-semibold text-[var(--ink-primary)]">{c.name}</div>
                        <div className="font-mono-num text-[10px] text-[var(--ink-muted)]">
                          {c.id}
                        </div>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num text-[var(--ink-muted)]">
                        {formatNum(convertMiValue(cell.true_mi_nats, unit), 4)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num font-medium">
                        {formatNum(convertMiValue(cell.mean_mi_nats, unit), 4)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num text-[var(--ink-muted)]">
                        [
                        {cell.replicates
                          .map((r) => formatNum(convertMiValue(r, unit), 3))
                          .join(", ")}
                        ]
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num">
                        {cell.signed_rel_error_pct === null
                          ? `${formatSigned(convertErrorScale(cell.bias_nats, unit), 4)} ${eLabel}`
                          : `${formatSigned(cell.signed_rel_error_pct, 1)}%`}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono-num font-semibold">
                        {formatNum(convertErrorScale(cell.rmse_nats, unit), 4)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      ) : (
        <section className="surface-card rounded-2xl p-5 text-xs text-[var(--ink-secondary)]">
          <strong>Vector-Vector Track (<MathTex latex="d_y = 16" />):</strong>{" "}
          {entry.name} is designed strictly for scalar targets (<MathTex latex="d_y = 1" />), so it
          is not evaluated on the Vector-Vector track. Its Overall ranking across the 4 core
          vector-scalar suites is unaffected.
        </section>
      )}

      {/* Noise sweeps compact summary */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="surface-card rounded-2xl overflow-hidden">
          <div className="px-5 py-3 bg-[var(--bg-subtle)] border-b border-[var(--border-hairline)]">
            <h2 className="font-semibold text-sm">
              Additive Noise Sweep (<MathTex latex="d_x: 16 \to 1{,}024" />)
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="border-b border-[var(--border-hairline)] text-[var(--ink-muted)] text-left">
                <tr>
                  <th className="py-2 px-3 font-medium">Channel (Truth)</th>
                  <th className="py-2 px-2 text-right font-mono-num">16</th>
                  <th className="py-2 px-2 text-right font-mono-num">64</th>
                  <th className="py-2 px-2 text-right font-mono-num">256</th>
                  <th className="py-2 px-3 text-right font-mono-num">1,024</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {data.benchmarks.noise_channels.map((ch) => {
                  const pts = data.additive_curves[ch.id]?.[entry.method] ?? [];
                  return (
                    <tr key={ch.id}>
                      <td className="py-2 px-3 font-medium">
                        {ch.name}{" "}
                        <span className="font-mono-num text-[10px] text-[var(--ink-muted)]">
                          ({formatNum(convertMiValue(ch.true_mi_nats, unit), 3)})
                        </span>
                      </td>
                      {pts.map((pt) => (
                        <td
                          key={pt.x_features}
                          className="py-2 px-2 text-right font-mono-num text-[var(--ink-secondary)]"
                        >
                          {formatNum(convertMiValue(pt.mean_mi_nats, unit), 3)}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        <div className="surface-card rounded-2xl overflow-hidden">
          <div className="px-5 py-3 bg-[var(--bg-subtle)] border-b border-[var(--border-hairline)]">
            <h2 className="font-semibold text-sm">
              Fixed-Width Sparsity (<MathTex latex="d_x = 1{,}024,\; k: 1{,}024 \to 1" />)
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="border-b border-[var(--border-hairline)] text-[var(--ink-muted)] text-left">
                <tr>
                  <th className="py-2 px-3 font-medium">Channel</th>
                  <th className="py-2 px-1.5 text-right font-mono-num">1024</th>
                  <th className="py-2 px-1.5 text-right font-mono-num">256</th>
                  <th className="py-2 px-1.5 text-right font-mono-num">64</th>
                  <th className="py-2 px-1.5 text-right font-mono-num">16</th>
                  <th className="py-2 px-3 text-right font-mono-num">1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {data.benchmarks.noise_channels
                  .filter((c) => c.id !== "independent")
                  .map((ch) => {
                    const pts = data.fixed_curves[ch.id]?.[entry.method] ?? [];
                    const byK = Object.fromEntries(pts.map((p) => [p.informative_features, p]));
                    return (
                      <tr key={ch.id}>
                        <td className="py-2 px-3 font-medium">{ch.name}</td>
                        {[1024, 256, 64, 16, 1].map((k) => (
                          <td
                            key={k}
                            className="py-2 px-1.5 text-right font-mono-num text-[var(--ink-secondary)]"
                          >
                            {byK[k] ? formatNum(convertMiValue(byK[k].mean_mi_nats, unit), 3) : "-"}
                          </td>
                        ))}
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Related methods in same family */}
      {peerMethods.length > 0 && (
        <section className="space-y-3">
          <h2 className="font-editorial text-xl font-semibold">
            Other {entry.family} Estimators
          </h2>
          <div className="flex flex-wrap gap-2">
            {peerMethods.map((m) => (
              <a
                key={m.method}
                href={routeHref("method", m.method)}
                onClick={(e) => {
                  e.preventDefault();
                  onNavigate("method", m.method);
                }}
                className="px-3 py-1.5 rounded-lg surface-card text-xs font-medium hover:border-[var(--accent-primary)] transition-colors"
              >
                {m.name}{" "}
                <span className="font-mono-num text-[var(--ink-muted)]">
                  (#{m.rank} · {formatNum(convertErrorScale(m.overall_equal_suite_rmse_nats, unit), 3)})
                </span>
              </a>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
