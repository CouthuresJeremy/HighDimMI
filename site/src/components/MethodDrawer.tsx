import { ExternalLink, ShieldCheck, X } from "lucide-react";
import type { BenchmarkCaseMeta, FittedCell, LeaderboardEntry, PageId, PaperEntry, UnitMode } from "../types";
import { MathTex } from "./MathTex";
import { routeHref } from "../utils/routes";
import {
  FAMILY_COLORS,
  convertErrorScale,
  convertMiValue,
  errorUnitLabel,
  formatNum,
  formatSigned,
  unitLabel,
} from "../utils/metrics";

interface MethodDrawerProps {
  entry: LeaderboardEntry | null;
  cases: BenchmarkCaseMeta[];
  fittedRow: Record<string, FittedCell> | undefined;
  paper: PaperEntry | undefined;
  unit: UnitMode;
  onClose: () => void;
  onNavigate?: (page: PageId, methodId?: string) => void;
}

export function MethodDrawer({
  entry,
  cases,
  fittedRow,
  paper,
  unit,
  onClose,
  onNavigate,
}: MethodDrawerProps) {
  if (!entry) return null;

  const uLabel = unitLabel(unit);
  const eLabel = errorUnitLabel(unit);

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/40 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl h-full overflow-y-auto surface-card border-l shadow-2xl p-6 sm:p-8 flex flex-col gap-6"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-[var(--border-hairline)] pb-5">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <span
                className="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium text-white"
                style={{ backgroundColor: FAMILY_COLORS[entry.family] ?? "#475569" }}
              >
                {entry.family}
              </span>
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-500/12 text-[var(--accent-verified)]">
                <ShieldCheck className="w-3 h-3" />
                Verified by {entry.verified_by}
              </span>
              <span className="font-mono-num text-[11px] px-2 py-0.5 rounded subtle-panel text-[var(--ink-secondary)]">
                {entry.origin}
              </span>
            </div>
            <h2 className="font-editorial text-2xl sm:text-3xl font-semibold tracking-tight">
              {entry.name}
            </h2>
            <p className="font-mono-num text-xs text-[var(--ink-muted)]">
              author: <span className="text-[var(--ink-primary)]">{entry.author}</span>
              {entry.author_handle.startsWith("@") ? ` (${entry.author_handle})` : ""} · id:{" "}
              <code>{entry.method}</code> · {entry.supported_shapes}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close method details"
            className="p-2 rounded-md subtle-panel hover:border-[var(--accent-primary)] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Summary KPI strip */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div className="p-3 rounded-lg subtle-panel">
            <div className="text-[11px] text-[var(--ink-muted)]">Equal-Suite RMSE</div>
            <div className="font-mono-num text-lg font-semibold mt-0.5">
              {formatNum(convertErrorScale(entry.overall_equal_suite_rmse_nats, unit), 4)}
            </div>
            <div className="text-[10px] text-[var(--ink-muted)]">
              {eLabel} · Rank #{entry.rank}
            </div>
          </div>
          <div className="p-3 rounded-lg subtle-panel">
            <div className="text-[11px] text-[var(--ink-muted)]">Geom. Mean RMSE</div>
            <div className="font-mono-num text-lg font-semibold mt-0.5">
              {formatNum(convertErrorScale(entry.overall_geom_mean_rmse_nats, unit), 4)}
            </div>
            <div className="text-[10px] text-[var(--ink-muted)]">{eLabel} (4 suites)</div>
          </div>
          <div className="p-3 rounded-lg subtle-panel">
            <div className="text-[11px] text-[var(--ink-muted)]">
              Null RMSE (<MathTex latex="I = 0" />)
            </div>
            <div
              className={`font-mono-num text-lg font-semibold mt-0.5 ${
                entry.overall_null_rmse_nats >= 0.05
                  ? "text-red-600 dark:text-red-400"
                  : entry.overall_null_rmse_nats >= 0.01
                    ? "text-amber-600 dark:text-amber-400"
                    : "text-[var(--accent-verified)]"
              }`}
            >
              {formatNum(convertErrorScale(entry.overall_null_rmse_nats, unit), 4)}
            </div>
            <div className="text-[10px] text-[var(--ink-muted)]">{eLabel}</div>
          </div>
          <div className="p-3 rounded-lg subtle-panel">
            <div className="text-[11px] text-[var(--ink-muted)]">Coverage</div>
            <div className="font-mono-num text-lg font-semibold mt-0.5">
              {entry.coverage_count}/{entry.coverage_expected}
            </div>
            <div className="text-[10px] text-[var(--ink-muted)]">
              {entry.wall_time_s !== null ? `Median ${entry.wall_time_s.toFixed(1)}s/ds` : "100% wide suites"}
            </div>
          </div>
        </div>

        {entry.fresh_equal_suite_rmse_nats !== null && entry.fresh_delta_nats !== null && (
          <div className="px-3.5 py-2.5 rounded-lg border border-emerald-500/25 bg-emerald-500/5 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-medium text-[var(--ink-primary)]">
              Fresh-Seed Generalization (seed{" "}
              <span className="font-mono-num">{entry.fresh_seed}</span>)
            </span>
            <span className="font-mono-num text-[var(--ink-secondary)]">
              {formatNum(convertErrorScale(entry.fresh_equal_suite_rmse_nats, unit), 4)} {eLabel}{" "}
              <span
                className={
                  Math.abs(entry.fresh_delta_nats) <= 0.02
                    ? "text-[var(--accent-verified)] font-semibold"
                    : "text-amber-700 dark:text-amber-400 font-semibold"
                }
              >
                ({formatSigned(convertErrorScale(entry.fresh_delta_nats, unit), 4)})
              </span>
            </span>
          </div>
        )}

        {/* Scientific notes */}
        <div className="space-y-3 text-sm leading-relaxed text-[var(--ink-secondary)]">
          <p className="text-[var(--ink-primary)]">{entry.summary}</p>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="p-3.5 rounded-lg border border-emerald-500/25 bg-emerald-500/5">
              <div className="text-xs font-semibold text-[var(--accent-verified)] uppercase tracking-wide mb-1">
                Strengths
              </div>
              <p className="text-xs leading-relaxed">{entry.strengths}</p>
            </div>
            <div className="p-3.5 rounded-lg border border-amber-500/25 bg-amber-500/5">
              <div className="text-xs font-semibold text-amber-700 dark:text-amber-400 uppercase tracking-wide mb-1">
                Known Limitations
              </div>
              <p className="text-xs leading-relaxed">{entry.limitations}</p>
            </div>
          </div>
          <div className="p-3.5 rounded-lg subtle-panel">
            <div className="text-xs font-semibold text-[var(--ink-primary)] uppercase tracking-wide mb-1">
              Key Assumptions
            </div>
            <p className="text-xs leading-relaxed">{entry.assumptions}</p>
          </div>
        </div>

        {/* Fitted-model case table */}
        {fittedRow && (
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold">
                Fitted-Model Suite Breakdown (<MathTex latex="N = 20{,}000,\; d_x = 1{,}024" />)
              </h3>
              <span className="text-[11px] font-mono-num text-[var(--ink-muted)]">
                Estimates in {unit === "linfoot" ? <MathTex latex="\rho_I" /> : uLabel} · RMSE in{" "}
                {eLabel}
              </span>
            </div>
            <div className="overflow-x-auto rounded-lg border border-[var(--border-hairline)]">
              <table className="w-full text-xs">
                <thead className="bg-[var(--bg-subtle)] text-[var(--ink-muted)] text-left">
                  <tr>
                    <th className="py-2 px-3 font-medium">Case</th>
                    <th className="py-2 px-2.5 text-right font-medium">Truth ({uLabel})</th>
                    <th className="py-2 px-2.5 text-right font-medium">Mean Est.</th>
                    <th className="py-2 px-2.5 text-right font-medium">Rel. Bias</th>
                    <th className="py-2 px-3 text-right font-medium">RMSE ({eLabel})</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-hairline)]">
                  {cases.map((c) => {
                    const cell = fittedRow[c.id];
                    if (!cell) return null;
                    const truthDisp = convertMiValue(cell.true_mi_nats, unit);
                    const estDisp = convertMiValue(cell.mean_mi_nats, unit);
                    const rmseDisp = convertErrorScale(cell.rmse_nats, unit);
                    return (
                      <tr key={c.id} className="hover:bg-[var(--bg-subtle)]/60">
                        <td className="py-2 px-3 font-medium text-[var(--ink-primary)]">{c.name}</td>
                        <td className="py-2 px-2.5 text-right font-mono-num text-[var(--ink-muted)]">
                          {formatNum(truthDisp, 4)}
                        </td>
                        <td className="py-2 px-2.5 text-right font-mono-num">
                          {formatNum(estDisp, 4)}
                        </td>
                        <td className="py-2 px-2.5 text-right font-mono-num">
                          {cell.signed_rel_error_pct === null
                            ? `${formatSigned(convertErrorScale(cell.bias_nats, unit), 4)} ${eLabel}`
                            : `${formatSigned(cell.signed_rel_error_pct, 1)}%`}
                        </td>
                        <td className="py-2 px-3 text-right font-mono-num font-medium">
                          {formatNum(rmseDisp, 4)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Provenance & Links */}
        <div className="pt-3 border-t border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-3 text-xs text-[var(--ink-muted)]">
          <div className="flex flex-wrap items-center gap-3">
            <a
              href={routeHref("method", entry.method)}
              onClick={(e) => {
                if (onNavigate) {
                  e.preventDefault();
                  onClose();
                  onNavigate("method", entry.method);
                }
              }}
              className="text-[var(--accent-primary)] hover:underline font-medium"
            >
              Open full method page
            </a>
            <span>·</span>
            <span>
              Source: <code className="text-[var(--ink-secondary)]">{entry.code_path}</code>
            </span>
          </div>
          {paper && (
            <a
              href={paper.url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-[var(--accent-primary)] hover:underline font-medium"
            >
              Reference: {paper.authors.split(",")[0]} ({paper.year})
              <ExternalLink className="w-3 h-3" />
            </a>
          )}
        </div>
      </div>
    </div>
  );
}
