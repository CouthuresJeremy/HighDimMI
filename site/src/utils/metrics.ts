import type { AggregationMode, LeaderboardEntry, SuiteTab, UnitMode } from "../types";

export const LN2 = Math.LN2;

export function linfootRho(miNats: number): number {
  if (miNats === 0) return 0;
  const mag = Math.sqrt(Math.max(0, 1 - Math.exp(-2 * Math.abs(miNats))));
  return miNats >= 0 ? mag : -mag;
}

export function convertMiValue(miNats: number, unit: UnitMode): number {
  if (unit === "bits") return miNats / LN2;
  if (unit === "linfoot") return linfootRho(miNats);
  return miNats;
}

/**
 * Convert an error (RMSE/MAE/Bias in nats) for display:
 * - nats: raw nats
 * - bits: divided by ln(2)
 * - linfoot: shows equivalent error in nats with a note, or Linfoot difference when comparing estimates directly.
 */
export function convertErrorScale(errNats: number, unit: UnitMode): number {
  if (unit === "bits") return errNats / LN2;
  return errNats;
}

export function unitLabel(unit: UnitMode): string {
  if (unit === "bits") return "bits";
  if (unit === "linfoot") return "ρᵢ";
  return "nats";
}

export function errorUnitLabel(unit: UnitMode): string {
  return unit === "bits" ? "bits" : "nats";
}

export function formatNum(val: number, digits = 4): string {
  if (!Number.isFinite(val)) return "-";
  return val.toFixed(digits);
}

export function formatSigned(val: number, digits = 4): string {
  if (!Number.isFinite(val)) return "-";
  const prefix = val > 0 ? "+" : "";
  return `${prefix}${val.toFixed(digits)}`;
}

export function getPrimaryScoreNats(
  entry: LeaderboardEntry,
  suite: SuiteTab,
  aggregation: AggregationMode
): number {
  if (suite === "fitted-models") return entry.models_rmse_nats;
  if (suite === "multi-index") return entry.multi_index_rmse_nats;
  if (suite === "additive-noise") return entry.additive_rmse_nats;
  if (suite === "fixed-width") return entry.fixed_rmse_nats;
  if (suite === "vector-vector") {
    return entry.vector_vector_rmse_nats ?? Number.POSITIVE_INFINITY;
  }
  if (aggregation === "geom-mean") return entry.overall_geom_mean_rmse_nats;
  if (aggregation === "max-suite") return entry.overall_max_suite_rmse_nats;
  return entry.overall_equal_suite_rmse_nats;
}

export function getNullRmseForSuite(entry: LeaderboardEntry, suite: SuiteTab): number {
  if (suite === "fitted-models") return entry.models_null_rmse_nats;
  if (suite === "multi-index") return entry.multi_index_null_rmse_nats;
  if (suite === "additive-noise") return entry.additive_null_rmse_nats;
  if (suite === "fixed-width") return entry.fixed_null_rmse_nats;
  if (suite === "vector-vector") {
    return entry.vector_vector_null_rmse_nats ?? Number.POSITIVE_INFINITY;
  }
  return entry.overall_null_rmse_nats;
}

export const FAMILY_COLORS: Record<string, string> = {
  "Variational / Sufficient Dimension Reduction": "#0d9488",
  "Analytical Fitted Model": "#2546d0",
  "Conditional Density": "#0f7a53",
  "Density Ratio / Classifier": "#ea580c",
  "Latent / Representation": "#4f46e5",
  "Numerical Fitted Model": "#7c3aed",
  "Classical / Nonparametric": "#b45309",
  "Neural Variational": "#c92a2a",
};

export const METHOD_COLORS: Record<string, string> = {
  "compress-then-score": "#0d9488",
  "ccmi-gbdt": "#ea580c",
  "lmi-cca-ksg": "#4f46e5",
  infonce: "#e11d48",
  doe: "#059669",
  "gaussian-bc": "#1d4ed8",
  "partitioned-copula": "#2563eb",
  "partitioned-flow": "#0ea5e9",
  "product-partition": "#14b8a6",
  "spline-flow": "#16a34a",
  flexcode: "#65a30d",
  "gaussian-flow": "#7c3aed",
  "joint-flow": "#a855f7",
  "student-t": "#db2777",
  gaussian: "#be185d",
  "gaussian-mixture": "#ca8a04",
  "ridge-copula": "#d97706",
  screened: "#f97316",
  copula: "#6366f1",
  ksg: "#0891b2",
  mine: "#dc2626",
  histogram: "#64748b",
};

export function getMethodColor(methodId: string): string {
  return METHOD_COLORS[methodId] ?? "#475569";
}

export const METHOD_PALETTE = [
  "#2546d0",
  "#0f7a53",
  "#d97706",
  "#7c3aed",
  "#dc2626",
  "#0891b2",
  "#be185d",
  "#4f46e5",
];
