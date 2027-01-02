import type { AggregationMode, LowDimEntry, UnitMode } from "../types";
import { convertErrorScale, convertMiValue, errorUnitLabel, formatNum, unitLabel } from "../utils/metrics";
import { assetHref } from "../utils/routes";

const scoreKeys = {
  "equal-suite": "equal_suite_rmse_nats",
  "geom-mean": "geom_mean_rmse_nats",
  "max-suite": "max_suite_rmse_nats",
} as const;

const patterns = {
  independent: "Independence",
  single: "Single signal",
  distributed: "Distributed",
  redundant: "Redundant",
};

export function LowDimRanking({ entries, aggregation, unit }: {
  entries: LowDimEntry[];
  aggregation: AggregationMode;
  unit: UnitMode;
}) {
  const key = scoreKeys[aggregation];
  const ordered = [...entries].sort((a, b) => a[key] - b[key]);
  const error = (value: number) => {
    const scaled = convertErrorScale(value, unit);
    return scaled > 0 && scaled < 0.0001 ? scaled.toExponential(2) : formatNum(scaled);
  };
  const mi = (value: number) => formatNum(convertMiValue(value, unit));

  return (
    <div className="surface-card rounded-xl p-4 space-y-4">
      <div className="flex flex-wrap justify-between gap-2 text-sm">
        <h2 className="font-semibold">Vector–vector RMSE ({errorUnitLabel(unit)})</h2>
        <a className="text-[var(--accent-primary)] hover:underline" download
          href={assetHref("data/vector-low-dim.csv")}>Download scores (CSV)</a>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm text-right whitespace-nowrap">
          <thead className="text-[var(--ink-secondary)]">
            <tr>
              <th className="p-2 text-left">Rank</th>
              <th className="p-2 text-left">Method</th>
              <th className="p-2">Score</th>
              {Object.values(patterns).map(label => <th className="p-2" key={label}>{label}</th>)}
              <th className="p-2">Coverage</th>
            </tr>
          </thead>
          <tbody>
            {ordered.map((entry, index) => (
              <tr className="border-t border-[var(--border-hairline)]" key={entry.method}>
                <td className="p-2 text-left">{index + 1}</td>
                <th scope="row" className="p-2 text-left">{entry.name}</th>
                <td className="p-2 font-semibold font-mono-num">{error(entry[key])}</td>
                {Object.keys(patterns).map(pattern => (
                  <td className="p-2 font-mono-num" key={pattern}>{error(entry.suite_rmse_nats[pattern])}</td>
                ))}
                <td className="p-2">{entry.coverage_count}/120</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {ordered.map(entry => (
        <details key={entry.method} className="border-t border-[var(--border-hairline)] pt-3">
          <summary className="cursor-pointer text-sm font-medium">{entry.name} · Case results</summary>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-right whitespace-nowrap mt-2">
              <thead>
                <tr>
                  <th className="text-left p-2">Pattern</th><th className="text-left p-2">Channel</th>
                  <th className="p-2">Y width</th><th className="p-2">True MI ({unitLabel(unit)})</th>
                  <th className="p-2">Mean estimate ({unitLabel(unit)})</th>
                  <th className="p-2">RMSE ({errorUnitLabel(unit)})</th>
                </tr>
              </thead>
              <tbody>
                {entry.cases.map(c => (
                  <tr key={`${c.pattern}-${c.family}-${c.width}-${c.true_mi_nats}`}
                    className="border-t border-[var(--border-hairline)]">
                    <td className="text-left p-2">{patterns[c.pattern as keyof typeof patterns]}</td>
                    <td className="text-left p-2">{c.family === "shear" ? "Nonlinear shear" : "Gaussian"}</td>
                    <td className="p-2">{c.width}</td>
                    <td className="p-2">{mi(c.true_mi_nats)}</td>
                    <td className="p-2">{mi(c.mean_mi_nats)}</td>
                    <td className="p-2">{error(c.rmse_nats)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      ))}
    </div>
  );
}
