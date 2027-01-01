import { useMemo, useState } from "react";
import { GitCompare, Grid3X3, LineChart } from "lucide-react";
import type { BenchmarkPayload, LeaderboardEntry, UnitMode } from "../types";
import {
  convertErrorScale,
  convertMiValue,
  errorUnitLabel,
  formatNum,
  formatSigned,
  getMethodColor,
  unitLabel,
} from "../utils/metrics";
import { MethodDrawer } from "../components/MethodDrawer";
import { MathTex } from "../components/MathTex";

interface ExplorerPageProps {
  data: BenchmarkPayload;
  unit: UnitMode;
  onChangeUnit: (u: UnitMode) => void;
  dark: boolean;
}

type ExplorerTab = "heatmap" | "noise" | "compare";

const DEFAULT_NOISE_METHODS = [
  "partitioned-copula",
  "spline-flow",
  "gaussian-flow",
  "screened",
  "ksg",
  "mine",
];

const SHORT_CASE_LABELS: Record<string, string> = {
  independent: "Indep.",
  "dense-gaussian": "Dense Gauss",
  "sparse-nonlinear": "Sparse NL",
  "scale-only": "Scale-Only",
  "separate-shear": "Shear",
  "student-t-model": "Student-t",
  "label-mixture": "Label Mix",
  "local-copulas": "Local Cop.",
  "rare-labels": "Rare Labels",
  "parity-2": "Parity-2",
  "parity-3": "Parity-3",
  "gated-4": "Gated-4",
  "fold-tree-4": "Fold-Tree",
  "digits-4": "Digits-4",
  "radial-8": "Radial-8",
  "correlated-anisotropic": "Aniso.",
  "high-mi-channel": "High-MI 3",
  "low-rank-gaussian": "Low-Rank",
  "nonlinear-bijection": "Bijection",
  "multi-channel-nongaussian": "3 Non-G.",
  "vector-parity-4": "Parity-4",
  "concept-subspace-noisy": "Concept-8",
  "shared-student-t": "Joint t",
  "high-mi-subspace": "High-MI 4",
};

function lerp(a: number, b: number, t: number): number {
  return Math.round(a + (b - a) * t);
}

function rgbMix(c1: [number, number, number], c2: [number, number, number], t: number): string {
  const clamped = Math.max(0, Math.min(1, t));
  return `rgb(${lerp(c1[0], c2[0], clamped)}, ${lerp(c1[1], c2[1], clamped)}, ${lerp(c1[2], c2[2], clamped)})`;
}

function heatColor(
  relPct: number | null,
  biasNats: number,
  dark: boolean
): { bg: string; fg: string } {
  // Perceptually smooth theme-adaptive diverging colormap
  if (relPct === null) {
    const mag = Math.abs(biasNats);
    const t = Math.min(1, mag / 0.12);
    if (dark) {
      if (mag < 0.005) return { bg: "rgb(20, 62, 48)", fg: "#d1fae5" };
      const bg = rgbMix([68, 52, 22], [140, 38, 38], t);
      return { bg, fg: "#f8fafc" };
    }
    if (mag < 0.005) return { bg: "rgb(214, 245, 228)", fg: "#064e3b" };
    const bg = rgbMix([254, 240, 205], [220, 68, 68], t);
    return { bg, fg: t > 0.55 ? "#ffffff" : "#451a03" };
  }

  const clamped = Math.max(-100, Math.min(100, relPct));
  const absT = Math.abs(clamped) / 100;

  if (dark) {
    const center: [number, number, number] = [20, 62, 48];
    if (clamped < 0) {
      const mid: [number, number, number] = [36, 64, 128];
      const deep: [number, number, number] = [48, 86, 196];
      const bg = absT < 0.5 ? rgbMix(center, mid, absT * 2) : rgbMix(mid, deep, (absT - 0.5) * 2);
      return { bg, fg: "#f1f5f9" };
    }
    const mid: [number, number, number] = [132, 46, 52];
    const deep: [number, number, number] = [185, 42, 42];
    const bg = absT < 0.5 ? rgbMix(center, mid, absT * 2) : rgbMix(mid, deep, (absT - 0.5) * 2);
    return { bg, fg: "#f8fafc" };
  }

  // Light theme: clean soft emerald center -> slate-indigo under / terracotta-coral over
  const center: [number, number, number] = [216, 245, 230];
  if (clamped < 0) {
    const mid: [number, number, number] = [174, 198, 246];
    const deep: [number, number, number] = [56, 88, 196];
    const bg = absT < 0.45 ? rgbMix(center, mid, absT / 0.45) : rgbMix(mid, deep, (absT - 0.45) / 0.55);
    return { bg, fg: absT > 0.62 ? "#ffffff" : "#151d33" };
  }
  const mid: [number, number, number] = [250, 198, 190];
  const deep: [number, number, number] = [204, 52, 52];
  const bg = absT < 0.45 ? rgbMix(center, mid, absT / 0.45) : rgbMix(mid, deep, (absT - 0.45) / 0.55);
  return { bg, fg: absT > 0.6 ? "#ffffff" : "#3b1212" };
}

export function ExplorerPage({ data, unit, onChangeUnit, dark }: ExplorerPageProps) {
  const [tab, setTab] = useState<ExplorerTab>("heatmap");
  const [matrixSuite, setMatrixSuite] = useState<"fitted" | "multi" | "vector">("fitted");
  const [noiseSuite, setNoiseSuite] = useState<"additive" | "fixed">("additive");
  const [channelId, setChannelId] = useState<string>("clayton");
  const [activeMethods, setActiveMethods] = useState<string[]>(DEFAULT_NOISE_METHODS);
  const [compareMethods, setCompareMethods] = useState<string[]>([
    "partitioned-copula",
    "gaussian-flow",
    "spline-flow",
    "ksg",
  ]);
  const [hoverCell, setHoverCell] = useState<{ method: string; caseId: string } | null>(null);
  const [hoveredNoise, setHoveredNoise] = useState<{ method: string; ptIdx: number } | null>(null);
  const [selectedNoise, setSelectedNoise] = useState<{ method: string; ptIdx: number } | null>(
    null
  );
  const [hoveredChipMethod, setHoveredChipMethod] = useState<string | null>(null);
  const [drawerMethod, setDrawerMethod] = useState<LeaderboardEntry | null>(null);

  const papersById = useMemo(
    () => Object.fromEntries(data.literature.papers.map((p) => [p.id, p])),
    [data.literature.papers]
  );

  const uLabel = unitLabel(unit);
  const eLabel = errorUnitLabel(unit);

  const toggleNoiseMethod = (mId: string) => {
    setActiveMethods((prev) =>
      prev.includes(mId)
        ? prev.length > 1
          ? prev.filter((x) => x !== mId)
          : prev
        : [...prev, mId]
    );
  };

  const toggleCompareMethod = (mId: string) => {
    setCompareMethods((prev) => {
      if (prev.includes(mId)) {
        return prev.length > 2 ? prev.filter((x) => x !== mId) : prev;
      }
      if (prev.length >= 4) return [...prev.slice(1), mId];
      return [...prev, mId];
    });
  };

  // Noise SVG computation
  const activeChannel =
    data.benchmarks.noise_channels.find((c) => c.id === channelId) ??
    data.benchmarks.noise_channels[1];

  const getEstAt1024Nats = (mId: string): number => {
    const source = noiseSuite === "additive" ? data.additive_curves : data.fixed_curves;
    const pts = source[channelId]?.[mId] ?? [];
    if (pts.length === 0) return Number.NEGATIVE_INFINITY;
    if (noiseSuite === "additive") {
      const pt1024 = pts.find((p) => p.x_features === 1024) ?? pts[pts.length - 1];
      return pt1024.mean_mi_nats;
    }
    const pt1024 = pts.find((p) => p.informative_features === 1024) ?? pts[0];
    return pt1024.mean_mi_nats;
  };

  const orderedNoiseMethods = useMemo(() => {
    return [...data.leaderboard].sort((a, b) => getEstAt1024Nats(b.method) - getEstAt1024Nats(a.method));
  }, [data.leaderboard, data.additive_curves, data.fixed_curves, noiseSuite, channelId]);

  const noiseSeries = useMemo(() => {
    const source = noiseSuite === "additive" ? data.additive_curves : data.fixed_curves;
    const chData = source[channelId] ?? {};
    return orderedNoiseMethods
      .filter((m) => activeMethods.includes(m.method))
      .map((m) => ({
        method: m.method,
        name: m.name,
        author: m.author,
        family: m.family,
        color: getMethodColor(m.method),
        estAt1024Nats: getEstAt1024Nats(m.method),
        points: chData[m.method] ?? [],
      }));
  }, [noiseSuite, channelId, activeMethods, orderedNoiseMethods, data]);

  const xLabels = useMemo(() => {
    if (noiseSuite === "additive") return ["16", "64", "256", "1,024"];
    if (channelId === "independent") return ["0 (Null)"];
    return ["1,024", "512", "256", "64", "16", "1"];
  }, [noiseSuite, channelId]);

  const yBounds = useMemo(() => {
    const vals: number[] = [convertMiValue(activeChannel.true_mi_nats, unit)];
    for (const s of noiseSeries) {
      for (const pt of s.points) {
        vals.push(convertMiValue(pt.mean_mi_nats, unit));
        for (const r of pt.replicates) vals.push(convertMiValue(r, unit));
      }
    }
    const minV = Math.min(0, ...vals);
    const maxV = Math.max(0.15, ...vals);
    const pad = (maxV - minV) * 0.14;
    return { min: minV - pad * 0.4, max: maxV + pad };
  }, [noiseSeries, activeChannel, unit]);

  const activeCases =
    matrixSuite === "fitted"
      ? data.benchmarks.fitted_model_cases
      : matrixSuite === "multi"
        ? data.benchmarks.multi_index_cases
        : data.benchmarks.vector_vector_cases;
  const activeMatrix =
    matrixSuite === "fitted"
      ? data.fitted_matrix
      : matrixSuite === "multi"
        ? data.multi_index_matrix
        : data.vector_vector_matrix;
  const activeMethodsRows =
    matrixSuite === "vector"
      ? data.leaderboard.filter((m) => m.vector_vector_supported)
      : data.leaderboard;

  const hoveredInfo = hoverCell
    ? {
        methodObj: data.leaderboard.find((m) => m.method === hoverCell.method),
        caseObj: activeCases.find((c) => c.id === hoverCell.caseId),
        cell: activeMatrix[hoverCell.method]?.[hoverCell.caseId],
      }
    : null;

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div className="space-y-1.5">
          <h1 className="font-editorial text-3xl sm:text-4xl font-medium tracking-tight">
            Visual Explorer &amp; Diagnostics
          </h1>
          <p className="text-sm text-[var(--ink-secondary)] max-w-2xl">
            Inspect signed bias across all nine structural models, test invariance under increasing
            nuisance dimensions, or compare estimators side by side.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 p-1 rounded-xl subtle-panel text-xs">
            {(
              [
                { id: "heatmap", label: "Failure Heatmap", icon: Grid3X3 },
                { id: "noise", label: "Noise Curves", icon: LineChart },
                { id: "compare", label: "Compare", icon: GitCompare },
              ] as Array<{ id: ExplorerTab; label: string; icon: typeof Grid3X3 }>
            ).map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`px-3 py-1.5 rounded-lg font-medium flex items-center gap-1.5 transition-all cursor-pointer ${
                  tab === id
                    ? "surface-card shadow-xs text-[var(--ink-primary)]"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 p-1 rounded-lg subtle-panel text-xs">
            {(["nats", "bits", "linfoot"] as UnitMode[]).map((u) => (
              <button
                key={u}
                type="button"
                onClick={() => onChangeUnit(u)}
                className={`px-2 py-1 rounded font-medium cursor-pointer ${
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
      </div>

      {/* TAB 1: HEATMAP */}
      {tab === "heatmap" && (
        <div className="surface-card rounded-2xl p-5 sm:p-6 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <div className="flex flex-wrap items-center gap-3">
                <h2 className="font-editorial text-xl font-semibold">
                  Signed Relative Error Heatmap ({activeMethodsRows.length} Methods ×{" "}
                  {activeCases.length} Cases)
                </h2>
                <div className="flex flex-wrap p-0.5 rounded-lg subtle-panel text-xs">
                  <button
                    type="button"
                    onClick={() => {
                      setMatrixSuite("fitted");
                      setHoverCell(null);
                    }}
                    className={`px-2.5 py-1 rounded-md font-medium cursor-pointer ${
                      matrixSuite === "fitted"
                        ? "surface-card text-[var(--ink-primary)] shadow-xs"
                        : "text-[var(--ink-muted)]"
                    }`}
                  >
                    Fitted Models (9)
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setMatrixSuite("multi");
                      setHoverCell(null);
                    }}
                    className={`px-2.5 py-1 rounded-md font-medium cursor-pointer ${
                      matrixSuite === "multi"
                        ? "surface-card text-[var(--ink-primary)] shadow-xs"
                        : "text-[var(--ink-muted)]"
                    }`}
                  >
                    Hard &amp; Multi-Index (9)
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setMatrixSuite("vector");
                      setHoverCell(null);
                    }}
                    className={`px-2.5 py-1 rounded-md font-medium cursor-pointer ${
                      matrixSuite === "vector"
                        ? "surface-card text-[var(--ink-primary)] shadow-xs"
                        : "text-[var(--ink-muted)]"
                    }`}
                  >
                    Vector-Vector (8)
                  </button>
                </div>
              </div>
              <p className="text-xs text-[var(--ink-muted)] mt-1">
                <strong>How to read this grid:</strong> each row is an estimator, each column is a
                test problem (true MI shown under the name). <strong>Green (~0%)</strong> means
                accurate. <strong>Blue (-100%)</strong> means the method missed the signal.{" "}
                <strong>Red (+)</strong> means it overestimated or hallucinated dependence on pure
                noise (<strong>Indep.</strong> column, shown in {eLabel}).
              </p>
            </div>
            <div className="flex items-center gap-2 text-[11px] font-mono-num shrink-0">
              <span className="text-[var(--ink-muted)]">-100%</span>
              <div
                className="w-36 h-3 rounded-full border border-[var(--border-hairline)]"
                style={{
                  background: dark
                    ? "linear-gradient(90deg, rgb(48,86,196) 0%, rgb(36,64,128) 25%, rgb(20,62,48) 50%, rgb(132,46,52) 75%, rgb(185,42,42) 100%)"
                    : "linear-gradient(90deg, rgb(56,88,196) 0%, rgb(174,198,246) 28%, rgb(216,245,230) 50%, rgb(250,198,190) 72%, rgb(204,52,52) 100%)",
                }}
                title="Smooth diverging color scale: blue = underestimate, green = accurate (0%), coral/red = overestimate"
              />
              <span className="text-[var(--ink-muted)]">+100%</span>
            </div>
          </div>

          {/* Live Hover Readout Bar (fixed height to prevent layout jump on hover) */}
          <div className="px-4 rounded-xl subtle-panel text-xs h-[56px] overflow-hidden flex flex-col justify-center gap-0.5">
            {hoveredInfo && hoveredInfo.cell && hoveredInfo.methodObj && hoveredInfo.caseObj ? (
              <>
                <div className="flex items-center gap-1.5 truncate">
                  <span className="font-semibold text-[var(--ink-primary)] truncate">
                    {hoveredInfo.methodObj.name}
                  </span>
                  <span className="text-[var(--ink-muted)] shrink-0">on</span>
                  <span className="font-semibold text-[var(--accent-primary)] truncate">
                    {hoveredInfo.caseObj.name}
                  </span>
                </div>
                <div className="flex items-center gap-3 sm:gap-4 font-mono-num text-[11px] truncate">
                  <span className="shrink-0">
                    Truth: {formatNum(convertMiValue(hoveredInfo.cell.true_mi_nats, unit), 4)}{" "}
                    {uLabel}
                  </span>
                  <span className="shrink-0">
                    Mean: {formatNum(convertMiValue(hoveredInfo.cell.mean_mi_nats, unit), 4)}{" "}
                    {uLabel}
                  </span>
                  <span className="shrink-0">
                    RMSE: {formatNum(convertErrorScale(hoveredInfo.cell.rmse_nats, unit), 4)}{" "}
                    {eLabel}
                  </span>
                  <span className="text-[var(--ink-muted)] truncate hidden sm:inline">
                    Reps: [
                    {hoveredInfo.cell.replicates
                      .map((r) => formatNum(convertMiValue(r, unit), 3))
                      .join(", ")}
                    ]
                  </span>
                </div>
              </>
            ) : (
              <span className="text-[var(--ink-muted)] truncate">
                Hover over any cell to inspect exact ground truth, mean estimate, RMSE, and
                replicates.
              </span>
            )}
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs border-separate border-spacing-[3px]">
              <thead>
                <tr>
                  <th className="text-left py-1.5 px-1.5 text-[var(--ink-muted)] font-medium w-[158px]">
                    Estimator
                  </th>
                  {activeCases.map((c) => (
                    <th
                      key={c.id}
                      title={`${c.name} (True MI: ${formatNum(convertMiValue(c.true_mi_nats, unit), 4)} ${uLabel})`}
                      className="py-1.5 px-1 text-center font-medium text-[var(--ink-secondary)] min-w-[60px]"
                    >
                      <div className="leading-tight text-[11px] whitespace-nowrap">
                        {SHORT_CASE_LABELS[c.id] ?? c.name}
                      </div>
                      <div className="font-mono-num text-[10px] text-[var(--ink-muted)] font-normal mt-0.5">
                        {formatNum(convertMiValue(c.true_mi_nats, unit), 3)}
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {activeMethodsRows.map((m) => (
                  <tr key={m.method}>
                    <td className="py-1 px-1.5">
                      <button
                        type="button"
                        onClick={() => setDrawerMethod(m)}
                        className="text-left hover:text-[var(--accent-primary)] transition-colors cursor-pointer flex items-center gap-1.5 max-w-[155px]"
                      >
                        <span className="font-mono-num text-[10px] text-[var(--ink-muted)] w-4 shrink-0">
                          {m.rank}.
                        </span>
                        <span className="font-medium truncate">{m.name}</span>
                      </button>
                    </td>
                    {activeCases.map((c) => {
                      const cell = activeMatrix[m.method]?.[c.id];
                      if (!cell) return <td key={c.id} />;
                      const { bg, fg } = heatColor(cell.signed_rel_error_pct, cell.bias_nats, dark);
                      const label =
                        cell.signed_rel_error_pct === null
                          ? formatSigned(convertErrorScale(cell.bias_nats, unit), 3)
                          : `${formatSigned(cell.signed_rel_error_pct, 0)}%`;
                      return (
                        <td
                          key={c.id}
                          onMouseEnter={() => setHoverCell({ method: m.method, caseId: c.id })}
                          onMouseLeave={() => setHoverCell(null)}
                          onClick={() => setDrawerMethod(m)}
                          style={{ backgroundColor: bg, color: fg }}
                          className="py-1.5 px-1 text-center font-mono-num text-[11px] font-medium rounded-md cursor-pointer transition-shadow hover:ring-2 hover:ring-[var(--accent-primary)]"
                        >
                          {label}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* TAB 2: NOISE ROBUSTNESS CURVES */}
      {tab === "noise" && (
        <div className="surface-card rounded-2xl p-5 sm:p-6 space-y-5">
          {/* Plain-English intro */}
          <div className="p-4 rounded-xl accent-callout text-xs text-[var(--ink-secondary)] leading-relaxed space-y-1">
            <div>
              <strong>How to read this chart:</strong> Adding random useless columns does not change
              the true mutual information. A good estimator should stay flat on the{" "}
              <strong className="text-[var(--accent-verified)]">dashed green line</strong> as you
              move from left to right. A curve that drops toward 0 means the estimator loses the
              signal when noise grows.
            </div>
            <div className="text-[var(--ink-muted)]">
              {noiseSuite === "additive"
                ? "Current experiment (Additive Noise): 16 informative features stay fixed while we append random junk features from 16 up to 1,024 total columns."
                : "Current experiment (Fixed Width): total width stays fixed at 1,024 features while the exact same signal is squeezed into fewer informative columns (1,024 down to 1)."}
            </div>
          </div>

          <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
            <div className="space-y-1.5">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                1. Choose noise experiment
              </div>
              <div className="flex flex-wrap p-1 rounded-lg subtle-panel text-xs">
                <button
                  type="button"
                  onClick={() => {
                    setNoiseSuite("additive");
                    setSelectedNoise(null);
                    setHoveredNoise(null);
                  }}
                  className={`px-3 py-1.5 rounded-md font-medium cursor-pointer ${
                    noiseSuite === "additive"
                      ? "surface-card text-[var(--ink-primary)]"
                      : "text-[var(--ink-secondary)]"
                  }`}
                >
                  Additive Noise (<MathTex latex="d_x: 16 \to 1{,}024" />)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setNoiseSuite("fixed");
                    setSelectedNoise(null);
                    setHoveredNoise(null);
                  }}
                  className={`px-3 py-1.5 rounded-md font-medium cursor-pointer ${
                    noiseSuite === "fixed"
                      ? "surface-card text-[var(--ink-primary)]"
                      : "text-[var(--ink-secondary)]"
                  }`}
                >
                  Fixed Width (<MathTex latex="k: 1{,}024 \to 1" />)
                </button>
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-[var(--ink-muted)]">
                2. Choose hidden relationship type (data generator)
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {data.benchmarks.noise_channels.map((ch) => (
                  <button
                    key={ch.id}
                    type="button"
                    onClick={() => {
                      setChannelId(ch.id);
                      setSelectedNoise(null);
                      setHoveredNoise(null);
                    }}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors cursor-pointer ${
                      channelId === ch.id
                        ? "bg-[var(--accent-primary)] text-white border-transparent"
                        : "surface-card text-[var(--ink-secondary)] hover:border-[var(--accent-primary)]"
                    }`}
                  >
                    {ch.id === "independent"
                      ? "Pure Noise (0)"
                      : ch.id === "student-t"
                        ? "Student-t (heavy tails)"
                        : ch.id === "clayton"
                          ? "Clayton (tail skew)"
                          : "Von Mises (circular)"}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Interactive fixed-height point readout bar */}
          {(() => {
            const activeTarget = hoveredNoise ?? selectedNoise;
            const activeSeries = activeTarget
              ? noiseSeries.find((s) => s.method === activeTarget.method)
              : undefined;
            const activePt =
              activeSeries && activeTarget ? activeSeries.points[activeTarget.ptIdx] : undefined;
            const isPinned = selectedNoise !== null && hoveredNoise === null;
            const activeLeaderboardObj = activeSeries
              ? data.leaderboard.find((m) => m.method === activeSeries.method)
              : undefined;

            return (
              <div className="px-4 rounded-xl subtle-panel text-xs h-[58px] overflow-hidden flex items-center justify-between gap-3">
                {activeSeries && activePt && activeTarget ? (
                  <>
                    <div className="min-w-0 flex flex-col justify-center gap-0.5">
                      <div className="flex items-center gap-2 truncate">
                        <span
                          className="w-2.5 h-2.5 rounded-full shrink-0"
                          style={{ backgroundColor: activeSeries.color }}
                        />
                        <span className="font-semibold text-[var(--ink-primary)] truncate">
                          {activeSeries.name}
                        </span>
                        <span className="text-[var(--ink-muted)] hidden sm:inline truncate">
                          ({activeSeries.author})
                        </span>
                        <span className="font-mono-num text-[11px] px-1.5 py-0.5 rounded surface-card text-[var(--accent-primary)] shrink-0">
                          {noiseSuite === "additive"
                            ? `width = ${xLabels[activeTarget.ptIdx]}`
                            : `informative = ${xLabels[activeTarget.ptIdx]}`}
                        </span>
                      </div>
                      <div className="flex items-center gap-3 font-mono-num text-[11px] truncate">
                        <span className="shrink-0">
                          Est:{" "}
                          <strong>
                            {formatNum(convertMiValue(activePt.mean_mi_nats, unit), 4)} {uLabel}
                          </strong>
                        </span>
                        <span className="shrink-0 text-[var(--accent-verified)]">
                          Truth: {formatNum(convertMiValue(activePt.true_mi_nats, unit), 4)}{" "}
                          {uLabel}
                        </span>
                        <span className="shrink-0 text-[var(--ink-secondary)]">
                          RMSE: {formatNum(convertErrorScale(activePt.rmse_nats, unit), 4)} {eLabel}
                        </span>
                        <span className="text-[var(--ink-muted)] hidden md:inline truncate">
                          Reps: [
                          {activePt.replicates
                            .map((r) => formatNum(convertMiValue(r, unit), 3))
                            .join(", ")}
                          ]
                        </span>
                      </div>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      {activeLeaderboardObj && (
                        <button
                          type="button"
                          onClick={() => setDrawerMethod(activeLeaderboardObj)}
                          className="px-2.5 py-1 rounded-md surface-card text-[11px] font-medium text-[var(--accent-primary)] hover:border-[var(--accent-primary)] cursor-pointer"
                        >
                          Details
                        </button>
                      )}
                      {isPinned && (
                        <button
                          type="button"
                          onClick={() => setSelectedNoise(null)}
                          className="px-2 py-1 rounded-md text-[11px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)] cursor-pointer"
                        >
                          Clear
                        </button>
                      )}
                    </div>
                  </>
                ) : (
                  <div className="flex flex-wrap items-center justify-between gap-2 w-full">
                    <span className="text-[var(--ink-secondary)] truncate">
                      <strong>{activeChannel.name}</strong> ({activeChannel.params}) · True MI:{" "}
                      <span className="font-mono-num font-semibold text-[var(--accent-verified)]">
                        {formatNum(convertMiValue(activeChannel.true_mi_nats, unit), 4)} {uLabel}
                      </span>
                    </span>
                    <span className="text-[var(--ink-muted)] hidden sm:inline">
                      Hover or click any point or curve to see which algorithm it is.
                    </span>
                  </div>
                )}
              </div>
            );
          })()}

          {/* Interactive SVG Chart */}
          <div className="w-full overflow-x-auto">
            <svg
              viewBox="0 0 860 390"
              className="w-full min-w-[600px] h-auto select-none"
              onClick={() => setSelectedNoise(null)}
            >
              {(() => {
                const padL = 74;
                const padR = 30;
                const padT = 26;
                const padB = 56;
                const plotW = 860 - padL - padR;
                const plotH = 390 - padT - padB;
                const nX = xLabels.length;
                const xPos = (i: number) =>
                  nX === 1 ? padL + plotW / 2 : padL + (i / (nX - 1)) * plotW;
                const yPos = (val: number) => {
                  const frac = (val - yBounds.min) / (yBounds.max - yBounds.min || 1);
                  return padT + (1 - frac) * plotH;
                };

                const ticks = Array.from({ length: 6 }, (_, i) => {
                  return yBounds.min + (i / 5) * (yBounds.max - yBounds.min);
                });
                const truthDisp = convertMiValue(activeChannel.true_mi_nats, unit);
                const truthY = yPos(truthDisp);

                const activeTarget = hoveredNoise ?? selectedNoise;
                const focusedMethod = activeTarget?.method ?? hoveredChipMethod;

                // Draw focused series last so it sits visually on top
                const renderOrder = [...noiseSeries].sort((a, b) => {
                  if (a.method === focusedMethod) return 1;
                  if (b.method === focusedMethod) return -1;
                  return 0;
                });

                return (
                  <g>
                    {/* Horizontal grid */}
                    {ticks.map((t, i) => {
                      const y = yPos(t);
                      return (
                        <g key={i}>
                          <line
                            x1={padL}
                            x2={860 - padR}
                            y1={y}
                            y2={y}
                            stroke="var(--border-hairline)"
                            strokeDasharray="3 4"
                          />
                          <text
                            x={padL - 10}
                            y={y + 4}
                            textAnchor="end"
                            fill="var(--ink-muted)"
                            fontSize="11"
                            className="font-mono-num"
                          >
                            {t.toFixed(2)}
                          </text>
                        </g>
                      );
                    })}

                    {/* Zero line */}
                    {yBounds.min < 0 && yBounds.max > 0 && (
                      <line
                        x1={padL}
                        x2={860 - padR}
                        y1={yPos(0)}
                        y2={yPos(0)}
                        stroke="var(--ink-muted)"
                        strokeOpacity="0.45"
                        strokeWidth="1"
                      />
                    )}

                    {/* Ground truth horizontal reference line */}
                    <line
                      x1={padL}
                      x2={860 - padR}
                      y1={truthY}
                      y2={truthY}
                      stroke="var(--accent-verified)"
                      strokeWidth="2"
                      strokeDasharray="7 5"
                    />
                    <text
                      x={860 - padR - 4}
                      y={Math.max(padT + 14, Math.min(padT + plotH - 8, truthY - 7))}
                      textAnchor="end"
                      fill="var(--accent-verified)"
                      fontSize="11"
                      fontWeight="600"
                      className="font-mono-num"
                    >
                      True MI = {formatNum(truthDisp, 4)} {uLabel}
                    </text>

                    {/* X axis labels */}
                    {xLabels.map((lbl, i) => (
                      <g key={lbl}>
                        <line
                          x1={xPos(i)}
                          x2={xPos(i)}
                          y1={padT + plotH}
                          y2={padT + plotH + 6}
                          stroke="var(--border-hairline)"
                        />
                        <text
                          x={xPos(i)}
                          y={padT + plotH + 22}
                          textAnchor="middle"
                          fill="var(--ink-secondary)"
                          fontSize="12"
                          className="font-mono-num"
                        >
                          {lbl}
                        </text>
                      </g>
                    ))}
                    <text
                      x={padL + plotW / 2}
                      y={382}
                      textAnchor="middle"
                      fill="var(--ink-muted)"
                      fontSize="12"
                    >
                      {noiseSuite === "additive"
                        ? "Total predictor width (16 informative features fixed)"
                        : "Informative feature count (total width 1,024 fixed)"}
                    </text>
                    <text
                      x={18}
                      y={padT + plotH / 2}
                      textAnchor="middle"
                      fill="var(--ink-muted)"
                      fontSize="12"
                      transform={`rotate(-90 18 ${padT + plotH / 2})`}
                    >
                      Estimated MI ({uLabel})
                    </text>

                    {/* Method series */}
                    {renderOrder.map((s) => {
                      const origIdx = noiseSeries.findIndex((x) => x.method === s.method);
                      const singlePointSpread =
                        nX === 1 ? (origIdx - (noiseSeries.length - 1) / 2) * 28 : 0;
                      const isFocused = focusedMethod === s.method;
                      const isDimmed = focusedMethod !== null && !isFocused;
                      const pathD = s.points
                        .map((pt, i) => {
                          const x = xPos(i) + singlePointSpread;
                          const y = yPos(convertMiValue(pt.mean_mi_nats, unit));
                          return `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
                        })
                        .join(" ");

                      return (
                        <g
                          key={s.method}
                          style={{
                            opacity: isDimmed ? 0.2 : 1,
                            transition: "opacity 120ms ease",
                          }}
                        >
                          {s.points.length > 1 && (
                            <>
                              {/* Wide invisible hit target for easy hover/click */}
                              <path
                                d={pathD}
                                fill="none"
                                stroke="transparent"
                                strokeWidth="14"
                                className="cursor-pointer"
                                onMouseEnter={() =>
                                  setHoveredNoise({
                                    method: s.method,
                                    ptIdx: s.points.length - 1,
                                  })
                                }
                                onMouseLeave={() => setHoveredNoise(null)}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setSelectedNoise({
                                    method: s.method,
                                    ptIdx: s.points.length - 1,
                                  });
                                }}
                              />
                              <path
                                d={pathD}
                                fill="none"
                                stroke={s.color}
                                strokeWidth={isFocused ? 3.4 : 2.3}
                                strokeLinecap="round"
                                strokeLinejoin="round"
                                className="pointer-events-none"
                              />
                            </>
                          )}
                          {s.points.map((pt, i) => {
                            const x = xPos(i) + singlePointSpread;
                            const yMean = yPos(convertMiValue(pt.mean_mi_nats, unit));
                            const isActivePt =
                              activeTarget?.method === s.method && activeTarget?.ptIdx === i;
                            return (
                              <g key={i}>
                                {pt.replicates.map((rep, rIdx) => (
                                  <circle
                                    key={rIdx}
                                    cx={x + (rIdx === 0 ? -3 : 3)}
                                    cy={yPos(convertMiValue(rep, unit))}
                                    r="2.6"
                                    fill={s.color}
                                    fillOpacity="0.4"
                                    className="pointer-events-none"
                                  />
                                ))}
                                {isActivePt && (
                                  <circle
                                    cx={x}
                                    cy={yMean}
                                    r="9"
                                    fill="none"
                                    stroke={s.color}
                                    strokeWidth="2.2"
                                    strokeOpacity="0.85"
                                    className="pointer-events-none"
                                  />
                                )}
                                <circle
                                  cx={x}
                                  cy={yMean}
                                  r={isActivePt ? 6 : isFocused ? 5 : 4.5}
                                  fill={s.color}
                                  stroke="var(--bg-surface)"
                                  strokeWidth="1.5"
                                  className="pointer-events-none"
                                />
                                {/* Generous invisible hit circle for mouse/touch selection */}
                                <circle
                                  cx={x}
                                  cy={yMean}
                                  r="12"
                                  fill="transparent"
                                  className="cursor-pointer"
                                  onMouseEnter={() =>
                                    setHoveredNoise({ method: s.method, ptIdx: i })
                                  }
                                  onMouseLeave={() => setHoveredNoise(null)}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    setSelectedNoise({ method: s.method, ptIdx: i });
                                  }}
                                >
                                  <title>
                                    {`${s.name} (${xLabels[i]}): ${formatNum(
                                      convertMiValue(pt.mean_mi_nats, unit),
                                      4
                                    )} ${uLabel}`}
                                  </title>
                                </circle>
                              </g>
                            );
                          })}
                        </g>
                      );
                    })}
                  </g>
                );
              })()}
            </svg>
          </div>

          {/* Method toggles ordered by MI estimate at 1,024 */}
          <div className="space-y-2 pt-2 border-t border-[var(--border-hairline)]">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--ink-muted)]">
              <span>
                Estimators ordered by MI estimate at 1,024 ({activeMethods.length}/
                {data.leaderboard.length} plotted, constant color per method):
              </span>
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={() => setActiveMethods(orderedNoiseMethods.map((m) => m.method))}
                  className="text-[var(--accent-primary)] hover:underline cursor-pointer"
                >
                  Show all {data.leaderboard.length}
                </button>
                <button
                  type="button"
                  onClick={() => setActiveMethods(DEFAULT_NOISE_METHODS)}
                  className="text-[var(--accent-primary)] hover:underline cursor-pointer"
                >
                  Reset default 6
                </button>
              </div>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {orderedNoiseMethods.map((m) => {
                const selected = activeMethods.includes(m.method);
                const color = getMethodColor(m.method);
                const est1024Disp = convertMiValue(getEstAt1024Nats(m.method), unit);
                return (
                  <button
                    key={m.method}
                    type="button"
                    onClick={() => toggleNoiseMethod(m.method)}
                    onMouseEnter={() => selected && setHoveredChipMethod(m.method)}
                    onMouseLeave={() => setHoveredChipMethod(null)}
                    className={`px-2.5 py-1 rounded-full text-xs font-medium border flex items-center gap-1.5 transition-all cursor-pointer ${
                      selected
                        ? "surface-card text-[var(--ink-primary)] shadow-xs"
                        : "border-transparent bg-[var(--bg-subtle)] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                    }`}
                    style={selected ? { borderColor: color } : undefined}
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0"
                      style={{ backgroundColor: color, opacity: selected ? 1 : 0.35 }}
                    />
                    <span>{m.name}</span>
                    <span className="font-mono-num text-[10px] text-[var(--ink-muted)]">
                      {formatNum(est1024Disp, 3)}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: SIDE-BY-SIDE COMPARATOR */}
      {tab === "compare" && (
        <div className="space-y-6">
          <div className="surface-card rounded-2xl p-5 space-y-3">
            <div className="text-xs text-[var(--ink-secondary)] leading-relaxed">
              <strong>How to use Compare:</strong> pick 2 to 4 methods below to compare them head to
              head. In the bar charts at the bottom, the{" "}
              <strong className="text-[var(--accent-verified)]">vertical green line</strong> is the
              exact true answer: the closer a bar ends to that green line, the better. Red bars
              going left of zero mean negative (overfit) estimates.
            </div>
            <div className="text-xs font-medium text-[var(--ink-muted)]">
              Selected estimators ({compareMethods.length}/4):
            </div>
            <div className="flex flex-wrap gap-1.5">
              {data.leaderboard.map((m) => {
                const selected = compareMethods.includes(m.method);
                const color = getMethodColor(m.method);
                return (
                  <button
                    key={m.method}
                    type="button"
                    onClick={() => toggleCompareMethod(m.method)}
                    className={`px-2.5 py-1 rounded-full text-xs font-medium border flex items-center gap-1.5 cursor-pointer ${
                      selected
                        ? "surface-card text-[var(--ink-primary)] shadow-xs"
                        : "border-transparent bg-[var(--bg-subtle)] text-[var(--ink-muted)]"
                    }`}
                    style={selected ? { borderColor: color } : undefined}
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-full"
                      style={{ backgroundColor: color, opacity: selected ? 1 : 0.35 }}
                    />
                    {m.name}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Head-to-head cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {compareMethods.map((mId) => {
              const m = data.leaderboard.find((r) => r.method === mId);
              if (!m) return null;
              const color = getMethodColor(m.method);
              return (
                <div
                  key={m.method}
                  className="surface-card rounded-xl p-4 space-y-3 border-t-4"
                  style={{ borderTopColor: color }}
                >
                  <div>
                    <div className="text-[11px] font-mono-num text-[var(--ink-muted)]">
                      Rank #{m.rank} · {m.family}
                    </div>
                    <h3 className="font-editorial text-lg font-semibold mt-0.5">{m.name}</h3>
                  </div>
                  <div className="grid grid-cols-2 gap-2 font-mono-num text-xs">
                    <div className="p-2 rounded subtle-panel">
                      <div className="text-[10px] text-[var(--ink-muted)]">Overall</div>
                      <div className="font-semibold">
                        {formatNum(convertErrorScale(m.overall_equal_suite_rmse_nats, unit), 4)}
                      </div>
                    </div>
                    <div className="p-2 rounded subtle-panel">
                      <div className="text-[10px] text-[var(--ink-muted)]">Null RMSE</div>
                      <div className="font-semibold">
                        {formatNum(convertErrorScale(m.overall_null_rmse_nats, unit), 4)}
                      </div>
                    </div>
                  </div>
                  <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">
                    {m.strengths}
                  </p>
                  <p className="text-[11px] text-[var(--ink-muted)] leading-relaxed border-t border-[var(--border-hairline)] pt-2">
                    <strong>Limit:</strong> {m.limitations}
                  </p>
                </div>
              );
            })}
          </div>

          {/* Case-by-case bar comparison */}
          <div className="surface-card rounded-2xl p-5 sm:p-6 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-editorial text-xl font-semibold">
                Mean Estimates vs. Population Truth ({uLabel})
              </h3>
              <div className="flex p-0.5 rounded-lg subtle-panel text-xs">
                <button
                  type="button"
                  onClick={() => setMatrixSuite("fitted")}
                  className={`px-2.5 py-1 rounded-md font-medium cursor-pointer ${
                    matrixSuite === "fitted"
                      ? "surface-card text-[var(--ink-primary)]"
                      : "text-[var(--ink-muted)]"
                  }`}
                >
                  Fitted Models
                </button>
                <button
                  type="button"
                  onClick={() => setMatrixSuite("multi")}
                  className={`px-2.5 py-1 rounded-md font-medium cursor-pointer ${
                    matrixSuite === "multi"
                      ? "surface-card text-[var(--ink-primary)]"
                      : "text-[var(--ink-muted)]"
                  }`}
                >
                  Hard &amp; Multi-Index
                </button>
                <button
                  type="button"
                  onClick={() => setMatrixSuite("vector")}
                  className={`px-2.5 py-1 rounded-md font-medium cursor-pointer ${
                    matrixSuite === "vector"
                      ? "surface-card text-[var(--ink-primary)]"
                      : "text-[var(--ink-muted)]"
                  }`}
                >
                  Vector-Vector (8)
                </button>
              </div>
            </div>
            <div className="space-y-4">
              {activeCases.map((c) => {
                const truthDisp = convertMiValue(c.true_mi_nats, unit);
                const estValues = compareMethods.map((mId) => {
                  const cell = activeMatrix[mId]?.[c.id];
                  return cell ? convertMiValue(cell.mean_mi_nats, unit) : 0;
                });
                const hasNeg = estValues.some((v) => v < 0);
                const minScale = hasNeg ? Math.min(-0.5, ...estValues) * 1.1 : 0;
                const maxScale = Math.max(
                  unit === "linfoot" ? 1.0 : unit === "bits" ? 1.5 : 1.05,
                  truthDisp * 1.12,
                  ...estValues
                );
                const span = maxScale - minScale || 1;
                const toPct = (v: number) =>
                  Math.min(100, Math.max(0, ((v - minScale) / span) * 100));
                const zeroPct = toPct(0);
                const truthPct = toPct(truthDisp);

                return (
                  <div key={c.id} className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold">{c.name}</span>
                      <span className="font-mono-num text-[var(--accent-verified)] font-medium">
                        Truth: {formatNum(truthDisp, 4)} {uLabel}
                      </span>
                    </div>
                    <div className="space-y-1">
                      {compareMethods.map((mId) => {
                        const cell = activeMatrix[mId]?.[c.id];
                        const mName = data.leaderboard.find((r) => r.method === mId)?.name ?? mId;
                        if (!cell) {
                          return (
                            <div key={mId} className="flex items-center gap-3 text-xs opacity-60">
                              <span className="w-36 truncate text-[var(--ink-secondary)]">
                                {mName}
                              </span>
                              <div className="flex-1 text-[11px] font-mono-num text-[var(--ink-muted)]">
                                Scalar-Y only (not evaluated on 16-D targets)
                              </div>
                              <span className="w-16 text-right font-mono-num text-[11px] text-[var(--ink-muted)]">
                                N/A
                              </span>
                            </div>
                          );
                        }
                        const estDisp = convertMiValue(cell.mean_mi_nats, unit);
                        const valPct = toPct(estDisp);
                        const barLeft = Math.min(zeroPct, valPct);
                        const barWidth = Math.max(0.8, Math.abs(valPct - zeroPct));
                        return (
                          <div key={mId} className="flex items-center gap-3 text-xs">
                            <span className="w-36 truncate text-[var(--ink-secondary)]">
                              {mName}
                            </span>
                            <div className="flex-1 h-4 rounded bg-[var(--bg-subtle)] relative overflow-hidden">
                              {hasNeg && (
                                <div
                                  className="absolute top-0 bottom-0 w-px bg-[var(--ink-muted)]/40"
                                  style={{ left: `${zeroPct}%` }}
                                />
                              )}
                              <div
                                className="absolute top-0 bottom-0 rounded transition-all"
                                style={{
                                  left: `${barLeft}%`,
                                  width: `${barWidth}%`,
                                  backgroundColor:
                                    estDisp < 0 ? "#dc2626" : getMethodColor(mId),
                                  opacity: 0.85,
                                }}
                              />
                              <div
                                className="absolute top-0 bottom-0 w-0.5 bg-[var(--accent-verified)]"
                                style={{ left: `${truthPct}%` }}
                                title={`Truth: ${formatNum(truthDisp, 4)}`}
                              />
                            </div>
                            <span className="w-16 text-right font-mono-num text-[11px]">
                              {formatNum(estDisp, 3)}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      <MethodDrawer
        entry={drawerMethod}
        cases={data.benchmarks.fitted_model_cases}
        fittedRow={drawerMethod ? data.fitted_matrix[drawerMethod.method] : undefined}
        paper={drawerMethod ? papersById[drawerMethod.paper_id] : undefined}
        unit={unit}
        onClose={() => setDrawerMethod(null)}
      />
    </div>
  );
}
