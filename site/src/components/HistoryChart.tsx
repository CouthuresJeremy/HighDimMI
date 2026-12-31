import { useMemo, useRef, useState } from "react";
import { RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import type { HistoricalPoint, UnitMode } from "../types";
import { convertErrorScale, errorUnitLabel, formatNum } from "../utils/metrics";

export type HistoryMetric =
  | "overall"
  | "models"
  | "multi-index"
  | "additive"
  | "fixed"
  | "vector-vector";

interface HistoryChartProps {
  points: HistoricalPoint[];
  unit: UnitMode;
  compact?: boolean;
  metric?: HistoryMetric;
  onMetricChange?: (m: HistoryMetric) => void;
  onSelectMethod?: (methodId: string) => void;
}

const HISTORY_SUITE_HINTS: Record<HistoryMetric, string> = {
  overall:
    "Average across all 4 suites. The large 3-nat linear High-MI case keeps 1948 Gaussian close to the top overall, even though it misses nonlinear cases.",
  models:
    "Fitted Models (9 diverse nonlinear, variance, heavy-tail, and region cases): error dropped by more than half from 1948 (0.361) to 2026 (0.161).",
  "multi-index":
    "Hard & Multi-Index (9 cases): XOR parity, trees, gates, correlated features, and 3-nat High-MI. Still wide open on pure multi-index interactions.",
  additive:
    "Additive Noise (16 to 1,024 features): shows steady progress keeping estimates stable as junk columns are added.",
  fixed:
    "Fixed Width (1,024 total features, signal squeezed into fewer columns): Separate Gaussian Flow (2024) leads this track.",
  "vector-vector":
    "Vector-Vector Track (1,024 X features paired with 16 Y features, 13 vector-capable methods): tests multi-dimensional concepts, nonlinear bijections, and high-MI subspaces.",
};

interface ViewBoxBounds {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
}

export function HistoryChart({
  points,
  unit,
  compact = false,
  metric: controlledMetric,
  onMetricChange,
  onSelectMethod,
}: HistoryChartProps) {
  const [internalMetric, setInternalMetric] = useState<HistoryMetric>("overall");
  const metric = controlledMetric ?? internalMetric;
  const setMetric = (m: HistoryMetric) => {
    setInternalMetric(m);
    onMetricChange?.(m);
  };
  const [hovered, setHovered] = useState<HistoricalPoint | null>(null);
  const [zoomBounds, setZoomBounds] = useState<ViewBoxBounds | null>(null);
  const [dragBox, setDragBox] = useState<{
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  } | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const eLabel = errorUnitLabel(unit);

  const getScore = (pt: HistoricalPoint): number | null => {
    if (metric === "models") return pt.models_rmse_nats;
    if (metric === "multi-index") return pt.multi_index_rmse_nats;
    if (metric === "additive") return pt.additive_rmse_nats;
    if (metric === "fixed") return pt.fixed_rmse_nats;
    if (metric === "vector-vector") return pt.vector_vector_rmse_nats;
    return pt.overall_rmse_nats;
  };

  const { years, enriched, frontierSteps, defaultBounds } = useMemo(() => {
    const validPoints = points.filter((p) => getScore(p) !== null);
    const uniqYears = Array.from(new Set(validPoints.map((p) => p.year))).sort((a, b) => a - b);
    const ordered = [...validPoints].sort((a, b) => {
      if (a.year !== b.year) return a.year - b.year;
      return (getScore(a) ?? 0) - (getScore(b) ?? 0);
    });

    let best = Number.POSITIVE_INFINITY;
    const withRec = ordered.map((pt) => {
      const val = getScore(pt) ?? 0;
      const isRec = val < best - 1e-12;
      if (isRec) best = val;
      return { pt, val, isRec, xIdx: uniqYears.indexOf(pt.year) };
    });

    let runningBest = Number.POSITIVE_INFINITY;
    const steps: Array<{ year: number; xIdx: number; bestVal: number }> = [];
    for (let i = 0; i < uniqYears.length; i++) {
      const yr = uniqYears[i];
      const inYear = withRec.filter((x) => x.pt.year === yr);
      for (const item of inYear) {
        if (item.val < runningBest - 1e-12) {
          runningBest = item.val;
        }
      }
      steps.push({ year: yr, xIdx: i, bestVal: runningBest });
    }

    const allDisp = withRec.map((x) => convertErrorScale(x.val, unit));
    const rawMin = Math.min(...allDisp);
    const rawMax = Math.max(...allDisp);
    const span = Math.max(0.08, rawMax - rawMin);
    const minV = Math.max(0, rawMin - span * 0.15);
    const maxV = rawMax + span * 0.12;

    return {
      years: uniqYears,
      enriched: withRec,
      frontierSteps: steps,
      defaultBounds: {
        xMin: -0.35,
        xMax: Math.max(1, uniqYears.length - 1) + 0.35,
        yMin: minV,
        yMax: maxV,
      },
    };
  }, [points, metric, unit]);

  const activeBounds = zoomBounds ?? defaultBounds;
  const isZoomed = zoomBounds !== null;

  const width = 860;
  const height = compact ? 290 : 350;
  const padL = 68;
  const padR = 34;
  const padT = 26;
  const padB = 46;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const xToPx = (xVal: number) =>
    padL + ((xVal - activeBounds.xMin) / (activeBounds.xMax - activeBounds.xMin || 1)) * plotW;

  const yToPx = (yVal: number) => {
    const frac = (yVal - activeBounds.yMin) / (activeBounds.yMax - activeBounds.yMin || 1);
    return padT + (1 - frac) * plotH;
  };

  const pxToData = (pxX: number, pxY: number) => {
    const xFrac = (pxX - padL) / plotW;
    const yFrac = 1 - (pxY - padT) / plotH;
    return {
      x: activeBounds.xMin + xFrac * (activeBounds.xMax - activeBounds.xMin),
      y: activeBounds.yMin + yFrac * (activeBounds.yMax - activeBounds.yMin),
    };
  };

  const getSvgCoords = (e: React.MouseEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg) return null;
    const rect = svg.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * width;
    const y = ((e.clientY - rect.top) / rect.height) * height;
    return {
      x: Math.max(padL, Math.min(width - padR, x)),
      y: Math.max(padT, Math.min(padT + plotH, y)),
    };
  };

  const handleMouseDown = (e: React.MouseEvent<SVGSVGElement>) => {
    const coords = getSvgCoords(e);
    if (!coords) return;
    setDragBox({ x0: coords.x, y0: coords.y, x1: coords.x, y1: coords.y });
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!dragBox) return;
    const coords = getSvgCoords(e);
    if (!coords) return;
    setDragBox((prev) => (prev ? { ...prev, x1: coords.x, y1: coords.y } : null));
  };

  const handleMouseUp = () => {
    if (!dragBox) return;
    const minPxX = Math.min(dragBox.x0, dragBox.x1);
    const maxPxX = Math.max(dragBox.x0, dragBox.x1);
    const minPxY = Math.min(dragBox.y0, dragBox.y1);
    const maxPxY = Math.max(dragBox.y0, dragBox.y1);
    setDragBox(null);

    if (maxPxX - minPxX < 18 || maxPxY - minPxY < 14) return;
    const topLeft = pxToData(minPxX, minPxY);
    const bottomRight = pxToData(maxPxX, maxPxY);
    setZoomBounds({
      xMin: topLeft.x,
      xMax: bottomRight.x,
      yMin: Math.max(0, bottomRight.y),
      yMax: topLeft.y,
    });
  };

  const zoomByFactor = (factor: number) => {
    const cx = (activeBounds.xMin + activeBounds.xMax) / 2;
    const cy = (activeBounds.yMin + activeBounds.yMax) / 2;
    const halfW = ((activeBounds.xMax - activeBounds.xMin) / 2) * factor;
    const halfH = ((activeBounds.yMax - activeBounds.yMin) / 2) * factor;
    const next: ViewBoxBounds = {
      xMin: Math.max(defaultBounds.xMin, cx - halfW),
      xMax: Math.min(defaultBounds.xMax, cx + halfW),
      yMin: Math.max(0, cy - halfH),
      yMax: Math.min(defaultBounds.yMax + 0.05, cy + halfH),
    };
    if (
      next.xMax - next.xMin >= defaultBounds.xMax - defaultBounds.xMin - 0.05 &&
      next.yMax - next.yMin >= defaultBounds.yMax - defaultBounds.yMin - 0.01
    ) {
      setZoomBounds(null);
    } else {
      setZoomBounds(next);
    }
  };

  const zoomModernFrontier = () => {
    const idx2017 = Math.max(0, years.indexOf(2017));
    const modernPts = enriched.filter((e) => e.pt.year >= 2017);
    const frontierVals = modernPts
      .map((e) => convertErrorScale(e.val, unit))
      .sort((a, b) => a - b);
    const minY = Math.max(0, (frontierVals[0] ?? 0.2) - 0.015);
    const maxY = (frontierVals[Math.min(frontierVals.length - 1, 7)] ?? 0.32) + 0.025;
    setZoomBounds({
      xMin: idx2017 - 0.35,
      xMax: years.length - 1 + 0.35,
      yMin: minY,
      yMax: maxY,
    });
  };

  // Step path directly through exact year positions (no offset!)
  const stepPath = frontierSteps
    .map((s, i) => {
      const x = xToPx(s.xIdx);
      const y = yToPx(convertErrorScale(s.bestVal, unit));
      if (i === 0) return `M ${x.toFixed(1)} ${y.toFixed(1)}`;
      const prevY = yToPx(convertErrorScale(frontierSteps[i - 1].bestVal, unit));
      return `L ${x.toFixed(1)} ${prevY.toFixed(1)} L ${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(" ");

  const ticks = Array.from(
    { length: 5 },
    (_, i) => activeBounds.yMin + (i / 4) * (activeBounds.yMax - activeBounds.yMin)
  );

  // Place record dots DEAD-CENTER on the step line (dx = 0).
  // Only nudge non-record dots slightly if they sit within 11px vertically of another dot in the same year.
  const dotOffsets = useMemo(() => {
    const map: Record<string, number> = {};
    const byYear: Record<number, typeof enriched> = {};
    for (const item of enriched) {
      if (!byYear[item.pt.year]) byYear[item.pt.year] = [];
      byYear[item.pt.year].push(item);
    }
    for (const group of Object.values(byYear)) {
      const placedY: Array<{ y: number; dx: number }> = [];
      // Place record dots first at dx = 0 so they always sit strictly on the green corner
      const sortedGroup = [...group].sort((a, b) => Number(b.isRec) - Number(a.isRec));
      for (const item of sortedGroup) {
        const py = yToPx(convertErrorScale(item.val, unit));
        if (item.isRec) {
          map[item.pt.method] = 0;
          placedY.push({ y: py, dx: 0 });
          continue;
        }
        const colliding = placedY.filter((p) => Math.abs(p.y - py) < 11);
        if (colliding.length === 0) {
          map[item.pt.method] = 0;
          placedY.push({ y: py, dx: 0 });
        } else {
          const candidates = [10, -10, 18, -18];
          const chosen =
            candidates.find((c) => colliding.every((p) => Math.abs(p.dx - c) >= 8)) ?? 12;
          map[item.pt.method] = chosen;
          placedY.push({ y: py, dx: chosen });
        }
      }
    }
    return map;
  }, [enriched, activeBounds, unit]);

  // Collision-free label layout: avoids plot edges, dots, the green frontier line, and other labels
  const placedLabels = useMemo(() => {
    const labelH = 15;
    const minX = padL + 6;
    const maxX = width - padR - 6;
    const minY = padT + 4;
    const maxY = padT + plotH - 6;

    // Collect all visible data dots for overlap checks
    const allDots = enriched.map((item) => ({
      method: item.pt.method,
      x: xToPx(item.xIdx) + (dotOffsets[item.pt.method] ?? 0),
      y: yToPx(convertErrorScale(item.val, unit)),
    }));

    // Collect all green step-line segments (horizontal + vertical)
    const segments: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
    for (let i = 1; i < frontierSteps.length; i++) {
      const prev = frontierSteps[i - 1];
      const curr = frontierSteps[i];
      const x1 = xToPx(prev.xIdx);
      const y1 = yToPx(convertErrorScale(prev.bestVal, unit));
      const x2 = xToPx(curr.xIdx);
      const y2 = yToPx(convertErrorScale(curr.bestVal, unit));
      segments.push({ x1, y1, x2, y2: y1 });
      if (Math.abs(y2 - y1) > 0.5) {
        segments.push({ x1: x2, y1, x2, y2 });
      }
    }

    type Box = { x0: number; y0: number; x1: number; y1: number };
    const boxesOverlap = (a: Box, b: Box, pad = 2) =>
      !(
        a.x1 + pad < b.x0 ||
        a.x0 - pad > b.x1 ||
        a.y1 + pad < b.y0 ||
        a.y0 - pad > b.y1
      );

    const segHitsBox = (s: { x1: number; y1: number; x2: number; y2: number }, b: Box) => {
      const sx0 = Math.min(s.x1, s.x2);
      const sx1 = Math.max(s.x1, s.x2);
      const sy0 = Math.min(s.y1, s.y2);
      const sy1 = Math.max(s.y1, s.y2);
      // Axis-aligned segment intersection with expanded box
      return !(sx1 < b.x0 - 2 || sx0 > b.x1 + 2 || sy1 < b.y0 - 2 || sy0 > b.y1 + 2);
    };

    const targets = enriched
      .filter((item) => item.isRec || isZoomed)
      .filter((item) => {
        const px = xToPx(item.xIdx) + (dotOffsets[item.pt.method] ?? 0);
        const py = yToPx(convertErrorScale(item.val, unit));
        return px >= padL - 2 && px <= width - padR + 2 && py >= padT - 2 && py <= padT + plotH + 2;
      })
      .sort((a, b) => Number(b.isRec) - Number(a.isRec) || a.xIdx - b.xIdx);

    const placed: Box[] = [];
    const results: Record<
      string,
      {
        text: string;
        x: number;
        y: number;
        anchor: "start" | "middle" | "end";
        dotX: number;
        dotY: number;
        showLeader: boolean;
        leaderX: number;
        leaderY: number;
      }
    > = {};

    for (const item of targets) {
      const dotX = xToPx(item.xIdx) + (dotOffsets[item.pt.method] ?? 0);
      const dotY = yToPx(convertErrorScale(item.val, unit));
      const text = `${item.pt.name} (${formatNum(convertErrorScale(item.val, unit), 3)})`;
      const w = text.length * 5.8 + 10;

      const candidates: Array<{
        x: number;
        y: number;
        anchor: "start" | "middle" | "end";
        pref: number;
      }> = [
        { x: dotX + 10, y: dotY - 11, anchor: "start", pref: 0 },
        { x: dotX, y: dotY - 13, anchor: "middle", pref: 1 },
        { x: dotX - 10, y: dotY - 11, anchor: "end", pref: 2 },
        { x: dotX + 10, y: dotY + 19, anchor: "start", pref: 3 },
        { x: dotX, y: dotY + 20, anchor: "middle", pref: 4 },
        { x: dotX - 10, y: dotY + 19, anchor: "end", pref: 5 },
        { x: dotX + 10, y: dotY - 26, anchor: "start", pref: 14 },
        { x: dotX, y: dotY - 28, anchor: "middle", pref: 15 },
        { x: dotX - 10, y: dotY - 26, anchor: "end", pref: 16 },
        { x: dotX + 10, y: dotY + 33, anchor: "start", pref: 18 },
        { x: dotX, y: dotY + 34, anchor: "middle", pref: 19 },
        { x: dotX - 10, y: dotY + 33, anchor: "end", pref: 20 },
        { x: dotX, y: dotY - 42, anchor: "middle", pref: 30 },
        { x: dotX + 10, y: dotY - 42, anchor: "start", pref: 31 },
        { x: dotX - 10, y: dotY - 42, anchor: "end", pref: 32 },
      ];

      let bestCand = candidates[0];
      let bestBox: Box = { x0: dotX, y0: dotY - 20, x1: dotX + w, y1: dotY - 5 };
      let bestScore = Number.POSITIVE_INFINITY;

      for (const c of candidates) {
        let tx = c.x;
        let x0 = c.anchor === "start" ? tx : c.anchor === "end" ? tx - w : tx - w / 2;
        let x1 = x0 + w;

        // Soft-clamp horizontally inside plot bounds so edge labels stay fully readable
        if (x0 < minX) {
          const shift = minX - x0;
          x0 += shift;
          x1 += shift;
          tx += shift;
        } else if (x1 > maxX) {
          const shift = x1 - maxX;
          x0 -= shift;
          x1 -= shift;
          tx -= shift;
        }

        const y0 = c.y - 11;
        const y1 = y0 + labelH;
        const box: Box = { x0, y0, x1, y1 };

        let score = c.pref;
        if (y0 < minY) score += 10000 + (minY - y0) * 50;
        if (y1 > maxY) score += 10000 + (y1 - maxY) * 50;
        if (x0 < minX - 1 || x1 > maxX + 1) score += 8000;

        for (const pBox of placed) {
          if (boxesOverlap(box, pBox, 3)) score += 600;
        }
        for (const d of allDots) {
          if (d.x >= x0 - 7 && d.x <= x1 + 7 && d.y >= y0 - 7 && d.y <= y1 + 7) {
            score += 350;
          }
        }
        for (const seg of segments) {
          if (segHitsBox(seg, box)) score += 260;
        }

        if (score < bestScore) {
          bestScore = score;
          bestCand = { ...c, x: tx };
          bestBox = box;
        }
      }

      placed.push(bestBox);
      const centerX = (bestBox.x0 + bestBox.x1) / 2;
      const nearY = dotY < bestBox.y0 ? bestBox.y0 : bestBox.y1;
      const dist = Math.hypot(centerX - dotX, (bestBox.y0 + bestBox.y1) / 2 - dotY);
      results[item.pt.method] = {
        text,
        x: bestCand.x,
        y: bestCand.y,
        anchor: bestCand.anchor,
        dotX,
        dotY,
        showLeader: dist > 26 && Math.abs((bestBox.y0 + bestBox.y1) / 2 - dotY) > 18,
        leaderX: Math.max(bestBox.x0 + 6, Math.min(bestBox.x1 - 6, dotX)),
        leaderY: nearY,
      };
    }

    return results;
  }, [enriched, frontierSteps, dotOffsets, activeBounds, unit, isZoomed]);

  const clipId = compact ? "history-clip-compact" : "history-clip-full";

  return (
    <div className="space-y-3">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div>
          <h3 className="font-editorial text-xl font-semibold">
            Progress Across the Ages (1948 to 2026)
          </h3>
          <p className="text-xs text-[var(--ink-secondary)] mt-0.5">
            {HISTORY_SUITE_HINTS[metric]}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 max-w-full min-w-0">
          <div className="flex flex-wrap items-center gap-1 p-1 rounded-lg subtle-panel text-xs max-w-full">
            {(
              [
                { id: "overall", label: "Overall" },
                { id: "models", label: "Models" },
                { id: "multi-index", label: "Multi-Idx" },
                { id: "additive", label: "Additive" },
                { id: "fixed", label: "Fixed Width" },
                { id: "vector-vector", label: "Vec-Vec" },
              ] as Array<{ id: HistoryMetric; label: string }>
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  setMetric(m.id);
                  setZoomBounds(null);
                }}
                className={`px-2.5 py-1 rounded-md font-medium whitespace-nowrap cursor-pointer ${
                  metric === m.id
                    ? "surface-card text-[var(--ink-primary)] shadow-xs"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          {/* Zoom controls */}
          <div className="flex items-center gap-1 p-1 rounded-lg subtle-panel text-xs">
            <button
              type="button"
              onClick={zoomModernFrontier}
              className="px-2 py-1 rounded-md font-medium text-[var(--accent-primary)] hover:bg-[var(--bg-surface)] whitespace-nowrap cursor-pointer"
              title="Zoom into 2017 to 2026 frontier"
            >
              Zoom 2017+
            </button>
            <button
              type="button"
              onClick={() => zoomByFactor(0.65)}
              aria-label="Zoom in"
              className="p-1 rounded-md text-[var(--ink-secondary)] hover:bg-[var(--bg-surface)] cursor-pointer"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => zoomByFactor(1.45)}
              aria-label="Zoom out"
              disabled={!isZoomed}
              className="p-1 rounded-md text-[var(--ink-secondary)] hover:bg-[var(--bg-surface)] disabled:opacity-35 cursor-pointer"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            {isZoomed && (
              <button
                type="button"
                onClick={() => setZoomBounds(null)}
                aria-label="Reset zoom"
                className="px-1.5 py-1 rounded-md text-[var(--ink-secondary)] hover:bg-[var(--bg-surface)] inline-flex items-center gap-1 cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" />
                Reset
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Fixed-height hover readout */}
      <div className="px-3.5 rounded-lg subtle-panel text-xs h-[42px] overflow-hidden flex items-center justify-between gap-3">
        {hovered ? (
          <>
            <div className="flex items-center gap-2 min-w-0 truncate">
              <span className="font-mono-num font-semibold text-[var(--accent-primary)] shrink-0">
                {hovered.year}
              </span>
              <span className="font-semibold text-[var(--ink-primary)] truncate">
                {hovered.name}
              </span>
              <span className="text-[var(--ink-muted)] truncate hidden sm:inline">
                ({hovered.author})
              </span>
            </div>
            <div className="font-mono-num text-[11px] flex items-center gap-3 shrink-0">
              <span>
                RMSE:{" "}
                <strong>{formatNum(convertErrorScale(getScore(hovered) ?? 0, unit), 4)}</strong>{" "}
                {eLabel}
              </span>
              <span className="text-[var(--ink-muted)] hidden sm:inline">
                Null: {formatNum(convertErrorScale(hovered.null_rmse_nats, unit), 4)} {eLabel}
              </span>
            </div>
          </>
        ) : (
          <span className="text-[var(--ink-muted)] truncate">
            Green line marks the best-so-far frontier. Drag a box on the chart to zoom, or click a
            dot for full details.
          </span>
        )}
      </div>

      <div className="w-full overflow-x-auto">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${width} ${height}`}
          className="w-full min-w-[580px] h-auto select-none cursor-crosshair"
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={() => setDragBox(null)}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={padL - 8} y={padT - 12} width={plotW + 16} height={plotH + 22} />
            </clipPath>
          </defs>

          {/* Grid lines */}
          {ticks.map((t, idx) => {
            const y = yToPx(t);
            return (
              <g key={idx}>
                <line
                  x1={padL}
                  x2={width - padR}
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
                  {t.toFixed(3)}
                </text>
              </g>
            );
          })}

          {/* X-axis milestone years */}
          {years.map((yr, idx) => {
            const x = xToPx(idx);
            if (x < padL - 2 || x > width - padR + 2) return null;
            return (
              <g key={yr}>
                <line
                  x1={x}
                  x2={x}
                  y1={padT + plotH}
                  y2={padT + plotH + 6}
                  stroke="var(--border-hairline)"
                />
                <text
                  x={x}
                  y={padT + plotH + 22}
                  textAnchor="middle"
                  fill="var(--ink-secondary)"
                  fontSize="11"
                  className="font-mono-num"
                >
                  {yr}
                </text>
              </g>
            );
          })}

          <text
            x={15}
            y={padT + plotH / 2}
            textAnchor="middle"
            fill="var(--ink-muted)"
            fontSize="11"
            transform={`rotate(-90 15 ${padT + plotH / 2})`}
          >
            RMSE ({eLabel}, lower is better)
          </text>

          {/* Clipped plot region */}
          <g clipPath={`url(#${clipId})`}>
            {/* Step frontier line */}
            <path
              d={stepPath}
              fill="none"
              stroke="var(--accent-verified)"
              strokeWidth="2.4"
              strokeLinejoin="round"
            />

            {/* Data points */}
            {enriched.map(({ pt, val, isRec, xIdx }) => {
              const x = xToPx(xIdx) + (dotOffsets[pt.method] ?? 0);
              const y = yToPx(convertErrorScale(val, unit));
              const isLit = pt.origin === "Literature Baseline";
              const fill = isRec
                ? "var(--accent-verified)"
                : isLit
                  ? "var(--ink-muted)"
                  : "var(--accent-primary)";

              return (
                <g
                  key={pt.method}
                  className="cursor-pointer"
                  onMouseEnter={() => setHovered(pt)}
                  onMouseLeave={() => setHovered(null)}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectMethod?.(pt.method);
                  }}
                >
                  <circle
                    cx={x}
                    cy={y}
                    r={isRec ? 5.8 : 4.4}
                    fill={fill}
                    fillOpacity={isRec ? 1 : 0.82}
                    stroke="var(--bg-surface)"
                    strokeWidth="1.6"
                  />
                </g>
              );
            })}

            {/* Collision-free labels rendered on top of lines and dots */}
            {enriched.map(({ pt, isRec }) => {
              const lbl = placedLabels[pt.method];
              if (!lbl) return null;
              return (
                <g key={`lbl-${pt.method}`} className="pointer-events-none">
                  {lbl.showLeader && (
                    <line
                      x1={lbl.dotX}
                      y1={lbl.dotY}
                      x2={lbl.leaderX}
                      y2={lbl.leaderY}
                      stroke="var(--ink-muted)"
                      strokeWidth="1"
                      strokeDasharray="2 2"
                      strokeOpacity="0.65"
                    />
                  )}
                  <text
                    x={lbl.x}
                    y={lbl.y}
                    textAnchor={lbl.anchor}
                    fill="var(--ink-primary)"
                    fontSize="10.5"
                    fontWeight={isRec ? "600" : "500"}
                    style={{
                      paintOrder: "stroke",
                      stroke: "var(--bg-surface)",
                      strokeWidth: 4,
                      strokeLinejoin: "round",
                    }}
                  >
                    {lbl.text}
                  </text>
                </g>
              );
            })}

            {/* Rubberband zoom selection box */}
            {dragBox && (
              <rect
                x={Math.min(dragBox.x0, dragBox.x1)}
                y={Math.min(dragBox.y0, dragBox.y1)}
                width={Math.abs(dragBox.x1 - dragBox.x0)}
                height={Math.abs(dragBox.y1 - dragBox.y0)}
                fill="var(--accent-primary)"
                fillOpacity="0.12"
                stroke="var(--accent-primary)"
                strokeWidth="1.2"
                strokeDasharray="4 3"
              />
            )}
          </g>
        </svg>
      </div>

      <div className="flex flex-wrap items-center gap-4 text-[11px] text-[var(--ink-muted)]">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-full bg-[var(--accent-verified)] inline-block" />
          Frontier record (on the green line)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-full bg-[var(--ink-muted)] inline-block" />
          Literature baseline
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-full bg-[var(--accent-primary)] inline-block" />
          HighDimMI fitted-model method
        </span>
      </div>
    </div>
  );
}
