import { useState, type KeyboardEvent, type MouseEvent } from "react";
import {
  combinedBounds,
  nearestPointIndex,
  toPolylineInBounds,
  type Bounds,
  type Point,
} from "../lib/chart";

type Props = {
  title: string;
  unit: string;
  points: Point[];
  xLabel: string;
  secondaryPoints?: Point[];
  secondaryLabel?: string;
  hoverable?: boolean;
  yLimit?: number | null;
};

const WIDTH = 460;
const HEIGHT = 120;
const PAD = 4;

function mapX(value: number, box: Bounds): number {
  const inner = Math.max(1, WIDTH - PAD * 2);
  const span = box.maxX - box.minX;
  return span === 0 ? PAD + inner / 2 : PAD + ((value - box.minX) / span) * inner;
}

function mapY(value: number, box: Bounds): number {
  const inner = Math.max(1, HEIGHT - PAD * 2);
  const span = box.maxY - box.minY;
  return span === 0 ? PAD + inner / 2 : PAD + inner - ((value - box.minY) / span) * inner;
}

function computeChartBox(points: Point[], secondary: Point[], limit: number | null): Bounds | null {
  const series: Point[][] = [];
  if (points.length > 0) series.push(points);
  if (secondary.length > 0) series.push(secondary);
  if (series.length === 0) return null;
  if (limit !== null && Number.isFinite(limit)) {
    const base = combinedBounds(series);
    if (base !== null) series.push([{ x: base.minX, y: limit }]);
  }
  return combinedBounds(series);
}

function nearestByX(points: Point[], targetX: number): Point | null {
  if (points.length === 0) return null;
  let best = points[0];
  let bestDist = Math.abs(points[0].x - targetX);
  for (let i = 1; i < points.length; i += 1) {
    const dist = Math.abs(points[i].x - targetX);
    if (dist < bestDist) {
      bestDist = dist;
      best = points[i];
    }
  }
  return best;
}

function formatSummary(points: Point[], unit: string, xLabel: string, prefix?: string): string {
  if (points.length === 0) return "暂无主序列采样";
  let min = points[0].y;
  let max = points[0].y;
  for (let i = 1; i < points.length; i += 1) {
    if (points[i].y < min) min = points[i].y;
    if (points[i].y > max) max = points[i].y;
  }
  const last = points[points.length - 1];
  const stats = `${xLabel} ${last.x} · 最小 ${min.toFixed(3)}${unit} · 最大 ${max.toFixed(3)}${unit} · 最新 ${last.y.toFixed(3)}${unit}`;
  return prefix ? `${prefix} · ${stats}` : stats;
}

type OverlayProps = {
  box: Bounds;
  activePoint: Point | null;
  primaryPoint: Point | null;
  secondaryMatch: Point | null;
  limit: number | null;
};

function ChartOverlays({ box, activePoint, primaryPoint, secondaryMatch, limit }: OverlayProps) {
  const limitY = limit !== null && Number.isFinite(limit) ? mapY(limit, box) : null;
  const lineX = activePoint ? mapX(activePoint.x, box) : null;
  const cx = primaryPoint ? mapX(primaryPoint.x, box) : null;
  const cy = primaryPoint ? mapY(primaryPoint.y, box) : null;
  const sx = secondaryMatch ? mapX(secondaryMatch.x, box) : null;
  const sy = secondaryMatch ? mapY(secondaryMatch.y, box) : null;
  return (
    <>
      {limitY !== null ? (
        <line x1={PAD} y1={limitY} x2={WIDTH - PAD} y2={limitY} stroke="var(--bad)" strokeWidth="1" strokeDasharray="4 4" className="chart-limit-line" />
      ) : null}
      {lineX !== null ? (
        <line x1={lineX} y1={PAD} x2={lineX} y2={HEIGHT - PAD} stroke="var(--line-strong)" strokeWidth="1" className="chart-crosshair" />
      ) : null}
      {cx !== null && cy !== null ? (
        <circle cx={cx} cy={cy} r="3.5" fill="var(--accent)" className="chart-dot-primary" />
      ) : null}
      {sx !== null && sy !== null ? (
        <circle cx={sx} cy={sy} r="3" fill="var(--warn)" className="chart-dot-secondary" />
      ) : null}
    </>
  );
}

type LegendProps = { title: string; secondaryLabel: string | null; limit: number | null; unit: string };

function ChartLegend({ title, secondaryLabel, limit, unit }: LegendProps) {
  if (!secondaryLabel && limit === null) return null;
  return (
    <div className="chart-legend" aria-label={`${title} 图例`}>
      <span className="chart-legend-item">
        <span className="chart-swatch chart-swatch-primary" />
        <span>{title}</span>
      </span>
      {secondaryLabel ? (
        <span className="chart-legend-item">
          <span className="chart-swatch chart-swatch-secondary" />
          <span>{secondaryLabel}</span>
        </span>
      ) : null}
      {limit !== null && Number.isFinite(limit) ? (
        <span className="chart-legend-item">
          <span className="chart-swatch chart-swatch-limit" />
          <span>上限 {limit.toFixed(0)}{unit}</span>
        </span>
      ) : null}
    </div>
  );
}

function useChartHover(anchorSeries: Point[], box: Bounds | null, hoverable: boolean) {
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  function onMove(event: MouseEvent<SVGSVGElement>): void {
    if (!hoverable || box === null) return;
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const svgX = ((event.clientX - rect.left) / rect.width) * WIDTH;
    setHoverIndex(nearestPointIndex(anchorSeries, box, svgX, WIDTH, PAD));
  }
  function onKeyDown(event: KeyboardEvent<SVGSVGElement>): void {
    if (!hoverable || anchorSeries.length === 0) return;
    if (event.key === "Escape") { setHoverIndex(null); return; }
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      setHoverIndex((prev) => (prev === null ? anchorSeries.length - 1 : Math.max(0, prev - 1)));
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      setHoverIndex((prev) => (prev === null ? 0 : Math.min(anchorSeries.length - 1, prev + 1)));
    }
  }
  const activePoint =
    hoverable && hoverIndex !== null && anchorSeries[hoverIndex] ? anchorSeries[hoverIndex] : null;
  return { hoverable, activePoint, onMove, onKeyDown, clear: () => setHoverIndex(null) };
}

type ChartBodyProps = {
  title: string;
  unit: string;
  xLabel: string;
  points: Point[];
  secondaryPoints: Point[];
  secondaryText: string | null;
  box: Bounds;
  validLimit: number | null;
  anchorSeries: Point[];
  hover: ReturnType<typeof useChartHover>;
};

function ChartBody(props: ChartBodyProps) {
  const { title, unit, xLabel, points, secondaryPoints, secondaryText, box, validLimit, anchorSeries, hover } = props;
  const secondaryMatch = hover.activePoint && secondaryPoints.length > 0
    ? (points.length > 0 ? nearestByX(secondaryPoints, hover.activePoint.x) : hover.activePoint)
    : null;
  const primaryDisplay = hover.activePoint && points.length > 0 ? hover.activePoint : null;
  const summaryPrefix = points.length === 0 && secondaryText
    ? `主序列暂无采样 · ${secondaryText}`
    : undefined;
  return (
    <div className="chart">
      <div className="chart-head">
        <h4>{title}</h4>
        <ChartLegend title={title} secondaryLabel={secondaryText} limit={validLimit} unit={unit} />
      </div>
      <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={title} className={hover.hoverable ? "chart-svg-hoverable" : undefined} tabIndex={hover.hoverable ? 0 : undefined} onMouseMove={hover.hoverable ? hover.onMove : undefined} onMouseLeave={hover.hoverable ? hover.clear : undefined} onBlur={hover.hoverable ? hover.clear : undefined} onKeyDown={hover.hoverable ? hover.onKeyDown : undefined}>
        {points.length > 0 ? <polyline points={toPolylineInBounds(points, box, WIDTH, HEIGHT, PAD)} fill="none" stroke="currentColor" strokeWidth="1.5" className="chart-line-primary" /> : null}
        {secondaryPoints.length > 0 ? <polyline points={toPolylineInBounds(secondaryPoints, box, WIDTH, HEIGHT, PAD)} fill="none" stroke="var(--warn)" strokeWidth="1.5" strokeDasharray="5 3" className="chart-line-secondary" /> : null}
        <ChartOverlays box={box} activePoint={hover.activePoint} primaryPoint={primaryDisplay} secondaryMatch={secondaryMatch} limit={validLimit} />
      </svg>
      {hover.activePoint ? (
        <p className="chart-readout" aria-live="polite">
          {xLabel} {hover.activePoint.x}
          {primaryDisplay ? ` · ${title} ${primaryDisplay.y.toFixed(3)}${unit}` : ""}
          {secondaryMatch ? ` · ${secondaryText ?? "对比"} ${secondaryMatch.y.toFixed(3)}${unit}` : ""}
        </p>
      ) : (
        <p className="muted">{formatSummary(anchorSeries, unit, xLabel, summaryPrefix)}</p>
      )}
    </div>
  );
}

/** 一条或双条指标折线：纯 SVG + 令牌色，不引图表库，支持上限线与悬停读数。 */
export function MetricChart({
  title, unit, points, xLabel, secondaryPoints = [], secondaryLabel, hoverable = false, yLimit = null,
}: Props) {
  const validLimit = yLimit !== null && Number.isFinite(yLimit) ? yLimit : null;
  const box = computeChartBox(points, secondaryPoints, validLimit);
  const anchorSeries = points.length > 0 ? points : secondaryPoints;
  const hover = useChartHover(anchorSeries, box, hoverable);
  if (box === null) {
    return (
      <div className="chart">
        <h4>{title}</h4>
        <p className="muted">没有采样点</p>
      </div>
    );
  }
  const secondaryText = secondaryPoints.length > 0 ? (secondaryLabel ?? "对比曲线") : null;
  return <ChartBody title={title} unit={unit} xLabel={xLabel} points={points} secondaryPoints={secondaryPoints} secondaryText={secondaryText} box={box} validLimit={validLimit} anchorSeries={anchorSeries} hover={hover} />;
}
