import { toPolyline, type Point } from "../lib/chart";

type Props = {
  title: string;
  unit: string;
  points: Point[];
  xLabel: string;
};

const WIDTH = 460;
const HEIGHT = 120;

/** 一条指标折线：自己画的 SVG，不引图表库（几行代码不值得多一个依赖）。 */
export function MetricChart({ title, unit, points, xLabel }: Props) {
  if (points.length === 0) {
    return (
      <div className="chart">
        <h4>{title}</h4>
        <p className="muted">没有采样点</p>
      </div>
    );
  }
  const ys = points.map((point) => point.y);
  const min = Math.min(...ys);
  const max = Math.max(...ys);
  const last = points[points.length - 1];
  return (
    <div className="chart">
      <h4>{title}</h4>
      <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={title}>
        <polyline
          points={toPolyline(points, WIDTH, HEIGHT)}
          fill="none"
          stroke="currentColor"
          strokeWidth="1.5"
        />
      </svg>
      <p className="muted">
        {xLabel} {last.x} · 最小 {min.toFixed(3)}
        {unit} · 最大 {max.toFixed(3)}
        {unit} · 最新 {last.y.toFixed(3)}
        {unit}
      </p>
    </div>
  );
}
