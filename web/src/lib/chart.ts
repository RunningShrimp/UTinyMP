/** 折线的几何计算：纯函数，不碰 React（方便单独自检）。 */

export type Point = { x: number; y: number };

export type Bounds = { minX: number; maxX: number; minY: number; maxY: number };

/** 点集的取值范围；空点集返回 null（没数据就不画，也不补 0）。 */
export function bounds(points: Point[]): Bounds | null {
  if (points.length === 0) return null;
  let minX = points[0].x;
  let maxX = points[0].x;
  let minY = points[0].y;
  let maxY = points[0].y;
  for (const point of points) {
    if (point.x < minX) minX = point.x;
    if (point.x > maxX) maxX = point.x;
    if (point.y < minY) minY = point.y;
    if (point.y > maxY) maxY = point.y;
  }
  return { minX, maxX, minY, maxY };
}

/**
 * 把点集缩放成画布坐标（y 翻转：值大的在上）。
 * 返回 SVG polyline 的 points 串；空点集返回空串。
 */
export function toPolyline(points: Point[], width: number, height: number, pad = 4): string {
  const box = bounds(points);
  if (!box) return "";
  const innerWidth = Math.max(1, width - pad * 2);
  const innerHeight = Math.max(1, height - pad * 2);
  const spanX = box.maxX - box.minX;
  const spanY = box.maxY - box.minY;
  return points
    .map((point) => {
      const x =
        spanX === 0
          ? pad + innerWidth / 2
          : pad + ((point.x - box.minX) / spanX) * innerWidth;
      const y =
        spanY === 0
          ? pad + innerHeight / 2
          : pad + innerHeight - ((point.y - box.minY) / spanY) * innerHeight;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(" ");
}

/** 计算多条序列的联合取值范围；忽略非有限坐标，全部为空或无效时返回 null。 */
export function combinedBounds(seriesList: Point[][]): Bounds | null {
  let box: Bounds | null = null;
  for (const points of seriesList) {
    for (const point of points) {
      if (!Number.isFinite(point.x) || !Number.isFinite(point.y)) continue;
      if (box === null) {
        box = { minX: point.x, maxX: point.x, minY: point.y, maxY: point.y };
        continue;
      }
      if (point.x < box.minX) box.minX = point.x;
      if (point.x > box.maxX) box.maxX = point.x;
      if (point.y < box.minY) box.minY = point.y;
      if (point.y > box.maxY) box.maxY = point.y;
    }
  }
  return box;
}

/** 在指定联合边界 box 内将点集映射为 SVG polyline points 串。 */
export function toPolylineInBounds(
  points: Point[],
  box: Bounds,
  width: number,
  height: number,
  pad = 4,
): string {
  if (points.length === 0) return "";
  const innerWidth = Math.max(1, width - pad * 2);
  const innerHeight = Math.max(1, height - pad * 2);
  const spanX = box.maxX - box.minX;
  const spanY = box.maxY - box.minY;
  return points
    .map((point) => {
      const x =
        spanX === 0
          ? pad + innerWidth / 2
          : pad + ((point.x - box.minX) / spanX) * innerWidth;
      const y =
        spanY === 0
          ? pad + innerHeight / 2
          : pad + innerHeight - ((point.y - box.minY) / spanY) * innerHeight;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(" ");
}

/** 根据 SVG X 坐标在指定边界内查找距离最近的采样点下标。 */
export function nearestPointIndex(
  points: Point[],
  box: Bounds,
  svgX: number,
  width: number,
  pad = 4,
): number | null {
  if (points.length === 0 || !Number.isFinite(svgX)) return null;
  const innerWidth = Math.max(1, width - pad * 2);
  const spanX = box.maxX - box.minX;
  let bestIndex = 0;
  let bestDist = Number.POSITIVE_INFINITY;
  for (let i = 0; i < points.length; i += 1) {
    const px =
      spanX === 0
        ? pad + innerWidth / 2
        : pad + ((points[i].x - box.minX) / spanX) * innerWidth;
    const dist = Math.abs(px - svgX);
    if (dist < bestDist) {
      bestDist = dist;
      bestIndex = i;
    }
  }
  return bestIndex;
}

