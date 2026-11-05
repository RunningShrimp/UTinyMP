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
