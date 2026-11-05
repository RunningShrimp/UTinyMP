// 折线几何的自检：node web/scripts/check_chart.mjs（不引第三方测试框架）。
import assert from "node:assert/strict";
import { bounds, toPolyline } from "../src/lib/chart.ts";

const points = [
  { x: 1, y: 1 },
  { x: 2, y: 3 },
  { x: 3, y: 2 },
];

assert.deepEqual(bounds(points), { minX: 1, maxX: 3, minY: 1, maxY: 3 });
assert.equal(bounds([]), null);
assert.equal(toPolyline([], 100, 40), "");

const line = toPolyline(points, 100, 40, 4);
const coords = line.split(" ").map((item) => item.split(",").map(Number));
assert.equal(coords.length, 3);
// x 从左到右递增，y 翻转：值最大的点 y 最小。
assert.ok(coords[0][0] < coords[1][0] && coords[1][0] < coords[2][0]);
assert.ok(coords[1][1] < coords[0][1] && coords[1][1] < coords[2][1]);
// 点都在画布内（留 4 像素边）。
for (const [x, y] of coords) {
  assert.ok(x >= 4 && x <= 96, `x 越界：${x}`);
  assert.ok(y >= 4 && y <= 36, `y 越界：${y}`);
}

// 只有一个点时也要能画（不除零）。
const single = toPolyline([{ x: 1, y: 1 }], 100, 40).split(",").map(Number);
assert.equal(single.length, 2);
assert.ok(Number.isFinite(single[0]) && Number.isFinite(single[1]));

console.log("chart 自检通过：bounds/toPolyline 符合预期");
