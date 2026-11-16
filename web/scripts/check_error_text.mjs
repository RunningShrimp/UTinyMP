// errorText 的 hint 分支自检：node web/scripts/check_error_text.mjs（不引第三方测试框架）。
// 与 check_chart.mjs 同口径：node 直接 import 前端 .ts 模块。
import assert from "node:assert/strict";
import { ApiError, errorText } from "../src/lib/api.ts";

// 带 hint：状态码 + detail + 换行提示，三段一个都不能少。
const withHint = new ApiError(
  409,
  "同一个 Idempotency-Key 被用于不同的请求内容",
  "urn:ftflow:error:conflict",
  "换一个 Idempotency-Key；同键只能重放同一个请求",
);
assert.equal(
  errorText(withHint),
  "409 同一个 Idempotency-Key 被用于不同的请求内容\n提示：换一个 Idempotency-Key；同键只能重放同一个请求",
);

// 不带 hint：只有状态码 + detail，不能多出一行空提示。
assert.equal(errorText(new ApiError(400, "写操作必须带 Idempotency-Key 头")), "400 写操作必须带 Idempotency-Key 头");
assert.equal(errorText(new ApiError(404, "工程不存在")), "404 工程不存在");

// 非 ApiError：普通 Error 取 message，其它值取 String()。
assert.equal(errorText(new Error("网络断了")), "网络断了");
assert.equal(errorText("boom"), "boom");

console.log("errorText 自检通过：ApiError 带 hint 时返回 `<status> <detail>\\n提示：<hint>`");
