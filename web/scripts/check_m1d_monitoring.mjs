// M1-D 运行监控、自愈审批、持久化流水线与静态红线自检：node web/scripts/check_m1d_monitoring.mjs
import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  computeEpochProgress,
  filterLogLines,
  formatDownloadSize,
  healthMeta,
  isErrorLogLine,
  jobStatusLabel,
  pipelineStatusLabel,
  pipelineStepLabel,
  pipelineStepStatusLabel,
} from "../src/lib/m1d_helpers.ts";
import { combinedBounds, nearestPointIndex, toPolylineInBounds } from "../src/lib/chart.ts";
import { ApiError, downloadJobLog, streamJobEvents } from "../src/lib/api.ts";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(SCRIPT_DIR, "..");

function readWeb(relPath) {
  return readFileSync(path.join(WEB_DIR, relPath), "utf8");
}

function walkFiles(dir) {
  const out = [];
  for (const entry of readdirSync(dir)) {
    const full = path.join(dir, entry);
    const info = statSync(full);
    if (info.isDirectory()) out.push(...walkFiles(full));
    else if (info.isFile()) out.push(full);
  }
  return out;
}

function stripJsComments(source) {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/(^|[^:\\])\/\/[^\r\n]*/g, "$1");
}

function waitTicks(count = 4) {
  let chain = Promise.resolve();
  for (let i = 0; i < count; i += 1) {
    chain = chain.then(() => new Promise((resolve) => queueMicrotask(resolve)));
  }
  return chain;
}

// 1. m1d_helpers.ts 零依赖与纯函数单元测试
const helpersSrc = readWeb("src/lib/m1d_helpers.ts");
assert.equal(/^\s*import\b/m.test(helpersSrc), false, "m1d_helpers.ts 不得包含 import 语句");
assert.equal(/\bimport\s*\(/.test(helpersSrc), false, "m1d_helpers.ts 不得包含动态 import()");
assert.equal(
  /^\s*export\b[\s\S]*?\bfrom\s*["']/m.test(helpersSrc),
  false,
  "m1d_helpers.ts 不得包含 export ... from 语句",
);

assert.equal(jobStatusLabel("queued"), "排队中");
assert.equal(jobStatusLabel("running"), "运行中");
assert.equal(jobStatusLabel("succeeded"), "已完成");
assert.equal(jobStatusLabel("failed"), "已失败");
assert.equal(jobStatusLabel("cancelled"), "已取消");
assert.equal(jobStatusLabel("lost"), "远端失联");
assert.equal(jobStatusLabel("custom_state"), "custom_state");

assert.deepEqual(healthMeta("ok"), { label: "健康", tone: "ok" });
assert.deepEqual(healthMeta("warn"), { label: "需关注", tone: "warn" });
assert.deepEqual(healthMeta("error"), { label: "异常", tone: "bad" });
assert.deepEqual(healthMeta("bad"), { label: "异常", tone: "bad" });
assert.deepEqual(healthMeta(null), { label: "待采样", tone: "muted" });
assert.deepEqual(healthMeta(undefined), { label: "待采样", tone: "muted" });

assert.deepEqual(computeEpochProgress(0, 3), { pct: 0, label: "第 0 / 3 轮（0%）" });
assert.deepEqual(computeEpochProgress(1, 0), { pct: 0, label: "等待进度采样" });
assert.deepEqual(computeEpochProgress(null, 4), { pct: 0, label: "第 0 / 4 轮（等待采样）" });
assert.deepEqual(computeEpochProgress(0.5, 2, 1), { pct: 75, label: "第 1.5 / 2 轮（75%）" });
assert.deepEqual(computeEpochProgress(5, 3), { pct: 100, label: "第 5 / 3 轮（100%）" });

assert.deepEqual(filterLogLines("", "err"), []);
assert.deepEqual(filterLogLines("info ok\nError boom\nwarn\n", ""), ["info ok", "Error boom", "warn"]);
assert.deepEqual(filterLogLines("info ok\nError boom\nERROR two\n", "error"), ["Error boom", "ERROR two"]);
assert.deepEqual(filterLogLines("alpha\nbeta\n", "   "), ["alpha", "beta"]);

for (const benign of [
  "",
  "0 errors",
  "0.0 errors detected",
  "error=0",
  "num_errors: 0",
  "no errors found",
  "exit=0",
  "exit_code: 0",
]) {
  assert.equal(isErrorLogLine(benign), false, `不应误判为错误行：${benign}`);
}
for (const badLine of [
  "1.0 errors",
  "10.0 errors",
  "1.0 failed",
  "2.0 exceptions",
  "CUDA out of memory",
  "OOM killed",
  "Traceback (most recent call last):",
  "exit=1",
  "exit=-1",
  "exit_code: 137",
]) {
  assert.equal(isErrorLogLine(badLine), true, `应识别为错误行：${badLine}`);
}

assert.equal(pipelineStatusLabel("queued"), "排队中");
assert.equal(pipelineStatusLabel("running"), "执行中");
assert.equal(pipelineStatusLabel("paused"), "等待审批");
assert.equal(pipelineStatusLabel("succeeded"), "已完成");
assert.equal(pipelineStatusLabel("failed"), "已失败");
assert.equal(pipelineStatusLabel("cancelled"), "已取消");
assert.equal(pipelineStatusLabel("weird"), "weird");

assert.equal(pipelineStepStatusLabel("skipped"), "已跳过（沿用当前配置）");
assert.equal(pipelineStepLabel("skipped"), "已跳过（沿用当前配置）");
assert.notEqual(pipelineStepStatusLabel("skipped"), pipelineStepStatusLabel("done"));
assert.notEqual(pipelineStepStatusLabel("skipped"), pipelineStepStatusLabel("idle"));

assert.equal(formatDownloadSize(5.2, true), "已本地缓存（免下载）");
assert.equal(formatDownloadSize(0, false), "已本地缓存（免下载）");
assert.equal(formatDownloadSize(null, false), "大小未知");
assert.equal(formatDownloadSize(-1, false), "大小未知");
assert.equal(formatDownloadSize(0.05, false), "约需下载 < 0.1 GB");
assert.equal(formatDownloadSize(4, false), "约需下载 4 GB");
assert.equal(formatDownloadSize(4.26, false), "约需下载 4.3 GB");

// 2. chart.ts 扩展纯函数单元测试
assert.equal(combinedBounds([]), null);
assert.equal(
  combinedBounds([[{ x: Number.NaN, y: 1 }, { x: 2, y: Number.POSITIVE_INFINITY }]]),
  null,
);
assert.deepEqual(
  combinedBounds([[{ x: 1, y: 2 }]]),
  { minX: 1, maxX: 1, minY: 2, maxY: 2 },
);
const sharedBox = combinedBounds([
  [{ x: 0, y: 10 }, { x: 10, y: 2 }, { x: Number.NaN, y: 99 }],
  [{ x: 5, y: 12 }, { x: 20, y: 0 }],
]);
assert.deepEqual(sharedBox, { minX: 0, maxX: 20, minY: 0, maxY: 12 });
assert.equal(toPolylineInBounds([], sharedBox, 100, 50, 5), "");
assert.equal(toPolylineInBounds([{ x: 0, y: 12 }, { x: 20, y: 0 }], sharedBox, 110, 60, 5), "5.00,5.00 105.00,55.00");
assert.equal(toPolylineInBounds([{ x: 5, y: 5 }], { minX: 5, maxX: 5, minY: 5, maxY: 5 }, 100, 50, 4), "50.00,25.00");

assert.equal(nearestPointIndex([], sharedBox, 10, 100, 4), null);
assert.equal(nearestPointIndex([{ x: 0, y: 0 }], sharedBox, Number.NaN, 100, 4), null);
assert.equal(nearestPointIndex([{ x: 5, y: 5 }], { minX: 5, maxX: 5, minY: 5, maxY: 5 }, -10, 100, 4), 0);
const pts = [{ x: 0, y: 1 }, { x: 10, y: 2 }, { x: 20, y: 3 }];
assert.equal(nearestPointIndex(pts, sharedBox, -50, 110, 5), 0);
assert.equal(nearestPointIndex(pts, sharedBox, 56, 110, 5), 1);
assert.equal(nearestPointIndex(pts, sharedBox, 999, 110, 5), 2);

// 3. 运行时 mock：streamJobEvents 与 downloadJobLog
function makeStreamResponse(chunks, status = 200, headers = {}) {
  return new Response(
    new ReadableStream({
      start(controller) {
        for (const chunk of chunks) {
          controller.enqueue(typeof chunk === "string" ? new TextEncoder().encode(chunk) : chunk);
        }
        controller.close();
      },
    }),
    { status, headers },
  );
}

async function testStreamJobEvents() {
  const origFetch = globalThis.fetch;
  const origSetTimeout = globalThis.setTimeout;
  const origClearTimeout = globalThis.clearTimeout;
  const origEventSource = globalThis.EventSource;
  let timerId = 0;
  const cancelledTimers = new Set();

  globalThis.EventSource = class ForbiddenEventSource {
    constructor() {
      throw new Error("streamJobEvents 不得使用 EventSource");
    }
  };
  globalThis.setTimeout = (fn) => {
    timerId += 1;
    const id = timerId;
    queueMicrotask(() => {
      if (!cancelledTimers.has(id)) fn();
    });
    return id;
  };
  globalThis.clearTimeout = (id) => {
    cancelledTimers.add(id);
  };

  try {
    // 3a. 空 token 仍走 fetch（无 Authorization），解析命名帧 + EOF 尾帧 UTF-8 分片 + Last-Event-ID 重连
    const calls = [];
    const seen = [];
    let attempt = 0;
    const utf8Tail = new TextEncoder().encode(
      `event: train.alert.metric\nid: 7\ndata: ${JSON.stringify({ seq: 7, message: "中文尾帧" })}`,
    );
    const splitAt = utf8Tail.length - 5; // 切断在多字节中文字符内部
    globalThis.fetch = async (url, init) => {
      calls.push({ url: String(url), headers: init?.headers ?? {} });
      attempt += 1;
      if (attempt === 1) {
        return makeStreamResponse([
          ": ping\r\n\r\n",
          `event: train.milestone.progress\r\nid: 3\r\ndata: ${JSON.stringify({ seq: 3, pct: 50 })}\r\n\r\n`,
          utf8Tail.slice(0, splitAt),
          utf8Tail.slice(splitAt),
        ]);
      }
      return makeStreamResponse([
        `event: job.finished\nid: 8\ndata: ${JSON.stringify({ seq: 8, exit_code: 0 })}\n\n`,
      ]);
    };
    const handle1 = streamJobEvents("demo", "j-1", "", { onEvent: (ev) => seen.push(ev) });
    assert.equal(typeof handle1.close, "function");
    await waitTicks(20);
    assert.equal(calls.length, 2, "EOF 后应带 Last-Event-ID 重连并在终态停止");
    assert.equal("Authorization" in calls[0].headers, false, "空 token 不得附加 Authorization 头");
    assert.equal(calls[0].url, "/api/projects/demo/jobs/j-1/events");
    assert.equal(calls[1].headers["Last-Event-ID"], "7");
    assert.equal(calls[1].url, "/api/projects/demo/jobs/j-1/events?last_event_id=7");
    assert.deepEqual(seen.map((e) => [e.seq, e.event]), [
      [3, "train.milestone.progress"],
      [7, "train.alert.metric"],
      [8, "job.finished"],
    ]);
    assert.equal(seen[1].data.message, "中文尾帧");

    // 3b. 带 token 附加 Bearer；job.failed / job.lost 终态立即关闭
    for (const termEvent of ["job.failed", "job.lost"]) {
      let termCalls = 0;
      const termSeen = [];
      globalThis.fetch = async (_url, init) => {
        termCalls += 1;
        assert.equal(init.headers.Authorization, "Bearer secret-tok");
        return makeStreamResponse([
          `event: ${termEvent}\nid: 9\ndata: ${JSON.stringify({ seq: 9 })}\n\n`,
        ]);
      };
      streamJobEvents("demo", "j-term", "secret-tok", { onEvent: (ev) => termSeen.push(ev.event) });
      await waitTicks(15);
      assert.equal(termCalls, 1, `${termEvent} 后不得重连`);
      assert.deepEqual(termSeen, [termEvent]);
    }

    // 3c. 连续未命名 {"type":"error"} 帧须有界退避并触发 onGiveup
    let errCalls = 0;
    let errMsgs = [];
    let gaveUp = 0;
    globalThis.fetch = async () => {
      errCalls += 1;
      return makeStreamResponse([`data: ${JSON.stringify({ type: "error", message: "boom" })}\n\n`]);
    };
    streamJobEvents("demo", "j-err", "tok", {
      onEvent: () => {},
      onError: (msg) => errMsgs.push(msg),
      onGiveup: () => { gaveUp += 1; },
    });
    await waitTicks(40);
    assert.equal(gaveUp, 1, "连续未命名错误帧应触发一次 onGiveup");
    assert.ok(errCalls >= 2 && errCalls <= 6, `应有界重连，实测 ${errCalls}`);
    assert.ok(errMsgs.every((msg) => msg === "boom"));

    // 3d. 401 ApiError 作为第二参数透传；响应体读取中 close() 须抑制回调
    let capturedErr = null;
    let capturedMsg = "";
    globalThis.fetch = async () =>
      new Response(JSON.stringify({ detail: "令牌无效", code: 401 }), {
        status: 401,
        headers: { "content-type": "application/problem+json" },
      });
    streamJobEvents("demo", "j-401", "bad", {
      onEvent: () => {},
      onError: (msg, err) => {
        capturedMsg = msg;
        capturedErr = err;
      },
    });
    await waitTicks(15);
    assert.ok(capturedErr instanceof ApiError, "401 须将 ApiError 作为第二参数传入 onError");
    assert.equal(capturedErr.status, 401);
    assert.ok(capturedMsg.includes("401"));

    let resolveBody;
    let bodyReadStarted = false;
    let abortedCallbacks = 0;
    globalThis.fetch = async () => ({
      ok: false,
      status: 401,
      statusText: "Unauthorized",
      json: () => {
        bodyReadStarted = true;
        return new Promise((resolve) => { resolveBody = resolve; });
      },
    });
    const handleAbort = streamJobEvents("demo", "j-abort", "bad", {
      onEvent: () => { abortedCallbacks += 1; },
      onError: () => { abortedCallbacks += 1; },
      onGiveup: () => { abortedCallbacks += 1; },
    });
    await waitTicks(6);
    assert.equal(bodyReadStarted, true);
    handleAbort.close();
    resolveBody({ detail: "late 401" });
    await waitTicks(10);
    assert.equal(abortedCallbacks, 0, "读取错误体期间主动 close() 须抑制回调");
  } finally {
    globalThis.fetch = origFetch;
    globalThis.setTimeout = origSetTimeout;
    globalThis.clearTimeout = origClearTimeout;
    globalThis.EventSource = origEventSource;
  }
}

async function testDownloadJobLog() {
  const origFetch = globalThis.fetch;
  const origDocument = globalThis.document;
  const origWindow = globalThis.window;
  const origCreateObj = URL.createObjectURL;
  const origRevokeObj = URL.revokeObjectURL;
  const calls = [];
  const appended = [];
  const revoked = [];
  let created = 0;
  let delayedScheduled = 0;

  try {
    URL.createObjectURL = () => {
      created += 1;
      return `blob:log-${created}`;
    };
    URL.revokeObjectURL = (url) => { revoked.push(url); };
    globalThis.document = {
      createElement: () => ({
        href: "",
        download: "",
        rel: "",
        click: () => {},
        remove: () => {},
      }),
      body: { appendChild: (el) => appended.push(el) },
    };
    globalThis.window = {
      setTimeout: (fn, delay) => {
        if (delay > 0) delayedScheduled += 1;
        fn();
        return 1;
      },
    };

    globalThis.fetch = async (url, init) => {
      calls.push({ url: String(url), init });
      return new Response(new Blob(["ok"]), {
        status: 200,
        headers: { "content-disposition": 'attachment; filename="train-safe.log"' },
      });
    };
    const safeName = await downloadJobLog("proj-a", "job-1", "tok-xyz");
    assert.equal(safeName, "train-safe.log");
    assert.equal(calls[0].url, "/api/projects/proj-a/jobs/job-1/logs/download");
    assert.equal(calls[0].init.headers.Authorization, "Bearer tok-xyz");
    assert.equal(appended[0].download, "train-safe.log");
    assert.ok(delayedScheduled >= 1, "Blob URL 应延迟 revoke");
    assert.deepEqual(revoked, ["blob:log-1"]);

    for (const badHeader of [
      'attachment; filename="../evil.log"',
      'attachment; filename="bad\x01name.log"',
    ]) {
      globalThis.fetch = async () =>
        new Response(new Blob(["ok"]), {
          status: 200,
          headers: { "content-disposition": badHeader },
        });
      const fallback = await downloadJobLog("proj-a", "job-42", "tok-xyz");
      assert.equal(fallback, "job-42.log", `不安全文件名必须回退：${badHeader}`);
    }
    assert.deepEqual(revoked, ["blob:log-1", "blob:log-2", "blob:log-3"]);
  } finally {
    globalThis.fetch = origFetch;
    globalThis.document = origDocument;
    globalThis.window = origWindow;
    URL.createObjectURL = origCreateObj;
    URL.revokeObjectURL = origRevokeObj;
  }
}

await testStreamJobEvents();
await testDownloadJobLog();

// 4. 静态红线与结构锚点校验
const allSrcFiles = walkFiles(path.join(WEB_DIR, "src"));
const anyAnnotationRe =
  /:\s*any\b|\bas\s+any\b|<\s*any\s*>|\bany\s*\[\s*\]|\bArray\s*<\s*any\s*>|\bPromise\s*<\s*any\s*>|\bSet\s*<\s*any\s*>|\b(?:Map|Record)\s*<[^,>]+,\s*any\s*>/;
for (const file of allSrcFiles) {
  const rel = path.relative(WEB_DIR, file);
  const content = readFileSync(file, "utf8");
  if (file.endsWith(".ts") || file.endsWith(".tsx")) {
    // chat.ts:287 为既有 T-M1-17 空令牌回退（非 M1-D 改动范围）；其余文件可执行代码严禁 new EventSource。
    if (rel !== "src/lib/chat.ts") {
      const codeOnly = stripJsComments(content);
      assert.equal(/\bnew\s+EventSource\b/.test(codeOnly), false, `${rel} 不得在可执行代码中使用 new EventSource`);
    }
  }
  if (file.endsWith(".tsx")) {
    assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(content), false, `${rel} 不得包含 #hex 字面量`);
    assert.equal(/rgba?\(/.test(content), false, `${rel} 不得包含 rgb()/rgba() 字面量`);
    assert.equal(anyAnnotationRe.test(content), false, `${rel} 不得包含 TS any 注解`);
  }
}
for (const relTs of ["src/lib/m1d_helpers.ts", "src/lib/chart.ts"]) {
  assert.equal(anyAnnotationRe.test(readWeb(relTs)), false, `${relTs} 不得包含 TS any 注解`);
}

// 显式 12 文件零原生弹窗扫描（排除未触碰的 ProjectCodePage.tsx）
const ZERO_DIALOG_FILES = [
  "src/App.tsx",
  "src/components/HomeView.tsx",
  "src/components/DataLabPanel.tsx",
  "src/components/ModelConfigPanel.tsx",
  "src/components/ModelCatalogModal.tsx",
  "src/components/DriftConflictModal.tsx",
  "src/components/JobMonitorSection.tsx",
  "src/components/HealApprovalCard.tsx",
  "src/components/AutoPipelineBar.tsx",
  "src/components/LogsPanel.tsx",
  "src/components/MetricChart.tsx",
  "src/components/FriendlyErrorBanner.tsx",
];
for (const relPath of ZERO_DIALOG_FILES) {
  const codeOnly = stripJsComments(readWeb(relPath));
  assert.equal(
    /\bwindow\.confirm\b|\b(?:confirm|alert|prompt)\s*\(/.test(codeOnly),
    false,
    `${relPath} 不得调用 window.confirm 或原生 confirm/alert/prompt`,
  );
}

const cssClean = readWeb("src/styles.css").replace(/\/\*[\s\S]*?\*\//g, "");
assert.ok(/\.pill\.lost\s*\{/.test(cssClean), "styles.css 必须保留 .pill.lost 样式");
const isThemeBlock = (sel) => {
  const parts = sel.trim().split(",").map((part) => part.trim()).filter(Boolean);
  return (
    parts.length > 0 &&
    parts.every((part) => part === ":root" || part === '[data-theme="light"]' || part === '[data-theme="dark"]')
  );
};
for (let pos = 0; pos < cssClean.length; ) {
  const open = cssClean.indexOf("{", pos);
  if (open === -1) break;
  const selector = cssClean.slice(pos, open);
  let depth = 1;
  let end = open + 1;
  while (end < cssClean.length && depth > 0) {
    if (cssClean[end] === "{") depth += 1;
    else if (cssClean[end] === "}") depth -= 1;
    end += 1;
  }
  const body = cssClean.slice(open + 1, end - 1);
  if (!isThemeBlock(selector)) {
    const colorHit = body.match(/#[0-9a-fA-F]{3,8}\b|rgba?\(/);
    assert.equal(
      colorHit,
      null,
      `styles.css 非主题块 (${selector.trim().replace(/\s+/g, " ")}) 不得包含裸色值：${colorHit?.[0]}`,
    );
  }
  pos = end;
}

const anchorChecks = [
  [
    "src/components/HealApprovalCard.tsx",
    ["仅应用配置", "应用并立即重跑", "驳回方案", "exp-NNN+1", "fixesRequireNewRun", "download_gb", "cached", "switch_model"],
  ],
  [
    "src/components/JobMonitorSection.tsx",
    ["streamJobEvents", "fetchJobDetail", "fetchJobRecovery", "HealApprovalCard", "LogsPanel", "峰值显存"],
  ],
  [
    "src/components/AutoPipelineBar.tsx",
    ["startPipeline", "fetchPipelines", "cancelPipeline", "pipelineStepStatusLabel"],
  ],
  [
    "src/components/LogsPanel.tsx",
    ["downloadJobLog", "onErrorObject", "autoScroll", "filterLogLines", "isErrorLogLine"],
  ],
  [
    "src/components/MetricChart.tsx",
    ["combinedBounds", "toPolylineInBounds", "nearestPointIndex", "secondaryPoints", "yLimit"],
  ],
  [
    "src/components/FriendlyErrorBanner.tsx",
    ["onDismiss", "secondaryActionLabel", "onSecondaryAction"],
  ],
  [
    "src/App.tsx",
    ["confirmStopJobId", "jobStatusLabel", "<AutoPipelineBar", "<JobMonitorSection", "直达日志", "前往数据修复", "error-toast"],
  ],
];
for (const [relPath, anchors] of anchorChecks) {
  const src = readWeb(relPath);
  for (const anchor of anchors) {
    assert.ok(src.includes(anchor), `${relPath} 缺少关键锚点：${anchor}`);
  }
}
const appSrc = readWeb("src/App.tsx");
assert.equal(/[✓✗]/.test(appSrc), false, "App.tsx 不得包含裸 ✓/✗");

console.log(
  "m1d_monitoring 自检通过：m1d_helpers/chart 纯函数、streamJobEvents/downloadJobLog 运行时契约、12 文件零弹窗与 M1-D 接线锚点均符合预期",
);
