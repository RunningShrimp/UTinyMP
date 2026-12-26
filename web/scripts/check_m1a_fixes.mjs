// M1a 前端修复自检：node web/scripts/check_m1a_fixes.mjs（不引第三方测试框架）。
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  resolvePlaygroundPhase,
  shouldReloadCreatedConversation,
  toApiProjectMethod,
} from "../src/lib/m1a_fixes.ts";

function readSrc(relPath) {
  return readFileSync(new URL(relPath, import.meta.url), "utf8");
}

/** 提取某次函数调用 `callName(...)` 的全部参数切片，避免跨代码块误判。 */
function extractCallSlices(source, callName) {
  const slices = [];
  let cursor = 0;
  while (cursor < source.length) {
    const start = source.indexOf(`${callName}(`, cursor);
    if (start === -1) break;
    const openIdx = start + callName.length;
    let depth = 0;
    let endIdx = -1;
    for (let i = openIdx; i < source.length; i += 1) {
      if (source[i] === "(") depth += 1;
      else if (source[i] === ")") {
        depth -= 1;
        if (depth === 0) {
          endIdx = i;
          break;
        }
      }
    }
    assert.notEqual(endIdx, -1, `${callName}(...) 括号未闭合`);
    slices.push(source.slice(openIdx + 1, endIdx));
    cursor = endIdx + 1;
  }
  return slices;
}

// 1. NewProjectModal: "auto" -> null，其余枚举值原样透传。
assert.equal(toApiProjectMethod("auto"), null);
assert.equal(toApiProjectMethod("lora"), "lora");
assert.equal(toApiProjectMethod("qlora"), "qlora");
assert.equal(toApiProjectMethod("full"), "full");

// 2. ChatView: 创建即终态时须回拉详情以展示首轮服务端错误消息。
const terminal = new Set(["done", "failed", "cancelled"]);
assert.equal(shouldReloadCreatedConversation("done", terminal), true);
assert.equal(shouldReloadCreatedConversation("failed", terminal), true);
assert.equal(shouldReloadCreatedConversation("cancelled", terminal), true);
assert.equal(shouldReloadCreatedConversation("clarifying", terminal), false);

// 3. PlaygroundPanel: 手动刷新须忠实落回 stopped；静默刷新在 starting 期间防闪烁。
assert.equal(
  resolvePlaygroundPhase("starting", { running: false, ready: false }, false),
  "stopped",
);
assert.equal(
  resolvePlaygroundPhase("starting", { running: false, ready: false }, true),
  "starting",
);
assert.equal(
  resolvePlaygroundPhase("running", { running: false, ready: false }, true),
  "stopped",
);
assert.equal(
  resolvePlaygroundPhase("loading", { running: false, ready: false }, false),
  "stopped",
);
assert.equal(
  resolvePlaygroundPhase("stopped", { running: true, ready: false }, false),
  "starting",
);
assert.equal(
  resolvePlaygroundPhase("starting", { running: true, ready: true }, true),
  "running",
);

// 4. 静态约束检查：零 import/re-export、语义化样式、纯 updater、竞态取消、单确认按钮。
const m1aSrc = readSrc("../src/lib/m1a_fixes.ts");
assert.equal(/^\s*import\b/m.test(m1aSrc), false, "m1a_fixes.ts 不得包含 import 语句");
assert.equal(/\bimport\s*\(/.test(m1aSrc), false, "m1a_fixes.ts 不得包含动态 import()");
assert.equal(
  /^\s*export\b[\s\S]*?\bfrom\s*["']/m.test(m1aSrc),
  false,
  "m1a_fixes.ts 不得包含 export ... from 语句",
);

const recommendSrc = readSrc("../src/components/RecommendCard.tsx");
assert.equal(
  /className\s*=\s*["']errors["']/.test(recommendSrc),
  false,
  "RecommendCard.tsx 不得将 className=\"errors\" 用于非错误内容",
);
assert.ok(recommendSrc.includes('className="warn-list"'), "RecommendCard.tsx 应复用 warn-list");
assert.ok(recommendSrc.includes('className="notice"'), "RecommendCard.tsx 警告应使用 notice");
assert.ok(
  recommendSrc.includes('recommend.applied ? "ok-banner" : ""'),
  "RecommendCard.tsx 已应用顶部横幅应带 ok-banner",
);
assert.ok(
  /recommend\.warnings\.map\([\s\S]*?<div className="notice"/.test(recommendSrc),
  "RecommendCard.tsx !choice 分支警告应使用 div.notice",
);
assert.ok(recommendSrc.includes("ok-banner"), "RecommendCard.tsx spec_diff 应使用 ok-banner");
assert.ok(recommendSrc.includes("model.id"), "RecommendCard.tsx 文案应提及 model.id");
assert.ok(recommendSrc.includes("scheduler"), "RecommendCard.tsx 文案应提及 scheduler");
assert.ok(recommendSrc.includes("warmup_ratio"), "RecommendCard.tsx 文案应提及 warmup_ratio");

const playgroundSrc = readSrc("../src/components/PlaygroundPanel.tsx");
const setPhaseCalls = extractCallSlices(playgroundSrc, "setPhase");
assert.ok(setPhaseCalls.length > 0, "PlaygroundPanel.tsx 应包含 setPhase 调用");
for (const body of setPhaseCalls) {
  assert.equal(body.includes("setLastActivityAt"), false, "setPhase updater 内不得调用 setLastActivityAt");
  assert.equal(body.includes("onStatusChangeRef"), false, "setPhase updater 内不得调用 onStatusChangeRef");
}
assert.ok(playgroundSrc.includes("pollEpochRef"), "PlaygroundPanel.tsx 应使用 pollEpochRef 隔离刷新竞态");
assert.ok(playgroundSrc.includes("resolvePlaygroundPhase("), "PlaygroundPanel.tsx 应调用 resolvePlaygroundPhase");
assert.ok(playgroundSrc.includes("phaseRef"), "PlaygroundPanel.tsx 应使用 phaseRef 读取最新阶段");

const clearStart = playgroundSrc.indexOf("const clearPollTimer =");
const clearEnd = playgroundSrc.indexOf("const failStartPoll =");
assert.ok(clearStart !== -1 && clearEnd > clearStart, "应能定位 clearPollTimer 代码块");
const clearBody = playgroundSrc.slice(clearStart, clearEnd);
assert.ok(
  clearBody.includes("pollEpochRef.current += 1"),
  "clearPollTimer 内应递增 pollEpochRef 以取消在途轮询",
);
assert.equal(
  clearBody.includes("refreshEpochRef"),
  false,
  "clearPollTimer 不得耦合 refreshEpochRef",
);

const pollStart = playgroundSrc.indexOf("const pollUntilReady =");
const pollEnd = playgroundSrc.indexOf("const refreshStatus =");
assert.ok(pollStart !== -1 && pollEnd > pollStart, "应能定位 pollUntilReady 代码块（且位于 refreshStatus 之前）");
const pollBody = playgroundSrc.slice(pollStart, pollEnd);
assert.ok(
  (pollBody.match(/pollEpochRef\.current !== pollEpoch/g) ?? []).length >= 3,
  "pollUntilReady 应在定时器、then 与 catch 中都校验 pollEpochRef",
);
assert.ok(pollBody.includes("!next.running"), "pollUntilReady 应在 !next.running 时立即停止轮询");

const refreshStart = playgroundSrc.indexOf("const refreshStatus =");
const refreshEnd = playgroundSrc.indexOf("// 切换工程时清空历史与轮询并重新拉取状态。");
assert.ok(refreshStart !== -1 && refreshEnd > refreshStart, "应能定位 refreshStatus 代码块");
const refreshBody = playgroundSrc.slice(refreshStart, refreshEnd);
assert.equal(
  /epochRef\.current\s*\+=|\+\+epochRef\.current/.test(refreshBody),
  false,
  "refreshStatus 内不得递增 epochRef，以免 submitCompare 卡在 comparing=true",
);
assert.equal(
  refreshBody.includes("pollEpochRef"),
  false,
  "refreshStatus 不得共享 pollEpochRef，以免刷新状态取消在途 pollUntilReady",
);
assert.ok(
  refreshBody.includes("refreshEpochRef.current += 1") &&
    (refreshBody.match(/refreshEpochRef\.current !== refreshEpoch/g) ?? []).length >= 2,
  "refreshStatus 应使用独立 refreshEpochRef 防并发乱序",
);
const resolveIdx = refreshBody.indexOf("const nextPhase = resolvePlaygroundPhase(");
const clearIdx = refreshBody.indexOf("clearPollTimer()");
assert.ok(resolveIdx !== -1 && clearIdx > resolveIdx, "refreshStatus 应先计算 nextPhase 再决定是否 clearPollTimer()");
assert.ok(
  refreshBody.includes('if (nextPhase !== "starting") clearPollTimer();'),
  "refreshStatus 仅应在 nextPhase !== \"starting\" 时取消轮询",
);
assert.ok(
  refreshBody.includes("if (pollTimerRef.current === null) pollUntilReady(0, epoch);"),
  "refreshStatus 在 starting 且服务 running 但无定时器时应重新挂起 pollUntilReady",
);

const editSrc = readSrc("../src/components/EditConfirmCard.tsx");
const onConfirmCalls = editSrc.match(/onConfirm\(/g) ?? [];
assert.equal(onConfirmCalls.length, 1, "EditConfirmCard.tsx 只应有一个 onConfirm( 按钮处理器");
assert.ok(editSrc.includes('className="primary"'), "EditConfirmCard.tsx 主确认按钮应带 className=\"primary\"");
assert.ok(
  (editSrc.match(/type="button"/g) ?? []).length >= 2,
  "EditConfirmCard.tsx 两个按钮都应显式声明 type=\"button\"",
);
assert.ok(editSrc.includes("确认并校验保存"), "EditConfirmCard.tsx 按钮文案应为 确认并校验保存");
assert.ok(
  editSrc.includes("再点「确认并校验保存」提交"),
  "EditConfirmCard.tsx 标签文案应与新按钮一致",
);

const newProjectSrc = readSrc("../src/components/NewProjectModal.tsx");
assert.ok(newProjectSrc.includes("toApiProjectMethod("), "NewProjectModal.tsx 应调用 toApiProjectMethod");
assert.ok(newProjectSrc.includes('<option value="auto">'), "NewProjectModal.tsx 应包含 auto 选项");

const chatViewSrc = readSrc("../src/components/ChatView.tsx");
assert.ok(
  chatViewSrc.includes("shouldReloadCreatedConversation("),
  "ChatView.tsx 应调用 shouldReloadCreatedConversation",
);
assert.ok(
  chatViewSrc.includes("catch (detailCause)"),
  "ChatView.tsx 应对首轮补拉详情使用独立 try/catch (detailCause)",
);
assert.ok(
  chatViewSrc.includes("会话首轮执行失败，请检查后端日志或补充输入重试。"),
  "ChatView.tsx 应在 failed 且无 error 消息时写入兜底错误文案",
);
for (const [label, startMarker, endMarker] of [
  ["openConversation", "const openConversation =", "useEffect("],
  ["leaveConversation", "function leaveConversation()", "const reload ="],
  ["handleCreate", "const handleCreate =", "const sendText ="],
]) {
  const s = chatViewSrc.indexOf(startMarker);
  const e = chatViewSrc.indexOf(endMarker, s);
  assert.ok(s !== -1 && e > s, `应能定位 ${label} 代码块`);
  assert.ok(
    chatViewSrc.slice(s, e).includes("setNotice(null)"),
    `${label} 内应调用 setNotice(null) 防止旧提示泄漏`,
  );
}

console.log("m1a_fixes 自检通过：3 个纯函数与 5 处组件约束符合预期");
