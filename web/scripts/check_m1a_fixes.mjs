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

// 4. 静态约束检查：零 import、语义化样式、纯 updater、单确认按钮。
const m1aSrc = readSrc("../src/lib/m1a_fixes.ts");
assert.equal(/^\s*import\b/m.test(m1aSrc), false, "m1a_fixes.ts 不得包含 import 语句");
assert.equal(/\bimport\s*\(/.test(m1aSrc), false, "m1a_fixes.ts 不得包含动态 import()");

const recommendSrc = readSrc("../src/components/RecommendCard.tsx");
assert.equal(
  /className\s*=\s*["']errors["']/.test(recommendSrc),
  false,
  "RecommendCard.tsx 不得将 className=\"errors\" 用于非错误内容",
);
assert.ok(recommendSrc.includes('className="warn-list"'), "RecommendCard.tsx 应复用 warn-list");
assert.ok(recommendSrc.includes('className="notice"'), "RecommendCard.tsx 警告应使用 notice");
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
const refreshStart = playgroundSrc.indexOf("const refreshStatus =");
const refreshEnd = playgroundSrc.indexOf("const pollUntilReady =");
assert.ok(refreshStart !== -1 && refreshEnd > refreshStart, "应能定位 refreshStatus 代码块");
const refreshBody = playgroundSrc.slice(refreshStart, refreshEnd);
assert.equal(
  /epochRef\.current\s*\+=|\+\+epochRef\.current/.test(refreshBody),
  false,
  "refreshStatus 内不得递增 epochRef，以免 submitCompare 卡在 comparing=true",
);

const editSrc = readSrc("../src/components/EditConfirmCard.tsx");
const onConfirmCalls = editSrc.match(/onConfirm\(/g) ?? [];
assert.equal(onConfirmCalls.length, 1, "EditConfirmCard.tsx 只应有一个 onConfirm( 按钮处理器");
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

console.log("m1a_fixes 自检通过：3 个纯函数与 5 处组件约束符合预期");
