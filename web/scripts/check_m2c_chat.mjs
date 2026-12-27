// M2-C 对话助手、嵌入卡片、拖拽上传与延迟深链自检：node web/scripts/check_m2c_chat.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  ALLOWED_CHAT_UPLOAD_EXTENSIONS,
  DEFAULT_MAX_CHAT_UPLOAD_BYTES,
  MAX_CARD_ACTIONS,
  MAX_CARD_LINKS,
  MAX_CHAT_CARDS,
  MAX_CHAT_LINKS,
  MAX_CHAT_UPLOAD_FILENAME_CHARS,
  chatStateLabel,
  formatTargetOption,
  isTrainDeployApproval,
  parseChatCards,
  parseChatLinks,
  resolveDeepLinkAnchorId,
  shouldReopenStream,
  validateDeepLink,
  validateUploadCandidate,
} from "../src/lib/m2c_helpers.ts";
import { parseChatTarget } from "../src/lib/api.ts";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(SCRIPT_DIR, "..");

function readWeb(relPath) {
  return readFileSync(path.join(WEB_DIR, relPath), "utf8");
}

function scanJs(source) {
  const out = [];
  let braceDepth = 0;
  let mode = "code";
  const templateBraceStack = [];

  for (let i = 0; i < source.length; ) {
    const ch = source[i];
    const next = source[i + 1];

    if (mode === "template") {
      if (ch === "\\") {
        out.push(source.slice(i, i + 2));
        i += 2;
        continue;
      }
      if (ch === "`") {
        out.push(ch);
        i += 1;
        mode = "code";
        continue;
      }
      if (ch === "$" && next === "{") {
        out.push("${");
        i += 2;
        templateBraceStack.push(braceDepth);
        braceDepth += 1;
        mode = "code";
        continue;
      }
      out.push(ch);
      i += 1;
      continue;
    }

    if (ch === "/" && next === "/") {
      i += 2;
      while (i < source.length && source[i] !== "\n" && source[i] !== "\r") i += 1;
      continue;
    }
    if (ch === "/" && next === "*") {
      const commentStart = i;
      i += 2;
      while (i < source.length && !(source[i] === "*" && source[i + 1] === "/")) i += 1;
      out.push(source.slice(commentStart, i).includes("\n") ? "\n" : " ");
      i = i < source.length ? i + 2 : i;
      continue;
    }
    if (ch === '"' || ch === "'") {
      const quote = ch;
      const litStart = i;
      i += 1;
      while (i < source.length) {
        if (source[i] === "\\") {
          i += 2;
          continue;
        }
        if (source[i] === quote) {
          i += 1;
          break;
        }
        i += 1;
      }
      out.push(source.slice(litStart, i));
      continue;
    }
    if (ch === "`") {
      out.push(ch);
      i += 1;
      mode = "template";
      continue;
    }
    if (ch === "{") {
      braceDepth += 1;
    } else if (ch === "}") {
      braceDepth -= 1;
      if (
        templateBraceStack.length > 0 &&
        braceDepth === templateBraceStack[templateBraceStack.length - 1]
      ) {
        templateBraceStack.pop();
        out.push(ch);
        i += 1;
        mode = "template";
        continue;
      }
    }
    out.push(ch);
    i += 1;
  }
  return out.join("");
}

function findJsxSelfClosingTags(source, tagName) {
  const re = new RegExp(`<${tagName}\\b[\\s\\S]*?/>`, "g");
  return [...source.matchAll(re)].map((match) => match[0]);
}

function assertM2cHygiene(label, rawSrc, strippedSrc) {
  const anyAnnotationRe =
    /:\s*any\b|\bas\s+any\b|<\s*any\s*>|\bany\s*\[\s*\]|\bArray\s*<\s*any\s*>|\bPromise\s*<\s*any\s*>|\bSet\s*<\s*any\s*>|\b(?:Map|Record)\s*<[^,>]+,\s*any\s*>/;
  const nativeDialogRe =
    /\b(?:confirm|alert|prompt)\s*(?:\?\.\s*)?\(|\b(?:window|globalThis|self|top|parent|frames)\s*(?:\?\.\s*)?\[\s*(?:"(?:confirm|alert|prompt)"|'(?:confirm|alert|prompt)'|`(?:confirm|alert|prompt)`)\s*\]\s*(?:\?\.\s*)?\(/;

  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(rawSrc), false, `${label} 不得包含 #hex 字面量（含注释）`);
  assert.equal(/rgba?\(/.test(rawSrc), false, `${label} 不得包含 rgb()/rgba() 字面量（含注释）`);
  assert.equal(/hsla?\(/.test(rawSrc), false, `${label} 不得包含 hsl()/hsla() 字面量（含注释）`);
  assert.equal(anyAnnotationRe.test(strippedSrc), false, `${label} 不得包含 TS any 注解`);
  assert.equal(strippedSrc.includes("dangerouslySetInnerHTML"), false, `${label} 不得使用 dangerouslySetInnerHTML`);
  assert.equal(/\bnew\s+EventSource\b/.test(strippedSrc), false, `${label} 不得直接使用 new EventSource`);
  assert.equal(nativeDialogRe.test(strippedSrc), false, `${label} 不得调用原生 confirm/alert/prompt`);
  assert.equal(/[✓✗]/.test(rawSrc), false, `${label} 不得包含裸字符勾叉符号`);
  assert.equal(/<a\b[^>]*\bhref\s*=/i.test(strippedSrc), false, `${label} 不得包含 <a href>`);
}

function collectCssClasses(cssClean, prefix) {
  return new Set([...cssClean.matchAll(new RegExp(`\\.(${prefix}-[a-z0-9-]+)`, "g"))].map((m) => m[1]));
}

function collectUsedClasses(strippedSrc, prefix) {
  const re = new RegExp(`\\b${prefix}-[a-z0-9-]+`, "g");
  return new Set((strippedSrc.match(re) ?? []).filter((name) => !name.endsWith("-")));
}

function extractSetLiteral(src, constName) {
  const match = src.match(new RegExp(`const\\s+${constName}\\b[^=]*=\\s*new\\s+Set\\(\\[([\\s\\S]*?)\\]\\)`));
  assert.ok(match, `应找到集合常量 ${constName}`);
  return [...match[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]);
}

function extractRegexLiteral(src, constName) {
  const match = src.match(new RegExp(`const\\s+${constName}\\s*=\\s*(/[^\\n]+/[a-z]*);`));
  assert.ok(match, `应找到正则常量 ${constName}`);
  return match[1];
}

// 1. m2c_helpers.ts 零依赖约束
const helpersSrc = readWeb("src/lib/m2c_helpers.ts");
const helpersStripped = scanJs(helpersSrc);
const exportFromRe =
  /(?:^|;)\s*export\s+(?:type\s+)?(?:\*(?:\s+as\s+[A-Za-z_$][\w$]*)?|\{[^}]*\})\s*from\s*["']/m;
assert.equal(/^\s*import\b/m.test(helpersStripped), false, "m2c_helpers.ts 不得包含 import 语句");
assert.equal(/\bimport\s*\(/.test(helpersStripped), false, "m2c_helpers.ts 不得包含动态 import()");
assert.equal(exportFromRe.test(helpersStripped), false, "m2c_helpers.ts 不得包含 export ... from 语句");

// 2. 全部纯导出函数运行时断言
// 2.1 constants
assert.deepEqual([...ALLOWED_CHAT_UPLOAD_EXTENSIONS], [".jsonl", ".json", ".csv", ".xlsx"]);
assert.equal(DEFAULT_MAX_CHAT_UPLOAD_BYTES, 100 * 1024 * 1024);
assert.equal(MAX_CHAT_UPLOAD_FILENAME_CHARS, 255);
assert.equal(MAX_CHAT_LINKS, 12);
assert.equal(MAX_CHAT_CARDS, 8);
assert.equal(MAX_CARD_ACTIONS, 8);
assert.equal(MAX_CARD_LINKS, 8);

// 2.2 validateDeepLink
assert.deepEqual(
  validateDeepLink({
    view: "workspace",
    project: "demo-app",
    step: "step-4",
    subview: "eval",
    job_id: "job_01.a-b",
    report_ref: "reports/eval/latest.json",
    label: "看评测",
  }),
  {
    view: "workspace",
    project: "demo-app",
    step: "step-4",
    subview: "eval",
    job_id: "job_01.a-b",
    report_ref: "reports/eval/latest.json",
    label: "看评测",
  },
);
assert.equal(validateDeepLink(null), null);
assert.equal(validateDeepLink({ view: "external" }), null);
assert.equal(validateDeepLink({ view: "workspace", step: "step-9" }), null);
assert.equal(validateDeepLink({ view: "workspace", subview: "shell" }), null);
assert.equal(validateDeepLink({ view: "workspace", project: "../evil" }), null);
assert.equal(validateDeepLink({ view: "workspace", label: "x".repeat(41) }), null);
for (const badRef of [
  "",
  ".",
  "..",
  "a/./b",
  "a/../b",
  "../secret",
  "%2e%2e/secret",
  "a%2eb",
  "c:win",
  "a\\b",
  "/abs/path",
  "reports/ok.json\n",
  "a".repeat(257),
]) {
  assert.equal(
    validateDeepLink({ view: "workspace", report_ref: badRef }),
    null,
    `validateDeepLink 须拒绝非法 report_ref：${JSON.stringify(badRef)}`,
  );
}
for (const badJob of ["", "bad/id", "job:1", "job\\1", "job_1\n", "job 1", "j".repeat(65)]) {
  assert.equal(
    validateDeepLink({ view: "workspace", job_id: badJob }),
    null,
    `validateDeepLink 须拒绝非法 job_id：${JSON.stringify(badJob)}`,
  );
}

// 2.3 parseChatLinks
const manyLinks = Array.from({ length: 16 }, (_, i) => ({
  view: "workspace",
  label: `link-${i}`,
}));
const parsedLinks = parseChatLinks([{ view: "bad" }, ...manyLinks]);
assert.equal(parsedLinks.length, MAX_CHAT_LINKS);
assert.equal(parsedLinks[0].label, "link-0");
assert.deepEqual(parseChatLinks("not-array"), []);

// 2.4 parseChatCards (含跨字段校验 send_message/deep_link 与数量上限)
const validCard = {
  kind: "eval_summary",
  title: "评测摘要",
  summary: "准确率已达标",
  payload: { exact_match: 0.82 },
  actions: [
    { id: "ok-send", label: "继续优化", kind: "send_message", text: "请继续优化学习率" },
    { id: "bad-send", label: "空消息", kind: "send_message", text: "   " },
    { id: "ok-link", label: "看评测", kind: "deep_link", link: { view: "workspace", subview: "eval" } },
    { id: "bad-link", label: "坏深链", kind: "deep_link" },
    { id: "bad-extra-link", label: "坏附链", kind: "open_upload", link: { view: "workspace", report_ref: "../x" } },
    { id: "ok-upload", label: "上传数据", kind: "open_upload" },
    { id: "ok-reopen", label: "继续对话", kind: "reopen" },
  ],
  links: [{ view: "playground", project: "demo-app" }, { view: "evil" }],
};
const parsedCards = parseChatCards([
  { kind: "unknown", title: "x" },
  { kind: "eval_summary", title: "   " },
  validCard,
]);
assert.equal(parsedCards.length, 1);
assert.deepEqual(
  parsedCards[0].actions.map((a) => a.id),
  ["ok-send", "ok-link", "ok-upload", "ok-reopen"],
);
assert.equal(parsedCards[0].links.length, 1);
const overflowCards = parseChatCards(
  Array.from({ length: 12 }, (_, i) => ({
    kind: "upload_data",
    title: `card-${i}`,
    actions: Array.from({ length: 12 }, (_, j) => ({
      id: `a-${j}`,
      label: `动作${j}`,
      kind: "open_upload",
    })),
    links: Array.from({ length: 12 }, () => ({ view: "home" })),
  })),
);
assert.equal(overflowCards.length, MAX_CHAT_CARDS);
assert.equal(overflowCards[0].actions.length, MAX_CARD_ACTIONS);
assert.equal(overflowCards[0].links.length, MAX_CARD_LINKS);

// 2.5 validateUploadCandidate
assert.deepEqual(validateUploadCandidate("train.JSONL", 128), { ok: true, ext: ".jsonl" });
assert.deepEqual(validateUploadCandidate("qa.csv", 1024), { ok: true, ext: ".csv" });
assert.deepEqual(validateUploadCandidate("sheet.xlsx", 2048), { ok: true, ext: ".xlsx" });
assert.equal(validateUploadCandidate("notes.txt", 10).ok, false);
assert.equal(validateUploadCandidate("", 10).ok, false);
assert.equal(validateUploadCandidate(".", 10).ok, false);
assert.equal(validateUploadCandidate("..", 10).ok, false);
assert.equal(validateUploadCandidate("../train.jsonl", 10).ok, false);
assert.equal(validateUploadCandidate("dir/train.jsonl", 10).ok, false);
assert.equal(validateUploadCandidate("dir\\train.jsonl", 10).ok, false);
assert.equal(validateUploadCandidate("bad\nname.jsonl", 10).ok, false);
assert.equal(validateUploadCandidate("train.jsonl", 0).ok, false);
assert.equal(validateUploadCandidate("train.jsonl", -5).ok, false);
assert.equal(validateUploadCandidate("train.jsonl", Number.NaN).ok, false);
assert.equal(validateUploadCandidate("train.jsonl", DEFAULT_MAX_CHAT_UPLOAD_BYTES + 1).ok, false);
assert.deepEqual(validateUploadCandidate("a".repeat(249) + ".jsonl", 10), {
  ok: true,
  ext: ".jsonl",
});
assert.equal(validateUploadCandidate("a".repeat(250) + ".jsonl", 10).ok, false);

// 2.6 shouldReopenStream
assert.equal(shouldReopenStream("done"), true);
assert.equal(shouldReopenStream("failed"), true);
assert.equal(shouldReopenStream("cancelled"), false);
assert.equal(shouldReopenStream("running"), false);
assert.equal(shouldReopenStream("clarifying"), false);
assert.equal(shouldReopenStream(null), false);
assert.equal(shouldReopenStream(undefined), false);

// 2.7 chatStateLabel (含原型键)
assert.deepEqual(chatStateLabel("done"), { label: "训练完成（可继续对话）", tone: "ok" });
assert.deepEqual(chatStateLabel("failed"), { label: "执行失败（可补充重试）", tone: "bad" });
assert.deepEqual(chatStateLabel("clarifying"), { label: "等待补充信息", tone: "warn" });
assert.deepEqual(chatStateLabel(""), { label: "未知状态", tone: "muted" });
for (const protoKey of ["__proto__", "toString", "constructor", "hasOwnProperty"]) {
  assert.deepEqual(chatStateLabel(protoKey), { label: protoKey, tone: "muted" });
}

// 2.8 isTrainDeployApproval
assert.equal(isTrainDeployApproval("deploy", undefined), false);
assert.equal(isTrainDeployApproval("deploy", {}), true);
assert.equal(isTrainDeployApproval("deploy", { action: "train" }), true);
assert.equal(isTrainDeployApproval("deploy", { action: "eval" }), false);
assert.equal(isTrainDeployApproval("deploy", { action: "export" }), false);
assert.equal(isTrainDeployApproval("deploy", { action: "stop" }), false);
assert.equal(isTrainDeployApproval("brief", { action: "train" }), false);

// 2.8b parseChatTarget VRAM MiB -> GiB 映射与显式字段优先
assert.equal(
  parseChatTarget({ alias: "gpu1", hardware: { gpu_name: "RTX 4090", vram_total_mib: 24576 } })
    ?.vram_gb,
  24,
);
assert.equal(
  parseChatTarget({ alias: "gpu1", vram_gb: 16, hardware: { vram_total_mib: 24576 } })?.vram_gb,
  16,
);
assert.equal(
  parseChatTarget({ alias: "gpu1", hardware: { vram_gb: 12, vram_total_mib: 24576 } })?.vram_gb,
  12,
);
assert.equal(
  parseChatTarget({ alias: "gpu1", hardware: { vram_total_mib: 0 } })?.vram_gb,
  null,
);

// 2.9 formatTargetOption
assert.equal(formatTargetOption({ alias: "local" }), "本机 (local)");
assert.equal(formatTargetOption({ alias: "local", label: "工作站" }), "工作站 (local)");
assert.equal(
  formatTargetOption({ alias: "gpu198", label: "训练机", host: "10.0.0.198", gpu: "RTX 4090" }),
  "训练机 (gpu198) · 10.0.0.198 · RTX 4090",
);
assert.equal(formatTargetOption({ alias: "gpu198" }), "gpu198");

// 2.10 resolveDeepLinkAnchorId (simple & dev)
for (const [subview, simpleExpected, devExpected] of [
  ["data_lab", "step-1", "dev-data-reports"],
  ["synth", "step-1", "dev-data-reports"],
  ["public_hub", "step-1", "dev-data-reports"],
  ["model_config", "step-2", "dev-model-config"],
  ["recommend", "step-2", "dev-model-config"],
  ["logs", "job-monitor-section", "job-monitor-section"],
  ["series", "job-monitor-section", "job-monitor-section"],
  ["eval", "step-4", "dev-data-reports"],
  ["export", "step-5", "dev-export-section"],
  ["code", "dev-code-section", "dev-code-section"],
]) {
  assert.equal(resolveDeepLinkAnchorId({ view: "workspace", subview }, true), simpleExpected);
  assert.equal(resolveDeepLinkAnchorId({ view: "workspace", subview }, false), devExpected);
}
assert.equal(resolveDeepLinkAnchorId({ view: "workspace", step: "step-3" }, true), "step-3");
assert.equal(resolveDeepLinkAnchorId({ view: "workspace", step: "step-3" }, false), null);
assert.equal(resolveDeepLinkAnchorId({ view: "home" }, true), null);

// 3. m2c_helpers.ts 与 api.ts 本地解析器一致性校验（正则/枚举/上限）
const apiSrc = readWeb("src/lib/api.ts");
assert.deepEqual(extractSetLiteral(apiSrc, "CHAT_LINK_VIEWS"), extractSetLiteral(helpersSrc, "DEEP_LINK_VIEWS"));
assert.deepEqual(extractSetLiteral(apiSrc, "CHAT_LINK_STEPS"), extractSetLiteral(helpersSrc, "DEEP_LINK_STEPS"));
assert.deepEqual(extractSetLiteral(apiSrc, "CHAT_LINK_SUBVIEWS"), extractSetLiteral(helpersSrc, "DEEP_LINK_SUBVIEWS"));
assert.deepEqual(extractSetLiteral(apiSrc, "CHAT_CARD_KINDS_SET"), extractSetLiteral(helpersSrc, "CHAT_CARD_KINDS"));
assert.deepEqual(
  extractSetLiteral(apiSrc, "CHAT_CARD_ACTION_KINDS_SET"),
  extractSetLiteral(helpersSrc, "CHAT_CARD_ACTION_KINDS"),
);
assert.equal(extractRegexLiteral(apiSrc, "CHAT_PROJECT_RE"), extractRegexLiteral(helpersSrc, "PROJECT_NAME_RE"));
assert.equal(extractRegexLiteral(apiSrc, "CHAT_JOB_ID_RE"), extractRegexLiteral(helpersSrc, "JOB_ID_RE"));
assert.equal(extractRegexLiteral(apiSrc, "CHAT_REPORT_REF_RE"), extractRegexLiteral(helpersSrc, "REPORT_REF_RE"));
for (const snippet of [
  "value.length <= 256",
  "v.length <= 40",
  "maxItems = 12",
  "id.length < 1 || id.length > 48",
  "label.length < 1 || label.length > 24",
  "rawText.length > 500",
  "title.length < 1 || title.length > 80",
  "rawSummary.length > 300",
  "actions.length >= 8",
  "parseChatLinks(obj.links, 8)",
  "out.length >= 8",
  'if (kind === "send_message" && (!text || !text.trim())) return null;',
  'if (kind === "deep_link" && !link) return null;',
]) {
  assert.ok(apiSrc.includes(snippet), `api.ts 本地解析器与 m2c_helpers.ts 不一致，缺少：${snippet}`);
}

// 4. 3 个组件文件静态卫生扫描
const componentFiles = [
  "src/components/ChatDataUploadCard.tsx",
  "src/components/ChatActionCards.tsx",
  "src/components/ChatView.tsx",
];
const usedM2cClasses = new Set();
for (const rel of componentFiles) {
  const raw = readWeb(rel);
  const stripped = scanJs(raw);
  assertM2cHygiene(rel, raw, stripped);
  for (const cls of collectUsedClasses(stripped, "chat-m2c")) {
    usedM2cClasses.add(cls);
  }
}
for (const tone of ["ok", "warn", "bad", "muted"]) {
  usedM2cClasses.add(`chat-m2c-tone-${tone}`);
}

// ChatView.tsx 专项约束
const chatViewRaw = readWeb("src/components/ChatView.tsx");
const chatViewStripped = scanJs(chatViewRaw);
for (const btnTag of chatViewStripped.match(/<button\b[^>]*>/g) ?? []) {
  assert.ok(/\btype\s*=\s*"button"/.test(btnTag), `ChatView.tsx 每个 <button> 须显式声明 type="button"：${btnTag}`);
}
assert.ok(
  /<ChatDataUploadCard\b[\s\S]*?\bkey=\{conversation\.id\}/.test(chatViewStripped),
  "ChatView.tsx 须使用 key={conversation.id} 挂载 ChatDataUploadCard",
);
for (const anchor of [
  "initialCursor",
  "currentState",
  "onAuthError",
  "shouldReopenStream(stateRef.current)",
  "ChatContextBar",
  "DeployTargetApprovalCard",
  "ChatEmbeddedCards",
  "try {",
  "localStorage",
]) {
  assert.ok(chatViewStripped.includes(anchor), `ChatView.tsx 缺少关键锚点：${anchor}`);
}
const onApprovalStart = chatViewStripped.indexOf("onApproval:");
const onApprovalEnd = chatViewStripped.indexOf("onState:", onApprovalStart);
assert.ok(onApprovalStart !== -1 && onApprovalEnd > onApprovalStart, "ChatView.tsx 应包含 onApproval 与 onState 回调");
assert.ok(
  chatViewStripped.slice(onApprovalStart, onApprovalEnd).includes("reload()"),
  "ChatView.tsx onApproval 须调用 reload() 拉取审批详情与目标列表",
);
const useStagedStart = chatViewStripped.indexOf("const handleUseStagedPath =");
const useStagedEnd = chatViewStripped.indexOf("const decisionOf =", useStagedStart);
assert.ok(useStagedStart !== -1 && useStagedEnd > useStagedStart, "ChatView.tsx 应定义 handleUseStagedPath");
const useStagedSlice = chatViewStripped.slice(useStagedStart, useStagedEnd);
assert.ok(
  useStagedSlice.includes("我已上传数据文件，暂存路径为：${stagingPath}"),
  "ChatView.tsx handleUseStagedPath 须发送不含原始 filename 的暂存路径文案",
);
assert.equal(
  useStagedSlice.includes("${filename}"),
  false,
  "ChatView.tsx handleUseStagedPath 不得插值原始 ${filename}",
);
const actionCardsStripped = scanJs(readWeb("src/components/ChatActionCards.tsx"));
assert.ok(actionCardsStripped.includes("detailLoading"), "ChatActionCards.tsx 须包含 detailLoading 加载态守卫");
assert.ok(
  actionCardsStripped.includes("selectedTarget={payloadTarget}"),
  "ChatActionCards.tsx DeployApprovalFooter 须透传 payloadTarget 而非伪造目标",
);

// 5. chat.ts 严格 1 处 EventSource 与守卫锚点
const chatLibStripped = scanJs(readWeb("src/lib/chat.ts"));
assert.equal(
  (chatLibStripped.match(/\bnew\s+EventSource\b/g) ?? []).length,
  1,
  "web/src/lib/chat.ts 须严格保留 1 处 new EventSource",
);
for (const anchor of ["initialCursor", "currentState", "onAuthError", "drainSseBuffer"]) {
  assert.ok(chatLibStripped.includes(anchor), `web/src/lib/chat.ts 缺少关键锚点：${anchor}`);
}

// 6. api.ts 导出与解析器接线
assert.ok(/export\s+async\s+function\s+uploadConversationData\b/.test(apiSrc));
for (const [fnName, needles] of [
  ["parseTextContent", ["parseChatCards(obj.cards)", "parseChatLinks(obj.links)"]],
  ["parseTrainReportContent", ["parseChatLinks(obj.links)"]],
  ["getConversation", ["approval_details", "targets", "last_event_seq"]],
  ["decideApproval", ["options?: { target?: string | null }"]],
]) {
  const start = apiSrc.indexOf(`function ${fnName}`);
  assert.ok(start !== -1, `api.ts 应定义 ${fnName}`);
  const end = apiSrc.indexOf("\n}", start);
  const slice = apiSrc.slice(start, end === -1 ? start + 2000 : end + 2);
  for (const needle of needles) {
    assert.ok(slice.includes(needle), `api.ts ${fnName} 缺少：${needle}`);
  }
}
const unsafeKeysDef = apiSrc.match(/const\s+UNSAFE_RECORD_KEYS\s*=\s*new\s+Set\(\[([\s\S]*?)\]\)/);
assert.ok(unsafeKeysDef, "api.ts 须定义 UNSAFE_RECORD_KEYS");
for (const badKey of ["__proto__", "constructor", "prototype"]) {
  assert.ok(unsafeKeysDef[1].includes(`"${badKey}"`), `UNSAFE_RECORD_KEYS 须包含 ${badKey}`);
}
const getConvStart = apiSrc.indexOf("function getConversation");
const getConvEnd = apiSrc.indexOf("\n}", getConvStart);
const getConvSlice = apiSrc.slice(getConvStart, getConvEnd === -1 ? getConvStart + 2000 : getConvEnd + 2);
assert.equal(
  (getConvSlice.match(/UNSAFE_RECORD_KEYS\.has\(approvalId\)/g) ?? []).length,
  2,
  "api.ts getConversation 须在 approvals 与 approval_details 两个循环中跳过不安全键",
);

// 7. styles.css 非主题块零裸色值 & chat-m2c-* 100% 覆盖
const cssClean = readWeb("src/styles.css").replace(/\/\*[\s\S]*?\*\//g, "");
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
    const colorHit = body.match(/#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(/);
    assert.equal(
      colorHit,
      null,
      `styles.css 非主题块 (${selector.trim().replace(/\s+/g, " ")}) 不得包含裸色值：${colorHit?.[0]}`,
    );
  }
  pos = end;
}
const cssM2cClasses = collectCssClasses(cssClean, "chat-m2c");
assert.ok(usedM2cClasses.size > 0, "M2-C 组件须引用 chat-m2c-* 样式类");
for (const cls of usedM2cClasses) {
  assert.ok(cssM2cClasses.has(cls), `styles.css 缺少 M2-C 引用的类名：.${cls}`);
}

// 8. App.tsx 延迟深链顺序、锚点、ChatView 接线与 JSX 精确数量
const appSrc = readWeb("src/App.tsx");
const selectedEffectEnd = appSrc.indexOf("}, [selected]);");
const viewEffectEnd = appSrc.indexOf("}, [view]);");
const pendingMarkerIdx = appSrc.indexOf("if (!pendingDeepLink) return;");
const selectedEffectIdx = selectedEffectEnd > 0 ? appSrc.lastIndexOf("useEffect(", selectedEffectEnd) : -1;
const viewEffectIdx = viewEffectEnd > 0 ? appSrc.lastIndexOf("useEffect(", viewEffectEnd) : -1;
const pendingEffectIdx = pendingMarkerIdx > 0 ? appSrc.lastIndexOf("useEffect(", pendingMarkerIdx) : -1;
assert.ok(selectedEffectIdx > 0 && viewEffectIdx > selectedEffectIdx, "App.tsx 须先有 useEffect([selected]) 再有 useEffect([view])");
assert.ok(pendingEffectIdx > viewEffectIdx, "App.tsx pendingDeepLink useEffect 须严格位于 useEffect([selected]) 与 useEffect([view]) 之后");

const chatTags = findJsxSelfClosingTags(appSrc, "ChatView");
assert.equal(chatTags.length, 1, "App.tsx 须恰好挂载 1 处 <ChatView />");
for (const prop of [
  "onNavigateDeepLink={handleNavigateDeepLink}",
  "onProjectsChanged={handleChatProjectsChanged}",
  "onAuthError={handleChildAuthError}",
]) {
  assert.ok(chatTags[0].includes(prop), `ChatView 须接线 ${prop}`);
}
for (const wrapperId of ['id="dev-model-config"', 'id="dev-code-section"', 'id="dev-export-section"']) {
  assert.ok(appSrc.includes(wrapperId), `App.tsx 须包含深链锚点容器 ${wrapperId}`);
}
assert.equal(findJsxSelfClosingTags(appSrc, "ExportDeployPanel").length, 1, "ExportDeployPanel 数量须为 1");
assert.equal(findJsxSelfClosingTags(appSrc, "DevExportCard").length, 2, "DevExportCard 数量须为 2");
assert.equal(findJsxSelfClosingTags(appSrc, "PlaygroundPanel").length, 3, "PlaygroundPanel 数量须为 3");
assert.equal(findJsxSelfClosingTags(appSrc, "DataReports").length, 3, "DataReports 数量须为 3");
assert.equal(findJsxSelfClosingTags(appSrc, "SynthDataWizard").length, 1, "SynthDataWizard 数量须为 1");
assert.equal(findJsxSelfClosingTags(appSrc, "PublicDatasetPanel").length, 1, "PublicDatasetPanel 数量须为 1");
assert.equal(findJsxSelfClosingTags(appSrc, "ModelConfigPanel").length, 2, "ModelConfigPanel 数量须为 2");

const step2Idx = appSrc.indexOf('id="step-2"');
const step3Idx = appSrc.indexOf('id="step-3"');
const devBranchIdx = appSrc.indexOf("{/* 选型推荐（11a + UX-05）");
const step2Slice = appSrc.slice(step2Idx, step3Idx);
const devSlice = appSrc.slice(devBranchIdx, appSrc.indexOf("<ProjectCodePage", devBranchIdx));
assert.equal(findJsxSelfClosingTags(step2Slice, "ModelConfigPanel").length, 1, "step2Slice ModelConfigPanel 数量须为 1");
assert.equal(findJsxSelfClosingTags(devSlice, "ModelConfigPanel").length, 1, "devSlice ModelConfigPanel 数量须为 1");
assert.equal(devSlice.includes("<details"), false, "devSlice 不得包含 <details");

console.log(
  `m2c_chat 自检通过：纯函数运行时校验、api.ts 解析器一致性、3 组件零污染卫生、` +
    `${usedM2cClasses.size} 个 chat-m2c-* 样式类全覆盖、chat.ts 守卫与 App.tsx 延迟深链接线均符合预期`,
);
