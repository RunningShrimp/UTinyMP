// M2-A 两阶段 AI 合成数据、多币种预算与样本精修自检：node web/scripts/check_m2a_distill.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  budgetCurrencyLabel,
  buildPayloadKey,
  detectUnpricedWarning,
  distillSampleStatusLabel,
  extractLatestProgress,
  formatCurrencyMap,
  formatDistillCost,
  needsApprovalForRun,
  parseSeedLines,
} from "../src/lib/m2a_helpers.ts";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(SCRIPT_DIR, "..");

function readWeb(relPath) {
  return readFileSync(path.join(WEB_DIR, relPath), "utf8");
}

function scanJs(source, start = 0, stopAtZeroBrace = false) {
  const out = stopAtZeroBrace ? null : [];
  let braceDepth = 0;
  let parenDepth = 0;
  let seenOpenBrace = false;
  let mode = "code";
  const templateBraceStack = [];

  for (let i = start; i < source.length; ) {
    const ch = source[i];
    const next = source[i + 1];

    if (mode === "template") {
      if (ch === "\\") {
        if (out) out.push(source.slice(i, i + 2));
        i += 2;
        continue;
      }
      if (ch === "`") {
        if (out) out.push(ch);
        i += 1;
        mode = "code";
        continue;
      }
      if (ch === "$" && next === "{") {
        if (out) out.push("${");
        i += 2;
        templateBraceStack.push(braceDepth);
        braceDepth += 1;
        mode = "code";
        continue;
      }
      if (out) out.push(ch);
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
      if (out) out.push(source.slice(commentStart, i).includes("\n") ? "\n" : " ");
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
      if (out) out.push(source.slice(litStart, i));
      continue;
    }
    if (ch === "`") {
      if (out) out.push(ch);
      i += 1;
      mode = "template";
      continue;
    }

    if (ch === "(") parenDepth += 1;
    else if (ch === ")" && parenDepth > 0) parenDepth -= 1;
    else if (ch === "{") {
      if (parenDepth === 0 && braceDepth === 0) seenOpenBrace = true;
      braceDepth += 1;
    } else if (ch === "}") {
      braceDepth -= 1;
      if (
        templateBraceStack.length > 0 &&
        braceDepth === templateBraceStack[templateBraceStack.length - 1]
      ) {
        templateBraceStack.pop();
        if (out) out.push(ch);
        i += 1;
        mode = "template";
        continue;
      }
      if (stopAtZeroBrace && seenOpenBrace && braceDepth === 0) {
        return { text: "", end: i + 1 };
      }
    }

    if (out) out.push(ch);
    i += 1;
  }

  return stopAtZeroBrace ? { text: "", end: -1 } : { text: out.join(""), end: source.length };
}

function stripJsComments(source) {
  return scanJs(source, 0, false).text;
}

function findJsxSelfClosingTags(source, tagName) {
  const re = new RegExp(`<${tagName}\\b[\\s\\S]*?/>`, "g");
  return [...source.matchAll(re)].map((match) => match[0]);
}

function sliceFunctionBody(source, header) {
  const start = source.indexOf(header);
  assert.notEqual(start, -1, `缺少函数定义：${header}`);
  const { end } = scanJs(source, start, true);
  assert.notEqual(end, -1, `函数体未闭合：${header}`);
  return source.slice(start, end);
}

// 1. m2a_helpers.ts 零依赖与 Node 22 可擦除 TS 约束
const helpersSrc = readWeb("src/lib/m2a_helpers.ts");
const helpersStripped = stripJsComments(helpersSrc);
const exportFromRe =
  /(?:^|;)\s*export\s+(?:type\s+)?(?:\*(?:\s+as\s+[A-Za-z_$][\w$]*)?|\{[^}]*\})\s*from\s*["']/m;
assert.equal(/^\s*import\b/m.test(helpersStripped), false, "m2a_helpers.ts 不得包含 import 语句");
assert.equal(/\bimport\s*\(/.test(helpersStripped), false, "m2a_helpers.ts 不得包含动态 import()");
assert.equal(exportFromRe.test(helpersStripped), false, "m2a_helpers.ts 不得包含 export ... from 语句");

// 2. 全部 9 个纯函数运行时断言
// 2.1 formatCurrencyMap
assert.equal(formatCurrencyMap({ USD: 0.12, CNY: 1.5 }), "CNY 1.50 · USD 0.12");
assert.equal(formatCurrencyMap({ usd: 0.0023 }), "USD 0.0023");
assert.equal(formatCurrencyMap({ cny: -0.0045 }), "CNY -0.0045");
assert.equal(formatCurrencyMap({ USD: 0.004, usd: 0.003 }), "USD 0.0070");
assert.equal(formatCurrencyMap({}), "—");
assert.equal(formatCurrencyMap(null), "—");
assert.equal(formatCurrencyMap(undefined), "—");
assert.equal(
  formatCurrencyMap({
    USD: Number.NaN,
    CNY: Number.POSITIVE_INFINITY,
    "  ": 1,
  }),
  "—",
);

// 2.2 formatDistillCost
assert.equal(formatDistillCost(null, "USD"), "—");
assert.equal(formatDistillCost(undefined, "CNY"), "—");
assert.equal(formatDistillCost(Number.NaN, "USD"), "—");
assert.equal(formatDistillCost(Number.POSITIVE_INFINITY, "USD"), "—");
assert.equal(formatDistillCost(null, "USD", { USD: 0.25 }), "USD 0.25");
assert.equal(
  formatDistillCost(null, "MIXED", { USD: 0.12, CNY: 1.5 }),
  "CNY 1.50 · USD 0.12",
);
assert.equal(
  formatDistillCost(1.62, "USD", { USD: 0.12, CNY: 1.5 }),
  "CNY 1.50 · USD 0.12",
  "多币种明细存在时严禁混算单币种标量",
);
const mixedNoMap = formatDistillCost(null, "MIXED");
assert.equal(mixedNoMap, "多币种（详见分项）");
assert.equal(mixedNoMap.includes("null"), false);
assert.equal(mixedNoMap.includes("MIXED"), false);
assert.equal(mixedNoMap.includes("0"), false);
const unpricedNoMap = formatDistillCost(null, "UNPRICED");
assert.equal(unpricedNoMap, "未核价（仅按 token）");
assert.equal(unpricedNoMap.includes("null"), false);
assert.equal(unpricedNoMap.includes("0"), false);
assert.equal(formatDistillCost(null, "UNPRICED", { CNY: 0.8 }), "CNY 0.80");
assert.equal(formatDistillCost(0.12, "usd"), "0.12 USD");
assert.equal(formatDistillCost(0.005, "CNY"), "0.0050 CNY");
assert.equal(formatDistillCost(1.5, ""), "1.50");

// 2.3 budgetCurrencyLabel
assert.equal(budgetCurrencyLabel("USD"), "美元 (USD)");
assert.equal(budgetCurrencyLabel(" cny "), "人民币 (CNY)");
assert.equal(budgetCurrencyLabel("MIXED"), "多币种（不混算）");
assert.equal(budgetCurrencyLabel("unpriced"), "未核价（仅按 token）");
assert.equal(budgetCurrencyLabel("EUR"), "—");
assert.equal(budgetCurrencyLabel(null), "—");
assert.equal(budgetCurrencyLabel(undefined), "—");
assert.equal(budgetCurrencyLabel(""), "—");

// 2.4 detectUnpricedWarning
assert.equal(
  detectUnpricedWarning({
    unpriced: false,
    judgePriceUnverified: false,
    unpricedCurrencies: [],
    warnings: ["   "],
  }),
  null,
);
const unpricedWarn = detectUnpricedWarning({
  unpriced: true,
  judgePriceUnverified: true,
  unpricedCurrencies: ["teacher:foo", " ", "judge:bar"],
  warnings: [" 重复提示 ", "重复提示", "额外说明"],
});
assert.ok(unpricedWarn !== null);
assert.ok(unpricedWarn.includes("教师未配置单价"));
assert.ok(unpricedWarn.includes("评委单价未核验"));
assert.ok(unpricedWarn.includes("teacher:foo、judge:bar"));
assert.equal(unpricedWarn.split("重复提示").length - 1, 1, "warnings 须去重");
assert.ok(unpricedWarn.includes("额外说明"));

// 2.5 distillSampleStatusLabel
assert.equal(distillSampleStatusLabel("failed", "pass", "raw").tone, "bad");
assert.equal(distillSampleStatusLabel("ok", "fail", "raw").tone, "bad");
assert.deepEqual(distillSampleStatusLabel("ok", "pass", "raw"), { label: "通过", tone: "ok" });
assert.deepEqual(distillSampleStatusLabel("ok", "pass", "none"), {
  label: "通过（无思考链）",
  tone: "warn",
});
assert.deepEqual(distillSampleStatusLabel("ok", "skip", "summary"), {
  label: "已跳过",
  tone: "muted",
});
assert.deepEqual(distillSampleStatusLabel("ok", "skip", "none"), {
  label: "跳过（无思考链）",
  tone: "warn",
});
assert.deepEqual(distillSampleStatusLabel("ok", "", "raw"), { label: "已完成", tone: "ok" });
assert.deepEqual(distillSampleStatusLabel("ok", "", "none"), {
  label: "成功（无思考链）",
  tone: "warn",
});
assert.equal(distillSampleStatusLabel("pending", "pass", "raw").tone, "ok");
assert.equal(distillSampleStatusLabel("pending", "skip", "raw").tone, "muted");
assert.deepEqual(distillSampleStatusLabel("", "", ""), { label: "待处理", tone: "muted" });

// 2.6 parseSeedLines
assert.deepEqual(parseSeedLines(""), { seeds: [], errors: [] });
const parsedGood = parseSeedLines(
  '  第一条问题  \r\n\r\n{"input":"第二条问题"}\r\n{"id":" s-1 ","input":"第三条问题"}',
);
assert.deepEqual(parsedGood.errors, []);
assert.deepEqual(parsedGood.seeds, [
  { input: "第一条问题" },
  { input: "第二条问题" },
  { id: "s-1", input: "第三条问题" },
]);
const parsedBad = parseSeedLines(
  [
    '{"id":"dup","input":"ok1"}',
    "{bad json",
    '{"input":"   "}',
    '{"input":"a\\u0000b"}',
    '{"id":123,"input":"bad id type"}',
    '{"id":" dup ","input":"dup row"}',
    "plain\0bad",
    "[标签] 普通文本",
  ].join("\r\n"),
);
assert.deepEqual(parsedBad.seeds, [
  { id: "dup", input: "ok1" },
  { input: "[标签] 普通文本" },
]);
assert.equal(parsedBad.errors.length, 6);
assert.ok(parsedBad.errors[0].startsWith("第 2 行："));
assert.ok(parsedBad.errors[1].startsWith("第 3 行："));
assert.ok(parsedBad.errors[2].startsWith("第 4 行："));
assert.ok(parsedBad.errors[3].startsWith("第 5 行："));
assert.ok(parsedBad.errors[4].startsWith("第 6 行：") && parsedBad.errors[4].includes("dup"));
assert.ok(parsedBad.errors[5].startsWith("第 7 行："));

// 2.7 extractLatestProgress
assert.equal(extractLatestProgress(""), null);
assert.equal(extractLatestProgress("普通日志行\n[distill-progress] {broken"), null);
assert.deepEqual(
  extractLatestProgress(
    [
      'info [distill-progress] {"completed":1,"total":4,"done":1,"failed":0,"cached":0}',
      'bad1 [distill-progress] {"completed":1.5,"total":4,"done":1,"failed":0,"cached":0}',
      'bad2 [distill-progress] {"completed":-1,"total":4,"done":1,"failed":0,"cached":0}',
      'bad3 [distill-progress] {"completed":true,"total":4,"done":1,"failed":0,"cached":0}',
      'good [distill-progress] {"completed":2,"total":4,"done":1,"failed":0,"cached":1}',
      'tail [distill-progress] {"completed":3,"total":"4","done":2,"failed":0,"cached":1}',
    ].join("\n"),
  ),
  { completed: 2, total: 4, done: 1, failed: 0, cached: 1 },
);
assert.deepEqual(
  extractLatestProgress('[distill-progress] {"completed":0,"total":0,"done":0,"failed":0,"cached":0}'),
  { completed: 0, total: 0, done: 0, failed: 0, cached: 0 },
);

// 2.8 needsApprovalForRun
assert.equal(needsApprovalForRun({ unpriced: true, judgePriceUnverified: false, hasBudget: true }), true);
assert.equal(needsApprovalForRun({ unpriced: false, judgePriceUnverified: true, hasBudget: true }), true);
assert.equal(needsApprovalForRun({ unpriced: false, judgePriceUnverified: false, hasBudget: false }), true);
assert.equal(needsApprovalForRun({ unpriced: false, judgePriceUnverified: false, hasBudget: true }), false);
assert.equal(needsApprovalForRun({}), false);

// 2.9 buildPayloadKey
assert.equal(
  buildPayloadKey("saveDistillSeeds", { b: 2, a: 1, omit: undefined }),
  buildPayloadKey("saveDistillSeeds", { a: 1, b: 2 }),
);
const circular = { name: "root" };
circular.self = circular;
const circularKey = buildPayloadKey("editDistillSample", circular);
assert.ok(circularKey.includes("[Circular]"));
const sharedLeaf = { x: 1, y: 2 };
const sharedKey = buildPayloadKey("saveDistillSeeds", { first: sharedLeaf, second: sharedLeaf });
assert.equal(sharedKey.includes("[Circular]"), false, "共享非循环引用不得误标 [Circular]");
assert.equal(sharedKey, 'saveDistillSeeds:{"first":{"x":1,"y":2},"second":{"x":1,"y":2}}');

// 3. SynthDataWizard.tsx 结构与安全卫生断言
const wizardSrc = readWeb("src/components/SynthDataWizard.tsx");
const wizardStripped = stripJsComments(wizardSrc);
for (const anchor of [
  "function SynthDataWizardInner(",
  "<SynthDataWizardInner key={props.name}",
  "projectEpochRef",
  "onAuthErrorRef",
  "seedEstimateReqRef",
  "runIdempotentAction",
  "generateDistillSeeds",
  "saveDistillSeeds",
  "startDistill",
  "editDistillSample",
  "deleteDistillSample",
  "packageDistillDataset",
  "warnings",
  "clearDistillPlan",
  "seenIds.has(cleanId)",
  "existingIds.has(id)",
  "自动编号",
  "aria-expanded",
  'role="progressbar"',
  'role="alert"',
]) {
  assert.ok(wizardStripped.includes(anchor), `SynthDataWizard.tsx 缺少关键锚点：${anchor}`);
}
const clearPlanBody = sliceFunctionBody(wizardSrc, "function clearDistillPlan()");
assert.ok(
  clearPlanBody.length < 400,
  `clearDistillPlan 切片过长（${clearPlanBody.length}），疑似越界`,
);
assert.ok(
  clearPlanBody.includes("setDistillPlan(null)") && clearPlanBody.includes("setApprove(false)"),
  "clearDistillPlan 须同时调用 setDistillPlan(null) 与 setApprove(false)",
);

const anyAnnotationRe =
  /:\s*any\b|\bas\s+any\b|<\s*any\s*>|\bany\s*\[\s*\]|\bArray\s*<\s*any\s*>|\bPromise\s*<\s*any\s*>|\bSet\s*<\s*any\s*>|\b(?:Map|Record)\s*<[^,>]+,\s*any\s*>/;
assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(wizardSrc), false, "SynthDataWizard.tsx 不得包含 #hex 字面量");
assert.equal(/rgba?\(/.test(wizardSrc), false, "SynthDataWizard.tsx 不得包含 rgb()/rgba() 字面量");
assert.equal(/hsla?\(/.test(wizardSrc), false, "SynthDataWizard.tsx 不得包含 hsl()/hsla() 字面量");
assert.equal(anyAnnotationRe.test(wizardStripped), false, "SynthDataWizard.tsx 不得包含 TS any 注解");
assert.equal(
  wizardStripped.includes("dangerouslySetInnerHTML"),
  false,
  "SynthDataWizard.tsx 不得使用 dangerouslySetInnerHTML",
);
assert.equal(
  /\bnew\s+EventSource\b/.test(wizardStripped),
  false,
  "SynthDataWizard.tsx 不得直接使用 new EventSource",
);
const nativeDialogRe =
  /\b(?:confirm|alert|prompt)\s*(?:\?\.\s*)?\(|\b(?:window|globalThis|self|top|parent|frames)\s*(?:\?\.\s*)?\[\s*(?:"(?:confirm|alert|prompt)"|'(?:confirm|alert|prompt)'|`(?:confirm|alert|prompt)`)\s*\]\s*(?:\?\.\s*)?\(/;
assert.equal(
  nativeDialogRe.test(wizardStripped),
  false,
  "SynthDataWizard.tsx 不得调用原生 confirm/alert/prompt（含 window.*/globalThis.* 及下标访问）",
);
assert.equal(/[✓✗]/.test(wizardSrc), false, "SynthDataWizard.tsx 不得包含裸 ✓/✗ 字符");
for (const tag of wizardStripped.match(/<a\b[^>]*>/gi) ?? []) {
  if (/\bhref\s*=/.test(tag)) {
    assert.ok(
      /\bhref=\{\s*`#step-/.test(tag),
      `SynthDataWizard.tsx 不得包含下载/外链 <a href>（仅允许 #step- 页内锚点）：${tag}`,
    );
  }
}

// 4. App.tsx 挂载与多币种展示断言
const appSrc = readWeb("src/App.tsx");
const step1Idx = appSrc.indexOf('id="step-1"');
const step2Idx = appSrc.indexOf('id="step-2"');
assert.ok(step1Idx > 0 && step2Idx > step1Idx, "App.tsx 须包含顺序正确的 #step-1 与 #step-2");
const step1Slice = appSrc.slice(step1Idx, step2Idx);
const dataLabPos = step1Slice.indexOf("<DataLabPanel");
const synthPos = step1Slice.indexOf("<SynthDataWizard");
assert.ok(dataLabPos !== -1 && synthPos > dataLabPos, "App.tsx 须在 #step-1 内 <DataLabPanel 后挂载 <SynthDataWizard");
const synthTags = findJsxSelfClosingTags(appSrc, "SynthDataWizard");
assert.equal(synthTags.length, 1, "App.tsx 须恰好挂载 1 处 <SynthDataWizard />");
assert.ok(
  synthTags[0].includes("onPackaged={handleDataOrConfigChanged}") &&
    synthTags[0].includes("onOpenLog={handleOpenLog}") &&
    synthTags[0].includes("onAuthError={handleChildAuthError}") &&
    synthTags[0].includes("tick={detailTick}"),
  "SynthDataWizard 须接线 onPackaged / onOpenLog / onAuthError / tick",
);

const distillCardBody = sliceFunctionBody(appSrc, "function renderDistillCard(");
assert.ok(
  distillCardBody.length < 4000,
  `renderDistillCard 切片过长（${distillCardBody.length}），疑似越界`,
);
assert.equal(
  distillCardBody.includes("renderSpecValidationCard"),
  false,
  "renderDistillCard 切片不得越界包含 renderSpecValidationCard",
);
assert.equal(
  distillCardBody.includes("{distill.spend} {distill.currency}"),
  false,
  "renderDistillCard 不得直接拼接 {distill.spend} {distill.currency}",
);
assert.equal(
  distillCardBody.includes("{distillPlan.totalCost} {distillPlan.currency}"),
  false,
  "renderDistillCard 不得直接拼接 {distillPlan.totalCost} {distillPlan.currency}",
);
assert.ok(
  distillCardBody.includes("formatDistillCost(distill.spend, distill.currency, distill.costsByCurrency)"),
  "renderDistillCard 须用 formatDistillCost 格式化 distill.spend",
);
assert.ok(
  distillCardBody.includes("formatDistillCost(") &&
    distillCardBody.includes("distillPlan.totalCost") &&
    distillCardBody.includes("distillPlan.costsByCurrency"),
  "renderDistillCard 须用 formatDistillCost 格式化 distillPlan.totalCost",
);
const seedGenCardBody = sliceFunctionBody(wizardSrc, "function SeedGenPlanCard(");
assert.ok(
  seedGenCardBody.includes("!isLocalProvider(plan.provider)") &&
    seedGenCardBody.includes("本地免密钥"),
  "SeedGenPlanCard 须放行本地免密钥提供方并展示「本地免密钥」标识",
);
const confirmSeedsBody = sliceFunctionBody(wizardSrc, "async function handleConfirmGenerateSeeds(");
assert.ok(
  confirmSeedsBody.includes("!isLocalProvider(seedGenPlan.provider)"),
  "handleConfirmGenerateSeeds 须放行本地免密钥提供方",
);
const sampleDetailsBody = sliceFunctionBody(wizardSrc, "function SampleCardDetails(");
assert.ok(
  wizardStripped.includes("function formatSampleCost(") &&
    sampleDetailsBody.includes("formatSampleCost(sample.cost, sample.currency") &&
    sampleDetailsBody.includes("formatSampleCost(sample.judgeCost, sample.judgeCurrency") &&
    sampleDetailsBody.includes("未核价") === false &&
    sampleDetailsBody.includes('sample.currency ?? ""') === false &&
    sampleDetailsBody.includes('sample.judgeCurrency ?? ""') === false,
  "SampleCardDetails 须复用 formatSampleCost 展示教师与评委费用，避免未核价回退为 0.00",
);
assert.ok(
  distillCardBody.includes("detectUnpricedWarning(distillPlan)") &&
    distillCardBody.includes("distill.hasUnpriced") &&
    distillCardBody.includes("distill.judgePriceUnverified"),
  "renderDistillCard 须展示 distillPlan 与 distill 状态回退的未核价提示",
);

assert.equal(findJsxSelfClosingTags(appSrc, "ExportDeployPanel").length, 1, "ExportDeployPanel 数量须为 1");
assert.equal(findJsxSelfClosingTags(appSrc, "DevExportCard").length, 2, "DevExportCard 数量须为 2");
assert.equal(findJsxSelfClosingTags(appSrc, "PlaygroundPanel").length, 3, "PlaygroundPanel 数量须为 3");
assert.equal(findJsxSelfClosingTags(appSrc, "DataReports").length, 3, "DataReports 数量须为 3");

// 5. styles.css 非主题块零裸色值 & synth-* 类名覆盖检查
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

const cssSynthClasses = new Set([...cssClean.matchAll(/\.(synth-[a-z0-9-]+)/g)].map((m) => m[1]));
const wizardSynthClasses = new Set(
  [...wizardStripped.matchAll(/\bclassName=(?:"([^"]+)"|\{[^}]*\})/g)]
    .flatMap((m) => (m[1] ?? m[0]).match(/\bsynth-[a-z0-9-]+/g) ?? [])
    .filter((name) => !name.endsWith("-")),
);
assert.ok(wizardSynthClasses.size > 0, "SynthDataWizard.tsx 须使用 synth-* 样式类");
for (const cls of wizardSynthClasses) {
  assert.ok(cssSynthClasses.has(cls), `styles.css 缺少 SynthDataWizard.tsx 引用的类名：.${cls}`);
}

// 6. api.ts 蒸馏空值保留与 8 个新客户端函数导出检查
const apiSrc = readWeb("src/lib/api.ts");
const statusBody = sliceFunctionBody(apiSrc, "function parseDistillStatus(");
const planBody = sliceFunctionBody(apiSrc, "export async function planDistill(");
const tracesBody = sliceFunctionBody(apiSrc, "export async function fetchDistillTraces(");
assert.ok(
  statusBody.includes('spend: readNumber(obj, "spend"),') &&
    !/spend:\s*readNumber\([^)]*\)\s*\?\?\s*0/.test(statusBody),
  "parseDistillStatus 须保留 spend: null",
);
assert.ok(
  planBody.includes('totalCost: readNumber(obj, "total_cost"),') &&
    !/totalCost:\s*readNumber\([^)]*\)\s*\?\?\s*0/.test(planBody),
  "planDistill 须保留 totalCost: null",
);
assert.ok(
  tracesBody.includes('cost: readNumber(row, "cost"),') &&
    !/cost:\s*readNumber\([^)]*\)\s*\?\?\s*0/.test(tracesBody),
  "fetchDistillTraces 须保留 cost: null",
);
for (const fnName of [
  "fetchDistillSeeds",
  "saveDistillSeeds",
  "generateDistillSeeds",
  "fetchDistillReport",
  "fetchDistillSamples",
  "editDistillSample",
  "deleteDistillSample",
  "packageDistillDataset",
]) {
  assert.ok(
    new RegExp(`export\\s+(?:async\\s+)?function\\s+${fnName}\\b`).test(apiSrc),
    `api.ts 须导出 ${fnName}`,
  );
}

console.log(
  `m2a_distill 自检通过：9 个纯函数运行时校验、SynthDataWizard 结构与安全卫生、App.tsx #step-1 接线与多币种展示、${wizardSynthClasses.size} 个 synth-* 样式类与 api.ts 8 个新接口均符合预期`,
);
