// M1-E 评测对比、盲测遮罩、模型导出与骨架验收自检：node web/scripts/check_m1e_eval_export.mjs
import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  exportFormatLabel,
  formatBytes,
  formatJudgeScore,
  isArchiveAllowedHint,
  metricDirectionMeta,
  parseBlindVoteExport,
  quantOptionHint,
  sanitizeLocalCliArg,
  shuffleBlindOrder,
  templateFamilyBadge,
  verifyCheckLabel,
} from "../src/lib/m1e_helpers.ts";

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

function findJsxSelfClosingTags(source, tagName) {
  const re = new RegExp(`<${tagName}\\b[\\s\\S]*?/>`, "g");
  return [...source.matchAll(re)].map((match) => match[0]);
}

// 1. m1e_helpers.ts 零依赖与 Node 22 可擦除 TS 约束
const helpersSrc = readWeb("src/lib/m1e_helpers.ts");
assert.equal(/^\s*import\b/m.test(helpersSrc), false, "m1e_helpers.ts 不得包含 import 语句");
assert.equal(/\bimport\s*\(/.test(helpersSrc), false, "m1e_helpers.ts 不得包含动态 import()");
assert.equal(
  /^\s*export\b[\s\S]*?\bfrom\s*["']/m.test(helpersSrc),
  false,
  "m1e_helpers.ts 不得包含 export ... from 语句",
);

// 2. 全部 11 个纯函数运行时断言
assert.equal(metricDirectionMeta("loss").direction, "lower");
assert.equal(metricDirectionMeta("PPL").direction, "lower");
assert.equal(metricDirectionMeta("eval_loss").direction, "lower");
assert.equal(metricDirectionMeta("train_loss").direction, "lower");
assert.equal(metricDirectionMeta("char_f1").direction, "higher");
assert.equal(metricDirectionMeta("custom_metric").direction, "neutral");

assert.equal(formatJudgeScore(4), "4.0");
assert.equal(formatJudgeScore(4.5), "4.5");
assert.equal(formatJudgeScore(4.25), "4.25");
assert.equal(formatJudgeScore(null), "—");
assert.equal(formatJudgeScore(undefined), "—");
assert.equal(formatJudgeScore(Number.NaN), "—");
assert.equal(formatJudgeScore(Number.POSITIVE_INFINITY), "—");

for (const seed of ["abc", "session-42", "12345"]) {
  const seq = [];
  for (let turnIndex = 0; turnIndex <= 15; turnIndex += 1) {
    const first = shuffleBlindOrder(seed, turnIndex);
    const second = shuffleBlindOrder(seed, turnIndex);
    assert.deepEqual(first, second, `shuffleBlindOrder(${seed}, ${turnIndex}) 须确定性一致`);
    assert.equal(first.order.length, 2);
    assert.equal(first.swapped, first.order[0] === "finetuned");
    assert.notEqual(first.order[0], first.order[1]);
    seq.push(first.swapped);
  }
  const hasTrue = seq.includes(true);
  const hasFalse = seq.includes(false);
  assert.ok(hasTrue && hasFalse, `seed=${seed} 在 0..15 轮内应同时出现正序与换序`);
  const strictlyAlternating = seq.every((val, idx) => idx === 0 || val !== seq[idx - 1]);
  assert.equal(strictlyAlternating, false, `seed=${seed} 的盲测顺序不得严格交替`);
}

const blindExport = parseBlindVoteExport([
  {
    turn_index: 0,
    prompt: "问题一",
    base_answer: "基座回答",
    finetuned_answer: "微调回答",
    order: ["finetuned", "base"],
    vote: "finetuned",
    revealed: true,
    note: "  更准确  ",
  },
  {
    turn_index: 1,
    prompt: "问题二",
    base_answer: "B1",
    finetuned_answer: "F1",
    order: ["base", "finetuned"],
    vote: "tie",
  },
  {
    turn_index: 2,
    prompt: "问题三",
    order: ["base", "finetuned"],
    vote: "both_bad",
  },
  {
    turn_index: 3,
    prompt: "问题四",
    order: ["base", "finetuned"],
    vote: null,
  },
]);
assert.equal(blindExport.version, 1);
assert.deepEqual(blindExport.summary, {
  total_turns: 4,
  voted_turns: 3,
  base_wins: 0,
  finetuned_wins: 1,
  ties: 1,
  both_bad: 1,
  unvoted: 1,
  revealed_winner: "finetuned",
});
assert.equal(blindExport.turns[0].swapped, true);
assert.equal(blindExport.turns[0].note, "更准确");
assert.equal(blindExport.turns[1].revealed, true);
assert.equal(blindExport.turns[2].base_answer, "");
assert.equal("note" in blindExport.turns[1], false);
assert.equal(parseBlindVoteExport([]).summary.revealed_winner, "none");
assert.equal(
  parseBlindVoteExport([
    { turn_index: 0, prompt: "p1", order: ["base", "finetuned"], vote: "base" },
    { turn_index: 1, prompt: "p2", order: ["base", "finetuned"], vote: "finetuned" },
  ]).summary.revealed_winner,
  "tie",
);

assert.ok(exportFormatLabel("merged").includes("合并"));
assert.ok(exportFormatLabel("gguf").toUpperCase().includes("GGUF"));
assert.ok(exportFormatLabel("ollama").includes("Ollama"));
assert.equal(exportFormatLabel("unknown_fmt"), "unknown_fmt");

assert.ok(quantOptionHint("q4_k_m").includes("自动清理"), "q4_k_m 应提示自动清理中间 f16 文件");
assert.ok(quantOptionHint("q8_0").includes("自动清理"), "q8_0 应提示自动清理中间 f16 文件");
assert.ok(
  quantOptionHint("f16").includes("保留") && quantOptionHint("f16").includes("不会触发"),
  "f16 应提示保留完整 f16 文件且不触发自动清理",
);

for (const [family, expected] of [
  ["qwen", "Qwen"],
  ["deepseek", "DeepSeek"],
  ["deepseekr1", "DeepSeek-R1"],
  ["llama3", "Llama 3"],
  ["gemma", "Gemma"],
  ["glm4", "GLM-4"],
]) {
  const badge = templateFamilyBadge(family, null);
  assert.equal(badge.family, family);
  assert.ok(badge.label.includes(expected), `${family} 徽标文案应包含 ${expected}`);
  assert.equal(badge.isFallback, false);
  assert.equal(badge.warning, null);
}
const fallbackBadge = templateFamilyBadge("unknown_arch", " 未识别架构，回退默认模板 ");
assert.equal(fallbackBadge.isFallback, true);
assert.equal(fallbackBadge.warning, "未识别架构，回退默认模板");

assert.equal(formatBytes(0), "0 B");
assert.equal(formatBytes(1024), "1.0 KB");
assert.equal(formatBytes(2.5 * 1024 * 1024), "2.5 MB");
assert.equal(formatBytes(1.25 * 1024 * 1024 * 1024), "1.25 GB");
assert.equal(formatBytes(-1), "—");
assert.equal(formatBytes(Number.NaN), "—");
assert.equal(formatBytes(Number.POSITIVE_INFINITY), "—");

assert.equal(sanitizeLocalCliArg("simple"), "'simple'");
assert.equal(sanitizeLocalCliArg("it's ok"), "'it'\\''s ok'");
assert.equal(sanitizeLocalCliArg("a\0b'c"), "'ab'\\''c'");

for (const gate of ["SPEC", "G1", "G2", "G3", "G4", "G5", "G6"]) {
  assert.ok(verifyCheckLabel(gate).includes(gate === "SPEC" ? "Spec" : gate), `缺少 ${gate} 标签`);
}
assert.equal(verifyCheckLabel("g3"), verifyCheckLabel("G3"));

for (const excluded of [
  ".env",
  ".env.local",
  "foo.pem",
  "bar.key",
  "secrets.json",
  "distill/cache/a.json",
  "datasets/train.jsonl",
  "../outside.txt",
]) {
  assert.equal(isArchiveAllowedHint(excluded).allowed, false, `骨架 ZIP 应排除：${excluded}`);
}
for (const allowed of ["docs/datasets", "src/main.py", "README.md"]) {
  assert.equal(isArchiveAllowedHint(allowed).allowed, true, `骨架 ZIP 应允许：${allowed}`);
}

// 3. 结构与接线断言
const appSrc = readWeb("src/App.tsx");
const conflictIdx = appSrc.indexOf("function renderTrainConflictBanner()");
const exportFnIdx = appSrc.indexOf("function renderExportStepCard(projectName: string, simpleMode: boolean)");
assert.ok(conflictIdx !== -1 && exportFnIdx > conflictIdx, "App.tsx 须在 renderTrainConflictBanner 后保留 renderExportStepCard 签名");
const exportFnSlice = appSrc.slice(exportFnIdx, appSrc.indexOf("function renderEmptyState()", exportFnIdx));
assert.ok(exportFnSlice.includes("<ExportDeployPanel"), "renderExportStepCard 须挂载 ExportDeployPanel");

const exportTags = findJsxSelfClosingTags(appSrc, "ExportDeployPanel");
assert.equal(exportTags.length, 1, "App.tsx 须恰好挂载 1 处 <ExportDeployPanel />");
assert.ok(
  exportTags[0].includes("onExportJobStarted={handleExportJobStarted}") &&
    exportTags[0].includes("onOpenLog={handleOpenLog}") &&
    exportTags[0].includes("onAuthError={handleChildAuthError}"),
  "ExportDeployPanel 须接线 onExportJobStarted / onOpenLog / onAuthError",
);

const devExportTags = findJsxSelfClosingTags(appSrc, "DevExportCard");
assert.equal(devExportTags.length, 2, "App.tsx 须在简洁 dev-tools 与开发者模式恰好挂载 2 处 <DevExportCard />");
for (const tag of devExportTags) {
  assert.ok(
    tag.includes("onAuthError={handleChildAuthError}"),
    "每个 DevExportCard 实例须接线 onAuthError={handleChildAuthError}",
  );
}
const step5Idx = appSrc.indexOf('id="step-5"');
assert.ok(step5Idx >= 0, 'App.tsx 须包含 id="step-5" 区块');
// App.tsx 中 <details> 为多行 JSX，标签名与 className 之间包含换行与缩进。
const devToolsMatch = /<details\s+className="card dev-tools"/.exec(appSrc.slice(step5Idx));
assert.ok(devToolsMatch !== null, 'App.tsx step-5 后须包含 <details className="card dev-tools"> 折叠区');
const devToolsStart = step5Idx + devToolsMatch.index;
const devToolsEnd = appSrc.indexOf("</details>", devToolsStart);
assert.ok(devToolsEnd > devToolsStart, "App.tsx step-5 后 dev-tools <details> 须闭合");
const devToolsSlice = appSrc.slice(devToolsStart, devToolsEnd);
const devModeStart = appSrc.indexOf("showInlineSlug ?");
const devExportInDevMode = appSrc.indexOf("<DevExportCard", devModeStart);
assert.ok(
  devToolsSlice.includes("<DevExportCard"),
  "简洁模式 dev-tools <details> 内须挂载 DevExportCard",
);
assert.ok(
  devModeStart !== -1 && devToolsEnd < devModeStart && devExportInDevMode > devModeStart,
  "开发者模式内须挂载 DevExportCard",
);

const playgroundTags = findJsxSelfClosingTags(appSrc, "PlaygroundPanel");
assert.equal(playgroundTags.length, 3, "App.tsx 须保留全部 3 处 <PlaygroundPanel /> 挂载");
for (const tag of playgroundTags) {
  assert.ok(
    tag.includes("onOpenLog={handleOpenLog}") && tag.includes("onAuthError={handleChildAuthError}"),
    "每个 PlaygroundPanel 实例须接线 onOpenLog={handleOpenLog} 与 onAuthError={handleChildAuthError}",
  );
}

const dataReportsTags = findJsxSelfClosingTags(appSrc, "DataReports");
assert.equal(dataReportsTags.length, 3, "App.tsx 须保留全部 3 处 <DataReports /> 挂载");
for (const tag of dataReportsTags) {
  assert.ok(
    tag.includes("onAuthError={handleChildAuthError}"),
    "每个 DataReports 实例须接线 onAuthError={handleChildAuthError}",
  );
}

const dataReportsSrc = readWeb("src/components/DataReports.tsx");
assert.ok(dataReportsSrc.includes("<EvalComparePanel"), "DataReports.tsx 须挂载 EvalComparePanel");
assert.ok(dataReportsSrc.includes("请先在第 1 步完成「构建数据」"), "DataReports.tsx 须保留第 1 步构建数据提示");

const turnViewSrc = readWeb("src/components/PlaygroundTurnView.tsx");
assert.ok(
  turnViewSrc.includes("const maskStreaming = blindHidden && turn.streaming;") &&
    turnViewSrc.includes("maskStreaming ? (") &&
    turnViewSrc.includes("生成中…"),
  "PlaygroundTurnView.tsx 须在 blindHidden && turn.streaming 时以对称「生成中…」遮罩流式内容",
);

const llamaModalSrc = readWeb("src/components/LlamaCppConfirmModal.tsx");
assert.ok(
  llamaModalSrc.includes("!status.download_available") &&
    llamaModalSrc.includes("FTFLOW_LLAMA_CPP_DIR") &&
    /disabled=\{!status\.download_available\s*\|\|\s*!confirmed\s*\|\|\s*busy\}/.test(llamaModalSrc),
  "LlamaCppConfirmModal.tsx 须在 !status.download_available 时禁用在线安装并展示 FTFLOW_LLAMA_CPP_DIR 指引",
);

const exportPanelSrc = readWeb("src/components/ExportDeployPanel.tsx");
assert.ok(
  /\.toLowerCase\(\)\s*!==\s*["']cmd\.json["']/.test(exportPanelSrc) &&
    exportPanelSrc.includes("downloadExportFile("),
  "ExportDeployPanel.tsx 须大小写不敏感过滤 cmd.json 并使用 downloadExportFile",
);
assert.ok(
  exportPanelSrc.includes("disabled={starting || previewing}") &&
    exportPanelSrc.includes("previewing={previewing}") &&
    exportPanelSrc.includes("if (starting || previewing || !preview) return;"),
  "ExportDeployPanel.tsx 须在 previewing 期间禁用并拦截开始后台导出",
);
const startExportIdx = exportPanelSrc.indexOf("async function handleStartExport()");
assert.ok(startExportIdx !== -1, "ExportDeployPanel.tsx 须定义 handleStartExport");
const nextHandlerMatch = exportPanelSrc
  .slice(startExportIdx + 1)
  .search(/\n  (?:async )?function\s+/);
const startExportBody =
  nextHandlerMatch === -1
    ? exportPanelSrc.slice(startExportIdx)
    : exportPanelSrc.slice(startExportIdx, startExportIdx + 1 + nextHandlerMatch);
assert.ok(
  /const result = await startModelExport\([\s\S]*?clearPreview\(\);/.test(startExportBody),
  "ExportDeployPanel.tsx 启动导出后须调用 clearPreview() 防止旧预检竞态回填",
);

const doctorPanelSrc = readWeb("src/components/DoctorPanel.tsx");
for (const id of [
  "tool_uv",
  "tool_git",
  "container_runtime",
  "remote_ssh",
  "remote_gpu",
  "remote_agent",
]) {
  assert.ok(
    new RegExp(`\\b${id}\\s*:\\s*"[^"]+"`).test(doctorPanelSrc),
    `DoctorPanel.tsx CHECK_LABELS 须定义 ${id} 中文标签`,
  );
}

const projectCodeSrc = readWeb("src/components/ProjectCodePage.tsx");
assert.ok(
  projectCodeSrc.includes("读取工程配置失败") &&
    projectCodeSrc.includes("Spec 校验不过，无法展示配置。"),
  "ProjectCodePage.tsx 须区分读取工程配置失败与 Spec 校验不过两种状态",
);
assert.ok(
  exportPanelSrc.includes('item.format === "ollama"') &&
    exportPanelSrc.includes('base.toLowerCase() === "modelfile"') &&
    exportPanelSrc.includes("guides.ollama ? (") &&
    !exportPanelSrc.includes('item.format === "ollama" || item.format === "gguf"'),
  "ExportDeployPanel.tsx 须仅在 ollama 格式、已有 ollama_command 或含 Modelfile 时展示 ollama create 命令",
);

const evalCompareSrc = readWeb("src/components/EvalComparePanel.tsx");
const playgroundSrc = readWeb("src/components/PlaygroundPanel.tsx");
for (const [panelName, src] of [
  ["EvalComparePanel.tsx", evalCompareSrc],
  ["PlaygroundPanel.tsx", playgroundSrc],
  ["ExportDeployPanel.tsx", exportPanelSrc],
]) {
  assert.ok(
    src.includes("<option key={item.path} value={item.path}>") &&
      !src.includes('value={item.name}'),
    `${panelName} 的适配器下拉选项须使用 value={item.path}（不得使用 value={item.name}）`,
  );
  assert.equal(
    /adapters\[0\]\?\.name\b/.test(src),
    false,
    `${panelName} 不得以 adapters[0]?.name 作为 selectedAdapter 回退值`,
  );
}
assert.ok(
  evalCompareSrc.includes("const ready = plan.configured && plan.sample_count > 0;") &&
    !/const ready\s*=.*has_api_key/.test(evalCompareSrc) &&
    evalCompareSrc.includes("!plan.has_api_key ?"),
  "EvalComparePanel.tsx 不得以 plan.has_api_key 阻塞无密钥本地裁判服务",
);
const preflightIdx = evalCompareSrc.indexOf("if (cause.code === EXIT_CODE_PREFLIGHT)");
const status422Idx = evalCompareSrc.indexOf("if (cause.status === 422)");
assert.ok(
  preflightIdx !== -1 &&
    status422Idx > preflightIdx &&
    evalCompareSrc.includes("可留空 API Key") &&
    !evalCompareSrc.includes("及有效 API Key"),
  "EvalComparePanel.tsx 须拆分 EXIT_CODE_PREFLIGHT 与通用 422 并提示可留空 API Key",
);

const devExportSrc = readWeb("src/components/DevExportCard.tsx");
assert.ok(
  devExportSrc.includes("downloadProjectArchive(") && devExportSrc.includes("verifyProject("),
  "DevExportCard.tsx 须使用 downloadProjectArchive 与 verifyProject",
);
assert.ok(
  devExportSrc.includes("ftflow model export ") &&
    !devExportSrc.includes("ftflow export ${safeName} --format"),
  "DevExportCard.tsx 须展示 ftflow model export 子命令",
);

// 4. 全量 web/src/**/*.tsx 静态卫生扫描
const anyAnnotationRe =
  /:\s*any\b|\bas\s+any\b|<\s*any\s*>|\bany\s*\[\s*\]|\bArray\s*<\s*any\s*>|\bPromise\s*<\s*any\s*>|\bSet\s*<\s*any\s*>|\b(?:Map|Record)\s*<[^,>]+,\s*any\s*>/;
const tsxFiles = walkFiles(path.join(WEB_DIR, "src")).filter((file) => file.endsWith(".tsx"));
for (const file of tsxFiles) {
  const rel = path.relative(WEB_DIR, file);
  const content = readFileSync(file, "utf8");
  const stripped = stripJsComments(content);

  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(content), false, `${rel} 不得包含 #hex 字面量`);
  assert.equal(/rgba?\(/.test(content), false, `${rel} 不得包含 rgb()/rgba() 字面量`);
  assert.equal(anyAnnotationRe.test(stripped), false, `${rel} 不得包含 TS any 注解`);
  assert.equal(stripped.includes("dangerouslySetInnerHTML"), false, `${rel} 不得使用 dangerouslySetInnerHTML`);
  assert.equal(/\bnew\s+EventSource\b/.test(stripped), false, `${rel} 不得直接使用 new EventSource`);

  const anchorTags = stripped.match(/<a\b[^>]*>/gi) ?? [];
  for (const tag of anchorTags) {
    if (/\bhref\s*=/.test(tag)) {
      assert.ok(
        /\bhref=\{\s*`#step-/.test(tag),
        `${rel} 不得包含下载/外链 <a href>（仅允许 #step- 页内锚点）：${tag}`,
      );
    }
  }

  if (path.basename(file) !== "ProjectCodePage.tsx") {
    assert.equal(
      /\b(confirm|alert|prompt)\s*\(/.test(stripped),
      false,
      `${rel} 不得调用原生 confirm/alert/prompt（含 window.*）`,
    );
  }
}

// 5. styles.css 非主题块零裸色值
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
    const colorHit = body.match(/#[0-9a-fA-F]{3,8}\b|rgba?\(/);
    assert.equal(
      colorHit,
      null,
      `styles.css 非主题块 (${selector.trim().replace(/\s+/g, " ")}) 不得包含裸色值：${colorHit?.[0]}`,
    );
  }
  pos = end;
}

console.log(
  "m1e_eval_export 自检通过：11 个纯函数、盲测流式遮罩、导出过滤、App.tsx 双模式接线、TSX 安全卫生与 CSS 主题令牌均符合预期",
);
