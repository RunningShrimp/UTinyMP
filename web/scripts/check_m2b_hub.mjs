// M2-B 双源模型拉取与公开数据集检索预览导入自检：node web/scripts/check_m2b_hub.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  clampProgressPercent,
  formatBytes,
  formatEta,
  formatSpeed,
  hubSourceLabel,
  isLicenseDeniedClient,
  isPullableSource,
  normalizeLicenseClient,
  parseModelPullProgress,
} from "../src/lib/m2b_helpers.ts";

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

function assertComponentHygiene(label, rawSrc, strippedSrc) {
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
  assert.equal(/[✓✗]/.test(rawSrc), false, `${label} 不得包含裸 ✓/✗ 字符`);
  for (const tag of strippedSrc.match(/<a\b[^>]*>/gi) ?? []) {
    if (/\bhref\s*=/.test(tag)) {
      assert.ok(/\bhref=\{\s*`#step-/.test(tag), `${label} 不得包含外链/下载 <a href>：${tag}`);
    }
  }
}

function collectCssClasses(cssClean, prefix) {
  return new Set([...cssClean.matchAll(new RegExp(`\\.(${prefix}-[a-z0-9-]+)`, "g"))].map((m) => m[1]));
}

const NON_CLASS_TOKENS = new Set(["hub-import-modal-title"]);

function collectUsedClasses(strippedSrc, prefix) {
  const re = new RegExp(`\\b${prefix}-[a-z0-9-]+`, "g");
  return new Set(
    (strippedSrc.match(re) ?? []).filter(
      (name) => !name.endsWith("-") && !NON_CLASS_TOKENS.has(name),
    ),
  );
}

// 1. m2b_helpers.ts 零依赖约束
const helpersSrc = readWeb("src/lib/m2b_helpers.ts");
const helpersStripped = scanJs(helpersSrc);
const exportFromRe =
  /(?:^|;)\s*export\s+(?:type\s+)?(?:\*(?:\s+as\s+[A-Za-z_$][\w$]*)?|\{[^}]*\})\s*from\s*["']/m;
assert.equal(/^\s*import\b/m.test(helpersStripped), false, "m2b_helpers.ts 不得包含 import 语句");
assert.equal(/\bimport\s*\(/.test(helpersStripped), false, "m2b_helpers.ts 不得包含动态 import()");
assert.equal(exportFromRe.test(helpersStripped), false, "m2b_helpers.ts 不得包含 export ... from 语句");

// 2. 全部 9 个纯函数运行时断言
// 2.1 formatBytes
assert.equal(formatBytes(null), "-");
assert.equal(formatBytes(-1), "-");
assert.equal(formatBytes(Number.NaN), "-");
assert.equal(formatBytes(0), "0 B");
assert.equal(formatBytes(512), "512 B");
assert.equal(formatBytes(1024), "1.0 KB");
assert.equal(formatBytes(1536), "1.5 KB");
assert.equal(formatBytes(1048576), "1.0 MB");
assert.equal(formatBytes(1073741824), "1.0 GB");

// 2.2 formatSpeed
assert.equal(formatSpeed(null), "-");
assert.equal(formatSpeed(0), "-");
assert.equal(formatSpeed(-1), "-");
assert.equal(formatSpeed(2048), "2.0 KB/s");

// 2.3 formatEta
assert.equal(formatEta(null), "-");
assert.equal(formatEta(-5), "-");
assert.equal(formatEta(Number.POSITIVE_INFINITY), "-");
assert.equal(formatEta(0), "0 秒");
assert.equal(formatEta(45), "45 秒");
assert.equal(formatEta(59.6), "1 分");
assert.equal(formatEta(125), "2 分 5 秒");
assert.equal(formatEta(3599.6), "1 小时 0 分");
assert.equal(formatEta(3660), "1 小时 1 分");

// 2.4 clampProgressPercent
assert.equal(clampProgressPercent(null), 0);
assert.equal(clampProgressPercent(Number.NaN), 0);
assert.equal(clampProgressPercent(-5), 0);
assert.equal(clampProgressPercent(0), 0);
assert.equal(clampProgressPercent(42.36), 42.4);
assert.equal(clampProgressPercent(100), 100);
assert.equal(clampProgressPercent(140), 100);

// 2.5 parseModelPullProgress
assert.deepEqual(
  parseModelPullProgress("model.pull.progress", {
    model_id: "Qwen/Qwen2.5-0.5B-Instruct",
    source: "modelscope",
    bytes_done: 512,
    bytes_total: 1024,
    percent: 50,
    speed_bps: 256,
    eta_s: 2,
    files_done: 1,
    files_total: 4,
    current_file: "model.safetensors",
  }),
  {
    modelId: "Qwen/Qwen2.5-0.5B-Instruct",
    source: "modelscope",
    bytesDone: 512,
    bytesTotal: 1024,
    percent: 50,
    speedBps: 256,
    etaS: 2,
    filesDone: 1,
    filesTotal: 4,
    currentFile: "model.safetensors",
  },
);
assert.equal(parseModelPullProgress("job.log", { bytes_done: 1 }), null);
assert.equal(parseModelPullProgress("model.pull.progress", null), null);
assert.equal(parseModelPullProgress("model.pull.progress", []), null);
assert.deepEqual(
  parseModelPullProgress("model.pull.progress", {
    model_id: 123,
    source: true,
    bytes_done: true,
    bytes_total: false,
    percent: Number.NaN,
    speed_bps: Number.POSITIVE_INFINITY,
    eta_s: Number.NEGATIVE_INFINITY,
    files_done: "1",
    files_total: null,
    current_file: false,
  }),
  {
    modelId: null,
    source: null,
    bytesDone: null,
    bytesTotal: null,
    percent: null,
    speedBps: null,
    etaS: null,
    filesDone: null,
    filesTotal: null,
    currentFile: null,
  },
);

// 2.6 normalizeLicenseClient & isLicenseDeniedClient
assert.deepEqual(normalizeLicenseClient(""), ["unknown"]);
assert.deepEqual(normalizeLicenseClient(null), ["unknown"]);
assert.deepEqual(normalizeLicenseClient(undefined), ["unknown"]);
assert.deepEqual(normalizeLicenseClient([]), ["unknown"]);
assert.equal(isLicenseDeniedClient("mit"), false);
assert.equal(isLicenseDeniedClient("apache-2.0"), false);
assert.equal(isLicenseDeniedClient("unknown"), false);
assert.deepEqual(normalizeLicenseClient("MIT, Apache-2.0; BSD-3-Clause/CC0-1.0+WTFPL|OPL-1.0"), [
  "mit",
  "apache-2.0",
  "bsd-3-clause",
  "cc0-1.0",
  "wtfpl",
  "opl-1.0",
]);
assert.equal(isLicenseDeniedClient("(MIT and CC-BY-NC-4)"), true);
assert.equal(isLicenseDeniedClient("Apache-2.0 or GNU GPLv3+"), true);
assert.equal(isLicenseDeniedClient("agpl-3.0-only"), true);
assert.equal(isLicenseDeniedClient("lgpl-3.0-or-later"), true);
assert.equal(isLicenseDeniedClient("gpl3"), true);
assert.equal(isLicenseDeniedClient("cc-by-nc-sa-4"), true);
assert.equal(isLicenseDeniedClient("cc-by-nc-nd-2"), true);
assert.equal(isLicenseDeniedClient("license: noncommercial"), true);
assert.equal(isLicenseDeniedClient("researchonly"), true);
assert.equal(isLicenseDeniedClient(["mit", "cc-by-nc-4.0"]), true);
assert.equal(isLicenseDeniedClient(new Set(["apache-2.0", "proprietary"])), true);

// 2.7 hubSourceLabel
assert.equal(hubSourceLabel("modelscope"), "ModelScope（魔搭）");
assert.equal(hubSourceLabel("hf"), "HuggingFace");
assert.equal(hubSourceLabel("local"), "本地路径");
assert.equal(hubSourceLabel("http"), "HTTP 链接");
assert.equal(hubSourceLabel("opendatalab"), "OpenDataLab");
assert.equal(hubSourceLabel("kaggle"), "Kaggle");
assert.equal(hubSourceLabel("custom-hub"), "custom-hub");
assert.equal(hubSourceLabel(""), "未知来源");
for (const protoKey of ["__proto__", "toString", "constructor", "hasOwnProperty"]) {
  assert.equal(hubSourceLabel(protoKey), protoKey, `hubSourceLabel 不得命中原型属性：${protoKey}`);
}

// 2.8 isPullableSource
assert.equal(isPullableSource("modelscope"), true);
assert.equal(isPullableSource("hf"), true);
for (const src of ["local", "http", "opendatalab", "kaggle", ""]) {
  assert.equal(isPullableSource(src), false, `isPullableSource(${src}) 须为 false`);
}

// 3. ModelPullCard.tsx & PublicDatasetPanel.tsx 安全卫生与锚点断言
const pullSrc = readWeb("src/components/ModelPullCard.tsx");
const pullStripped = scanJs(pullSrc);
assertComponentHygiene("ModelPullCard.tsx", pullSrc, pullStripped);
for (const anchor of [
  "streamJobEvents",
  "stopJob",
  "shouldResetIdempotencyKey",
  "busyRef",
  "stoppingRef",
  "exit_code",
  "error_ref",
  "parseModelPullProgress",
  "local",
]) {
  assert.ok(pullStripped.includes(anchor), `ModelPullCard.tsx 缺少关键锚点：${anchor}`);
}
assert.ok(
  helpersStripped.includes("model.pull.progress"),
  "m2b_helpers.ts 缺少关键事件名常量：model.pull.progress",
);

const hubSrc = readWeb("src/components/PublicDatasetPanel.tsx");
const hubStripped = scanJs(hubSrc);
assertComponentHygiene("PublicDatasetPanel.tsx", hubSrc, hubStripped);
for (const anchor of [
  "fetchDatasetHubAdapters",
  "searchDatasets",
  "previewDatasetHub",
  "importDatasetHub",
  "isLicenseDeniedClient",
  "规划中 / 未接入",
  'role="dialog"',
  'aria-modal="true"',
  "confirm: true",
  "busyRef",
  "onDataChanged",
  "onAuthError",
  "excluded_deny",
  "warnings",
  "rebuilt",
  "leakage",
  "rebuild_error",
  "shouldResetIdempotencyKey",
  "hasOwnProperty.call",
]) {
  assert.ok(hubStripped.includes(anchor), `PublicDatasetPanel.tsx 缺少关键锚点：${anchor}`);
}

// 4. styles.css 非主题块零裸色值 & pull-*/hub-* 类名 100% 覆盖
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

const cssPullClasses = collectCssClasses(cssClean, "pull");
const usedPullClasses = collectUsedClasses(pullStripped, "pull");
assert.ok(usedPullClasses.size > 0, "ModelPullCard.tsx 须使用 pull-* 样式类");
for (const cls of usedPullClasses) {
  assert.ok(cssPullClasses.has(cls), `styles.css 缺少 ModelPullCard.tsx 引用的类名：.${cls}`);
}

const cssHubClasses = collectCssClasses(cssClean, "hub");
const usedHubClasses = collectUsedClasses(hubStripped, "hub");
assert.ok(usedHubClasses.size > 0, "PublicDatasetPanel.tsx 须使用 hub-* 样式类");
for (const cls of usedHubClasses) {
  assert.ok(cssHubClasses.has(cls), `styles.css 缺少 PublicDatasetPanel.tsx 引用的类名：.${cls}`);
}

// 5. App.tsx & ModelConfigPanel.tsx 接线检查
const appSrc = readWeb("src/App.tsx");
const step1Idx = appSrc.indexOf('id="step-1"');
const step2Idx = appSrc.indexOf('id="step-2"');
const step3Idx = appSrc.indexOf('id="step-3"');
const devBranchIdx = appSrc.indexOf("{/* 选型推荐（11a + UX-05）");
assert.ok(step1Idx > 0 && step2Idx > step1Idx && step3Idx > step2Idx && devBranchIdx > step3Idx);

const step1Slice = appSrc.slice(step1Idx, step2Idx);
const dataLabPos = step1Slice.indexOf("<DataLabPanel");
const synthPos = step1Slice.indexOf("<SynthDataWizard");
const publicHubPos = step1Slice.indexOf("<PublicDatasetPanel");
assert.ok(
  dataLabPos !== -1 && synthPos > dataLabPos && publicHubPos > synthPos,
  "App.tsx #step-1 须按顺序挂载 <DataLabPanel < <SynthDataWizard < <PublicDatasetPanel",
);

assert.equal(findJsxSelfClosingTags(appSrc, "ExportDeployPanel").length, 1, "ExportDeployPanel 数量须为 1");
assert.equal(findJsxSelfClosingTags(appSrc, "DevExportCard").length, 2, "DevExportCard 数量须为 2");
assert.equal(findJsxSelfClosingTags(appSrc, "PlaygroundPanel").length, 3, "PlaygroundPanel 数量须为 3");
assert.equal(findJsxSelfClosingTags(appSrc, "DataReports").length, 3, "DataReports 数量须为 3");
assert.equal(findJsxSelfClosingTags(appSrc, "SynthDataWizard").length, 1, "SynthDataWizard 数量须为 1");

const hubTags = findJsxSelfClosingTags(appSrc, "PublicDatasetPanel");
assert.equal(hubTags.length, 1, "App.tsx 须恰好挂载 1 处 <PublicDatasetPanel />");
assert.ok(
  hubTags[0].includes("onDataChanged={handleDataOrConfigChanged}") &&
    hubTags[0].includes("onAuthError={handleChildAuthError}"),
  "PublicDatasetPanel 须接线 onDataChanged={handleDataOrConfigChanged} 与 onAuthError={handleChildAuthError}",
);

const modelConfigSrc = readWeb("src/components/ModelConfigPanel.tsx");
assert.ok(
  /type\s+ModelConfigPanelProps[\s\S]*?onOpenLog\?:/.test(modelConfigSrc),
  "ModelConfigPanelProps 须声明 onOpenLog?:",
);
const step2Slice = appSrc.slice(step2Idx, step3Idx);
const devSlice = appSrc.slice(devBranchIdx, appSrc.indexOf("<ProjectCodePage", devBranchIdx));
const simpleModelCfgTags = findJsxSelfClosingTags(step2Slice, "ModelConfigPanel");
const devModelCfgTags = findJsxSelfClosingTags(devSlice, "ModelConfigPanel");
assert.equal(simpleModelCfgTags.length, 1, "简洁模式 #step-2 须恰好挂载 1 处 <ModelConfigPanel />");
assert.equal(devModelCfgTags.length, 1, "开发者模式须恰好挂载 1 处 <ModelConfigPanel />");
assert.ok(
  simpleModelCfgTags[0].includes("onOpenLog={handleOpenLog}"),
  "简洁模式 #step-2 <ModelConfigPanel /> 须接线 onOpenLog={handleOpenLog}",
);
assert.ok(
  devModelCfgTags[0].includes("onOpenLog={handleOpenLog}"),
  "开发者模式 <ModelConfigPanel /> 须接线 onOpenLog={handleOpenLog}",
);
assert.equal(devSlice.includes("<details"), false, "开发者模式 devSlice 不得包含 <details");

// 6. api.ts 6 个新函数导出检查
const apiSrc = readWeb("src/lib/api.ts");
for (const fnName of [
  "fetchModelCache",
  "startModelPull",
  "fetchDatasetHubAdapters",
  "searchDatasets",
  "previewDatasetHub",
  "importDatasetHub",
]) {
  assert.ok(
    new RegExp(`export\\s+(?:async\\s+)?function\\s+${fnName}\\b`).test(apiSrc),
    `api.ts 须导出 ${fnName}`,
  );
}

console.log(
  `m2b_hub 自检通过：9 个纯函数运行时校验、ModelPullCard 与 PublicDatasetPanel 安全卫生、` +
    `${usedPullClasses.size} 个 pull-* 与 ${usedHubClasses.size} 个 hub-* 样式类、` +
    `App.tsx/ModelConfigPanel 接线与 api.ts 6 个新接口均符合预期`,
);
