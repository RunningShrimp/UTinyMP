// M3-B 动态运行方案卡片、m3b_helpers 纯函数、api.ts 契约与主题令牌样式自检：node web/scripts/check_m3b_runtime.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  formatCudaWheelSummary,
  formatExecutionModeBadge,
  formatPlanReasons,
  planBadgeTone,
  shouldShowBootstrapNotice,
} from "../src/lib/m3b_helpers.ts";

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

function sliceBalancedBlock(source, openBraceIdx) {
  let depth = 0;
  for (let i = openBraceIdx; i < source.length; i += 1) {
    if (source[i] === "{") depth += 1;
    else if (source[i] === "}") {
      depth -= 1;
      if (depth === 0) return source.slice(openBraceIdx, i + 1);
    }
  }
  return null;
}

function extractFunctionBody(source, fnName, label = "TargetsPanel.tsx") {
  const start = source.indexOf(`function ${fnName}(`);
  assert.ok(start !== -1, `${label} 缺少函数：${fnName}`);
  const parenOpen = source.indexOf("(", start);
  let parenDepth = 0;
  let parenClose = -1;
  for (let i = parenOpen; i < source.length; i += 1) {
    if (source[i] === "(") parenDepth += 1;
    else if (source[i] === ")") {
      parenDepth -= 1;
      if (parenDepth === 0) {
        parenClose = i;
        break;
      }
    }
  }
  assert.ok(parenClose !== -1, `未找到 ${fnName} 参数闭合括号`);
  const openBrace = source.indexOf("{", parenClose);
  const body = openBrace === -1 ? null : sliceBalancedBlock(source, openBrace);
  assert.ok(body !== null, `未找到 ${fnName} 函数体`);
  return body;
}

function assertPanelHygiene(label, rawSrc, strippedSrc) {
  const anyAnnotationRe =
    /:\s*any\b|\bas\s+any\b|<\s*any\s*>|\bany\s*\[\s*\]|\bArray\s*<\s*any\s*>|\bPromise\s*<\s*any\s*>|\bSet\s*<\s*any\s*>|\b(?:Map|Record)\s*<[^,>]+,\s*any\s*>/;
  const windowDialogRe = /\b(?:window|globalThis)\??\.(?:confirm|alert|prompt)\b/;
  const bareDialogCallRe = /(?<![\w$.])(?:confirm|alert|prompt)\s*\(/;
  const rawColorRe = /#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(/;

  assert.equal(rawColorRe.test(rawSrc), false, `${label} 不得包含裸色值（含注释）`);
  assert.equal(anyAnnotationRe.test(strippedSrc), false, `${label} 不得包含 TS any 注解`);
  assert.equal(strippedSrc.includes("dangerouslySetInnerHTML"), false, `${label} 不得使用 dangerouslySetInnerHTML`);
  assert.equal(/\bnew\s+EventSource\b/.test(strippedSrc), false, `${label} 不得直接使用 new EventSource`);
  assert.equal(windowDialogRe.test(strippedSrc), false, `${label} 不得调用 window/globalThis confirm/alert/prompt`);
  assert.equal(bareDialogCallRe.test(strippedSrc), false, `${label} 不得调用原生 confirm/alert/prompt`);
  assert.equal(/[✓✗]/.test(rawSrc), false, `${label} 不得包含裸字符勾叉符号`);
  assert.equal(/<a\b[^>]*\bhref\s*=/i.test(strippedSrc), false, `${label} 不得包含 <a href>`);
  assert.equal(/\b(?:localStorage|sessionStorage)\b/.test(strippedSrc), false, `${label} 不得访问 Web Storage`);
}

function collectUsedClasses(strippedSrc, prefix) {
  const re = new RegExp(`\\b${prefix}-[a-z0-9-]+`, "g");
  return new Set((strippedSrc.match(re) ?? []).filter((name) => !name.endsWith("-")));
}

function collectCssClasses(cssClean, prefix) {
  return new Set([...cssClean.matchAll(new RegExp(`\\.(${prefix}-[a-z0-9-]+)`, "g"))].map((m) => m[1]));
}

// 1. 纯 helper 运行时断言（m3b_helpers.ts 全部 5 个导出函数）
assert.equal(formatExecutionModeBadge({ mode: "container", engine: "docker" }), "Docker");
assert.equal(formatExecutionModeBadge({ mode: "container", engine: "podman" }), "Podman");
assert.equal(formatExecutionModeBadge({ mode: "container", engine: null }), "容器模式");
assert.equal(formatExecutionModeBadge({ mode: "container" }), "容器模式");
assert.equal(formatExecutionModeBadge({ mode: "managed_venv" }), "托管隔离 venv");
assert.equal(formatExecutionModeBadge({ mode: "host" }), "本机宿主");

assert.equal(formatCudaWheelSummary(null), "无 CUDA 需求");
assert.equal(formatCudaWheelSummary(undefined), "无 CUDA 需求");
assert.equal(formatCudaWheelSummary({}), "无 CUDA 需求");
assert.equal(formatCudaWheelSummary({ cuda_tag: "   " }), "无 CUDA 需求");
assert.equal(
  formatCudaWheelSummary({ cuda_tag: "cu124", torch_version: "2.6.0", attention_backend: "sdpa" }),
  "CUDA cu124 · PyTorch 2.6.0 · sdpa",
);
assert.equal(
  formatCudaWheelSummary({ cuda_tag: "cu130", torch_version: "2.15.0", attention_backend: "flash_attn" }),
  "CUDA cu130 · PyTorch 2.15.0 · flash_attn",
);
assert.equal(
  formatCudaWheelSummary({ cuda_tag: "cu121", torch_version: "2.5.1" }),
  "CUDA cu121 · PyTorch 2.5.1",
);
assert.equal(
  formatCudaWheelSummary({ cuda_tag: "cu118", attention_backend: "sdpa" }),
  "CUDA cu118 · sdpa",
);
assert.equal(formatCudaWheelSummary({ cuda_tag: "cu124" }), "CUDA cu124");

assert.equal(shouldShowBootstrapNotice({ mode: "managed_venv", needs_venv_bootstrap: true }), true);
assert.equal(shouldShowBootstrapNotice({ mode: "managed_venv", needs_venv_bootstrap: false }), false);
assert.equal(shouldShowBootstrapNotice({ mode: "managed_venv" }), false);
assert.equal(shouldShowBootstrapNotice({ mode: "container", needs_venv_bootstrap: true }), false);
assert.equal(shouldShowBootstrapNotice({ mode: "host", needs_venv_bootstrap: true }), false);

assert.deepEqual(formatPlanReasons(null), []);
assert.deepEqual(formatPlanReasons(undefined), []);
assert.deepEqual(formatPlanReasons([]), []);
assert.deepEqual(formatPlanReasons(["  使用容器引擎 podman  ", "", "   ", "匹配 CUDA wheel cu124"]), [
  "使用容器引擎 podman",
  "匹配 CUDA wheel cu124",
]);

assert.equal(planBadgeTone({ mode: "container", fallback_used: false }), "ok");
assert.equal(planBadgeTone({ mode: "container" }), "ok");
assert.equal(planBadgeTone({ mode: "container", fallback_used: true }), "warn");
assert.equal(planBadgeTone({ mode: "container", needs_venv_bootstrap: true }), "warn");
assert.equal(planBadgeTone({ mode: "managed_venv", needs_venv_bootstrap: false, fallback_used: false }), "ok");
assert.equal(planBadgeTone({ mode: "managed_venv", needs_venv_bootstrap: true, fallback_used: false }), "warn");
assert.equal(planBadgeTone({ mode: "managed_venv", needs_venv_bootstrap: false, fallback_used: true }), "warn");
assert.equal(planBadgeTone({ mode: "host" }), "muted");
assert.equal(planBadgeTone({ mode: "host", fallback_used: true }), "warn");

// 2. m3b_helpers.ts 零依赖与可擦除 TS 约束
const helpersSrc = readWeb("src/lib/m3b_helpers.ts");
const helpersStripped = scanJs(helpersSrc);
const exportFromRe =
  /(?:^|;)\s*export\s+(?:type\s+)?(?:\*(?:\s+as\s+[A-Za-z_$][\w$]*)?|\{[^}]*\})\s*from\s*["']/m;
assert.equal(/^\s*import\b/m.test(helpersStripped), false, "m3b_helpers.ts 不得包含 import 语句");
assert.equal(/\bimport\s*\(/.test(helpersStripped), false, "m3b_helpers.ts 不得包含动态 import()");
assert.equal(exportFromRe.test(helpersStripped), false, "m3b_helpers.ts 不得包含 export ... from 语句");
assert.equal(/\benum\s+[A-Za-z_$]/.test(helpersStripped), false, "m3b_helpers.ts 不得包含 TS enum");
assert.equal(/\bnamespace\s+[A-Za-z_$]/.test(helpersStripped), false, "m3b_helpers.ts 不得包含 TS namespace");
assert.equal(
  /\bconstructor\s*\([^)]*\b(?:public|private|protected|readonly)\b/.test(helpersStripped),
  false,
  "m3b_helpers.ts 不得使用参数属性",
);

// 3. api.ts import type 约束与 M3-B 契约导出
const apiSrc = readWeb("src/lib/api.ts");
const apiStripped = scanJs(apiSrc);
const m3bImportLines = [
  ...apiStripped.matchAll(
    /^\s*import\b\s*(?:(?:(?!^\s*import\b)[^;])*\bfrom\s*)?["']\.\/m3b_helpers["'][^\n;]*;?/gm,
  ),
].map((match) => match[0]);
assert.ok(m3bImportLines.length > 0, "api.ts 应从 ./m3b_helpers 引入类型");
for (const line of m3bImportLines) {
  assert.ok(/^\s*import\s+type\b/.test(line), `api.ts 只允许 import type 引入 ./m3b_helpers：${line}`);
}
for (const symbol of [
  "TargetEnvironment",
  "CudaWheelSpec",
  "ExecutionPlan",
  "RuntimePlanResponse",
  "fetchTargetRuntimePlan",
  "fetchLocalRuntimePlan",
]) {
  const exportRe = new RegExp(`\\bexport\\s+(?:type|async\\s+function|function)\\s+${symbol}\\b`);
  assert.ok(exportRe.test(apiStripped), `api.ts 缺少 M3-B 导出声明：${symbol}`);
}
for (const route of ["/runtime-plan", "/runtime/plan"]) {
  assert.ok(apiStripped.includes(route), `api.ts 缺少 M3-B 路由：${route}`);
}

const parseCudaWheelBody = extractFunctionBody(apiStripped, "parseCudaWheelSpec", "api.ts");
assert.ok(
  parseCudaWheelBody.includes('"sdpa"') && parseCudaWheelBody.includes('"flash_attn"'),
  "parseCudaWheelSpec 须显式校验 attention_backend 枚举值",
);
assert.equal(
  /\?\s*["']flash_attn["']\s*:\s*["']sdpa["']/.test(parseCudaWheelBody),
  false,
  "parseCudaWheelSpec 不得将非法 attention_backend 静默回退为 sdpa",
);
const parsePlanBody = extractFunctionBody(apiStripped, "parseExecutionPlan", "api.ts");
assert.ok(
  /cuda_wheel\s*!==\s*null/.test(parsePlanBody) &&
    /cuda_wheel\s*!==\s*undefined/.test(parsePlanBody) &&
    parsePlanBody.includes("parseCudaWheelSpec(") &&
    /if\s*\(\s*!cudaWheel\s*\)\s*return\s+null/.test(parsePlanBody),
  "parseExecutionPlan 须在 cuda_wheel 非空且非法时返回 null",
);

// 4. TargetsPanel.tsx 静态卫生、交互接线与状态清理检查
const targetsPanelRaw = readWeb("src/components/TargetsPanel.tsx");
const targetsPanelStripped = scanJs(targetsPanelRaw);
assertPanelHygiene("src/components/TargetsPanel.tsx", targetsPanelRaw, targetsPanelStripped);
assert.ok(targetsPanelStripped.includes("fetchTargetRuntimePlan"), "TargetsPanel.tsx 须调用 fetchTargetRuntimePlan");
assert.ok(targetsPanelStripped.includes("<RuntimePlanCard"), "TargetsPanel.tsx 须渲染 <RuntimePlanCard />");
assert.ok(targetsPanelStripped.includes("探测运行方案"), "TargetsPanel.tsx 须提供“探测运行方案”按钮");
assert.equal(
  targetsPanelStripped.includes("runtimePlanBusyAlias"),
  false,
  "TargetsPanel.tsx 不得残留单别名 runtimePlanBusyAlias",
);
assert.equal(
  targetsPanelStripped.includes("setRuntimePlanBusyAlias"),
  false,
  "TargetsPanel.tsx 不得残留单别名 setRuntimePlanBusyAlias",
);

const probeBody = extractFunctionBody(targetsPanelStripped, "runProbeRuntimePlan");
assert.ok(probeBody.includes("fetchTargetRuntimePlan("), "runProbeRuntimePlan 须调用 fetchTargetRuntimePlan");
assert.ok(probeBody.includes("onAuthError"), "runProbeRuntimePlan 须转发 401 鉴权错误");
assert.ok(probeBody.includes("host_key_unconfirmed"), "runProbeRuntimePlan 须处理 host_key_unconfirmed");
assert.ok(probeBody.includes("host_key_mismatch"), "runProbeRuntimePlan 须处理 host_key_mismatch");
assert.ok(
  /handleTargetError\s*\([^)]*["']runtime-plan["']\s*\)/.test(probeBody),
  'runProbeRuntimePlan 须向 handleTargetError 传入 "runtime-plan"',
);
const mismatchIdx = probeBody.indexOf('classified.kind === "host_key_mismatch"');
assert.ok(mismatchIdx !== -1, "runProbeRuntimePlan 须单独处理 host_key_mismatch 分支");
const mismatchOpen = probeBody.indexOf("{", mismatchIdx);
const mismatchBlock = mismatchOpen === -1 ? null : sliceBalancedBlock(probeBody, mismatchOpen);
assert.ok(mismatchBlock !== null, "未找到 host_key_mismatch 分支代码块");
const mismatchErrIdx = mismatchBlock.indexOf("handleTargetError(");
assert.ok(mismatchErrIdx !== -1, "host_key_mismatch 分支须调用 handleTargetError");
assert.ok(
  /setRuntimePlanByAlias\s*\([\s\S]*?omitAliasKey\s*\(\s*prev\s*,\s*alias\s*\)/.test(
    mismatchBlock.slice(0, mismatchErrIdx),
  ),
  "host_key_mismatch 分支须在 handleTargetError 前清理 runtimePlanByAlias",
);
assert.ok(
  /setRuntimePlanErrorByAlias\s*\([\s\S]*?omitAliasKey\s*\(\s*prev\s*,\s*alias\s*\)/.test(
    mismatchBlock.slice(0, mismatchErrIdx),
  ),
  "host_key_mismatch 分支须在 handleTargetError 前清理 runtimePlanErrorByAlias",
);
assert.ok(
  /setRuntimePlanBusyByAlias\s*\(\s*\(prev\)\s*=>\s*omitAliasKey\s*\(\s*prev\s*,\s*alias\s*\)\s*\)/.test(
    probeBody,
  ),
  "runProbeRuntimePlan 须按 alias 清理 runtimePlanBusyByAlias",
);

const testBody = extractFunctionBody(targetsPanelStripped, "runTestTarget");
assert.ok(testBody.includes("tokenGenRef.current"), "runTestTarget 须使用 tokenGenRef 防护跨 token 竞态");
assert.ok(
  (testBody.match(/tokenGenRef\.current\s*!==\s*tokenGen/g) ?? []).length >= 2,
  "runTestTarget 须在 testTarget 与刷新后检查 tokenGenRef.current !== tokenGen",
);
assert.ok(
  /finally\s*\{[\s\S]*?tokenGenRef\.current\s*===\s*tokenGen[\s\S]*?setBusy\s*\(\s*null\s*\)/.test(
    testBody,
  ),
  "runTestTarget finally 须在 tokenGen 匹配时才清理 busy",
);
assert.ok(testBody.includes("runProbeRuntimePlan("), "runTestTarget 成功后须刷新运行方案");
const refreshedIdx = testBody.indexOf("if (refreshed)");
assert.ok(refreshedIdx !== -1, "runTestTarget 须判断 refreshed 决定成功 banner");
const refreshedOpen = testBody.indexOf("{", refreshedIdx);
const refreshedBlock = refreshedOpen === -1 ? null : sliceBalancedBlock(testBody, refreshedOpen);
assert.ok(refreshedBlock !== null, "未找到 if (refreshed) 代码块");
assert.equal(
  refreshedBlock.includes("runProbeRuntimePlan("),
  false,
  "runProbeRuntimePlan 须位于 if (refreshed) 之外以无条件刷新运行方案",
);

const resetBody = extractFunctionBody(targetsPanelStripped, "resetTokenScopedState");
for (const snippet of [
  "tokenGenRef.current += 1",
  "setRuntimePlanByAlias({})",
  "setRuntimePlanErrorByAlias({})",
  "setRuntimePlanBusyByAlias({})",
  "setSelectedRuntimeAlias(null)",
  "activeReqRef.current = {}",
]) {
  assert.ok(resetBody.includes(snippet), `resetTokenScopedState 须重置状态：${snippet}`);
}

const removeBody = extractFunctionBody(targetsPanelStripped, "runRemoveTarget");
assert.ok(
  /setRuntimePlanByAlias\s*\([\s\S]*?omitAliasKey\s*\(\s*prev\s*,\s*alias\s*\)/.test(removeBody),
  "runRemoveTarget 须通过 omitAliasKey 清理 runtimePlanByAlias",
);
assert.ok(
  /setRuntimePlanErrorByAlias\s*\([\s\S]*?omitAliasKey\s*\(\s*prev\s*,\s*alias\s*\)/.test(removeBody),
  "runRemoveTarget 须通过 omitAliasKey 清理 runtimePlanErrorByAlias",
);
assert.ok(
  /setRuntimePlanBusyByAlias\s*\([\s\S]*?omitAliasKey\s*\(\s*prev\s*,\s*alias\s*\)/.test(removeBody),
  "runRemoveTarget 须通过 omitAliasKey 清理 runtimePlanBusyByAlias",
);
assert.ok(
  /setSelectedRuntimeAlias\s*\(\s*\(prev\)\s*=>\s*\(\s*prev\s*===\s*alias\s*\?\s*null\s*:\s*prev\s*\)\s*\)/.test(
    removeBody,
  ),
  "runRemoveTarget 须以函数式更新清理 selectedRuntimeAlias",
);

// 5. styles.css 动态 .cloud-m3b-* 类覆盖率与令牌纯净度检查
const usedM3bClasses = collectUsedClasses(targetsPanelStripped, "cloud-m3b");
assert.ok(usedM3bClasses.size > 0, "TargetsPanel.tsx 须引用 cloud-m3b-* 样式类");
const stylesRaw = readWeb("src/styles.css");
const firstM3bIdx = stylesRaw.indexOf(".cloud-m3b-");
assert.ok(firstM3bIdx !== -1, "styles.css 须定义 .cloud-m3b-* 样式块");
const m3bCssSlice = stylesRaw.slice(firstM3bIdx);
const rawColorHit = m3bCssSlice.match(/#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(/);
assert.equal(rawColorHit, null, `styles.css .cloud-m3b-* 区块不得包含裸色值：${rawColorHit?.[0]}`);
assert.ok(m3bCssSlice.includes("@media (max-width: 720px)"), "styles.css .cloud-m3b-* 须包含移动端响应式规则");
assert.ok(
  /\.cloud-m3b-badge\.mono\s*\{[^}]*font-family\s*:\s*var\(--font-mono\)/.test(m3bCssSlice),
  "styles.css 须定义 .cloud-m3b-badge.mono 以覆盖等宽字体层叠顺序",
);
assert.ok(
  /\.cloud-m3b-bootstrap\s*\{[^}]*\bmargin\s*:\s*0\s*;/.test(m3bCssSlice),
  "styles.css .cloud-m3b-bootstrap 须重置 margin: 0",
);
assert.ok(
  /\.cloud-m3b-bootstrap\s+\.small\s*\{[^}]*\bmargin\s*:\s*0\s*;/.test(m3bCssSlice),
  "styles.css 须定义 .cloud-m3b-bootstrap .small { margin: 0; }",
);
const cssM3bClasses = collectCssClasses(stylesRaw.replace(/\/\*[\s\S]*?\*\//g, ""), "cloud-m3b");
for (const cls of usedM3bClasses) {
  assert.ok(cssM3bClasses.has(cls), `styles.css 缺少 TargetsPanel.tsx 引用的类名：.${cls}`);
}

console.log(
  `m3b_runtime 自检通过：5 个纯函数全覆盖、m3b_helpers 零依赖、api.ts 导出与严格校验、` +
    `TargetsPanel 竞态防护/清理、${usedM3bClasses.size} 个 cloud-m3b-* 样式类与层叠修正均符合预期`,
);
