// M3-A 算力与云卡视图、SSH 解析、免密引导、主题令牌样式与 App 接线自检：node web/scripts/check_m3a_cloud.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  classifyTargetFailure,
  formatTargetHardwareSummary,
  isPasswordBootstrapAllowed,
  looksLikeSshCommand,
  shouldShowDriftBanner,
  validateAlias,
  validatePort,
} from "../src/lib/m3a_helpers.ts";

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

function assertM3aHygiene(label, rawSrc, strippedSrc) {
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
}

function collectUsedClasses(strippedSrc, prefix) {
  const re = new RegExp(`\\b${prefix}-[a-z0-9-]+`, "g");
  return new Set((strippedSrc.match(re) ?? []).filter((name) => !name.endsWith("-")));
}

function collectCssClasses(cssClean, prefix) {
  return new Set([...cssClean.matchAll(new RegExp(`\\.(${prefix}-[a-z0-9-]+)`, "g"))].map((m) => m[1]));
}

// 1. 纯 helper 运行时断言（m3a_helpers.ts）
assert.equal(validateAlias("lab"), "lab");
assert.equal(validateAlias("gpu-1.a"), "gpu-1.a");
assert.equal(validateAlias("a".repeat(32)), "a".repeat(32));
for (const badAlias of ["", "-bad", ".bad", "_bad", "a".repeat(33), "bad space"]) {
  assert.equal(validateAlias(badAlias), null, `validateAlias 须拒绝非法别名：${JSON.stringify(badAlias)}`);
}

assert.equal(validatePort("22"), 22);
assert.equal(validatePort("31234"), 31234);
for (const badPort of ["0", "65536", "abc", ""]) {
  assert.equal(validatePort(badPort), null, `validatePort 须拒绝非法端口：${JSON.stringify(badPort)}`);
}

assert.equal(looksLikeSshCommand("ssh -p 31234 root@host"), true);
assert.equal(looksLikeSshCommand("root@10.0.0.5"), true);
assert.equal(looksLikeSshCommand("10.0.0.5"), false);

assert.equal(
  classifyTargetFailure({
    type: "urn:ftflow:error:host-key-unconfirmed",
    code: 13,
    detail: "SHA256:abc",
    hint: "核对指纹",
  }).kind,
  "host_key_unconfirmed",
);
assert.equal(
  classifyTargetFailure({
    type: "urn:ftflow:error:host-key-mismatch",
    code: 13,
    detail: "SHA256:changed",
  }).kind,
  "host_key_mismatch",
);
const runningJobsFailure = classifyTargetFailure({
  code: 6,
  detail: "存在运行中任务",
  extra: { running_jobs: 2 },
});
assert.equal(runningJobsFailure.kind, "running_jobs_confirm");
assert.equal(runningJobsFailure.runningJobs, 2);
assert.equal(
  classifyTargetFailure({
    type: "urn:ftflow:error:approval-required",
    extra: { running_jobs: 0 },
    detail: "其他审批",
  }).kind,
  "other",
);
assert.equal(classifyTargetFailure({ code: 13, detail: "timeout" }).kind, "unreachable");
assert.equal(
  classifyTargetFailure({ type: "urn:ftflow:error:upstream", detail: "ssh failed" }).kind,
  "unreachable",
);
assert.equal(classifyTargetFailure(new Error("boom")).kind, "other");

assert.equal(formatTargetHardwareSummary(null), "暂无硬件信息");
assert.equal(formatTargetHardwareSummary({ gpu_name: "RTX 4090", stale: true }), "暂无硬件信息");
assert.equal(formatTargetHardwareSummary({ arch: "unknown" }), "暂无硬件信息");
assert.equal(
  formatTargetHardwareSummary({
    gpu_name: "RTX 4090",
    gpu_count: 2,
    vram_total_mib: 24576,
    cuda_version: "12.4",
  }),
  "2x RTX 4090 · 24 GiB · CUDA 12.4",
);
assert.equal(formatTargetHardwareSummary({ accelerator: "cpu", memory_gb: 64 }), "CPU · 64 GB 内存");

assert.equal(shouldShowDriftBanner({ running: true, drift: true }), true);
assert.equal(shouldShowDriftBanner({ running: false, drift: true }), false);
assert.equal(shouldShowDriftBanner({ running: true, drift: false }), false);

assert.equal(
  isPasswordBootstrapAllowed({ hasKey: true, fingerprintConfirmed: true, acceptNewChecked: true }),
  false,
);
assert.equal(
  isPasswordBootstrapAllowed({ hasKey: false, fingerprintConfirmed: false, acceptNewChecked: false }),
  false,
);
assert.equal(
  isPasswordBootstrapAllowed({ hasKey: false, fingerprintConfirmed: true, acceptNewChecked: false }),
  true,
);
assert.equal(
  isPasswordBootstrapAllowed({ hasKey: false, fingerprintConfirmed: false, acceptNewChecked: true }),
  true,
);

// 2. import 纯净性与可擦除 TS 约束
const helpersSrc = readWeb("src/lib/m3a_helpers.ts");
const helpersStripped = scanJs(helpersSrc);
const exportFromRe =
  /(?:^|;)\s*export\s+(?:type\s+)?(?:\*(?:\s+as\s+[A-Za-z_$][\w$]*)?|\{[^}]*\})\s*from\s*["']/m;
assert.equal(/^\s*import\b/m.test(helpersStripped), false, "m3a_helpers.ts 不得包含 import 语句");
assert.equal(/\bimport\s*\(/.test(helpersStripped), false, "m3a_helpers.ts 不得包含动态 import()");
assert.equal(exportFromRe.test(helpersStripped), false, "m3a_helpers.ts 不得包含 export ... from 语句");
assert.equal(/\benum\s+[A-Za-z_$]/.test(helpersStripped), false, "m3a_helpers.ts 不得包含 TS enum");
assert.equal(/\bnamespace\s+[A-Za-z_$]/.test(helpersStripped), false, "m3a_helpers.ts 不得包含 TS namespace");

const apiSrc = readWeb("src/lib/api.ts");
const apiStripped = scanJs(apiSrc);
const m3aImportLines = [
  ...apiStripped.matchAll(
    /^\s*import\b\s*(?:(?:(?!^\s*import\b)[^;])*\bfrom\s*)?["']\.\/m3a_helpers["'][^\n;]*;?/gm,
  ),
].map((match) => match[0]);
assert.ok(m3aImportLines.length > 0, "api.ts 应从 ./m3a_helpers 引入类型");
for (const line of m3aImportLines) {
  assert.ok(/^\s*import\s+type\b/.test(line), `api.ts 只允许 import type 引入 ./m3a_helpers：${line}`);
}

// 3. 导航与图标检查
const topBarRaw = readWeb("src/components/TopBar.tsx");
const topBarStripped = scanJs(topBarRaw);
for (const label of ["首页", "工作台", "在线试聊", "AI 助手", "环境体检", "设置中心", "算力与云卡"]) {
  assert.ok(topBarStripped.includes(`"${label}"`), `TopBar.tsx 缺少导航标签：${label}`);
}
assert.ok(topBarStripped.includes('"targets"'), 'TopBar.tsx 缺少 "targets" 导航标识');
assert.ok(topBarStripped.includes("ServerIcon"), "TopBar.tsx 须使用 ServerIcon");

const iconsRaw = readWeb("src/components/Icons.tsx");
const iconsStripped = scanJs(iconsRaw);
assert.ok(/export\s+function\s+ServerIcon\b/.test(iconsStripped), "Icons.tsx 须导出 ServerIcon");

// 4. 仅扫描 TargetsPanel.tsx、TopBar.tsx、Icons.tsx 的静态卫生
const targetsPanelRaw = readWeb("src/components/TargetsPanel.tsx");
const targetsPanelStripped = scanJs(targetsPanelRaw);
for (const [label, raw, stripped] of [
  ["src/components/TargetsPanel.tsx", targetsPanelRaw, targetsPanelStripped],
  ["src/components/TopBar.tsx", topBarRaw, topBarStripped],
  ["src/components/Icons.tsx", iconsRaw, iconsStripped],
]) {
  assertM3aHygiene(label, raw, stripped);
}

// 5. App.tsx 接线检查
const appRaw = readWeb("src/App.tsx");
const appStripped = scanJs(appRaw);
const targetsTags = findJsxSelfClosingTags(appStripped, "TargetsPanel");
assert.equal(targetsTags.length, 1, "App.tsx 须恰好挂载 1 处 <TargetsPanel />");
assert.ok(targetsTags[0].includes("onTargetsChanged={refresh}"), "TargetsPanel 须接线 onTargetsChanged={refresh}");
assert.ok(
  targetsTags[0].includes("onAuthError={handleChildAuthError}"),
  "TargetsPanel 须接线 onAuthError={handleChildAuthError}",
);
assert.equal(appRaw.includes("renderRemoteTargetsCard"), false, "App.tsx 不得残留 renderRemoteTargetsCard");
const renderActiveViewStart = appStripped.indexOf("function renderActiveView()");
assert.ok(renderActiveViewStart !== -1, "App.tsx 须包含 renderActiveView()");
assert.ok(
  appStripped.slice(renderActiveViewStart).includes('case "targets":'),
  'App.tsx renderActiveView() 须包含 case "targets":',
);
assert.ok(appStripped.includes('setView("targets")'), 'App.tsx 须包含 setView("targets") 跳转入口');
const devToolsDetails = [...appStripped.matchAll(/<details\b[^>]*className="card dev-tools"[\s\S]*?<\/details>/g)].map(
  (match) => match[0],
);
assert.ok(devToolsDetails.length >= 2, 'App.tsx 须保留两处 <details className="card dev-tools">');
assert.ok(
  devToolsDetails.some((block) => block.includes('setView("targets")')),
  '<details className="card dev-tools"> 内须包含 setView("targets") 入口',
);
const refreshStart = appStripped.indexOf("const refresh = useCallback(");
assert.ok(refreshStart !== -1, "App.tsx 须包含 refresh()");
const refreshOpenBrace = appStripped.indexOf("{", refreshStart);
const refreshBody = refreshOpenBrace === -1 ? null : sliceBalancedBlock(appStripped, refreshOpenBrace);
assert.ok(refreshBody !== null, "App.tsx 须定位到完整的 refresh() 函数体");
const targetsFulfilledIdx = refreshBody.search(/if\s*\(\s*targetsRes\.status\s*===\s*"fulfilled"\s*\)\s*\{/);
assert.ok(targetsFulfilledIdx !== -1, 'refresh() 须处理 targetsRes.status === "fulfilled"');
const targetsFulfilledBlock = sliceBalancedBlock(refreshBody, refreshBody.indexOf("{", targetsFulfilledIdx));
assert.ok(targetsFulfilledBlock !== null, 'refresh() 须包含完整的 targetsRes.status === "fulfilled" 分支');
assert.ok(
  /setDeployPick\s*\(\s*\(\s*([\w$]+)\s*\)\s*=>[\s\S]*?\1\s*===\s*LOCAL_TARGET[\s\S]*?\.some\s*\([\s\S]*?(?:\.alias\s*===\s*\1|\1\s*===\s*[\w$]+\.alias)[\s\S]*?\?\s*\1\s*:\s*LOCAL_TARGET/.test(
    targetsFulfilledBlock,
  ),
  "refresh() 刷新目标列表时须调用 setDeployPick() 并在已选别名消失时回退到 LOCAL_TARGET",
);

// 6. styles.css 覆盖率与令牌纯净度检查
const usedM3aClasses = collectUsedClasses(targetsPanelStripped, "cloud-m3a");
assert.ok(usedM3aClasses.size > 0, "TargetsPanel.tsx 须引用 cloud-m3a-* 样式类");
const stylesRaw = readWeb("src/styles.css");
const firstM3aIdx = stylesRaw.indexOf(".cloud-m3a-");
assert.ok(firstM3aIdx !== -1, "styles.css 须定义 .cloud-m3a-* 样式块");
const m3aCssSlice = stylesRaw.slice(firstM3aIdx);
const rawColorHit = m3aCssSlice.match(/#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(/);
assert.equal(rawColorHit, null, `styles.css .cloud-m3a-* 区块不得包含裸色值：${rawColorHit?.[0]}`);
const cssM3aClasses = collectCssClasses(stylesRaw.replace(/\/\*[\s\S]*?\*\//g, ""), "cloud-m3a");
for (const cls of usedM3aClasses) {
  assert.ok(cssM3aClasses.has(cls), `styles.css 缺少 TargetsPanel.tsx 引用的类名：.${cls}`);
}

// 7. api.ts M3-A 契约检查
for (const symbol of [
  "parseTargetSshCommand",
  "bootstrapTargetKey",
  "TargetDeployOptions",
  "fetchTargetsOverview",
  "confirmWithRunningJobs",
  "has_key",
  "hasKey",
]) {
  assert.ok(apiStripped.includes(symbol), `api.ts 缺少 M3-A 契约标识：${symbol}`);
}

console.log(
  `m3a_cloud 自检通过：纯函数校验、m3a_helpers 零依赖、3 文件零污染卫生、` +
    `${usedM3aClasses.size} 个 cloud-m3a-* 样式类全覆盖、api.ts 契约与 App.tsx 接线均符合预期`,
);
