// M1-B 前端引导、主题、脱敏与 5 步主线自检：node web/scripts/check_m1b_onboarding.mjs
import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  NATURAL_STEPS,
  formatBytes,
  maskSecretPreview,
  nextTheme,
  parseFriendlyError,
  resolveTheme,
  shouldShowTokenPrompt,
  suggestSlugFromDisplayName,
} from "../src/lib/m1b_helpers.ts";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(SCRIPT_DIR, "..");

function readWeb(relPath) {
  return readFileSync(path.join(WEB_DIR, relPath), "utf8");
}

function walkFiles(dir) {
  const results = [];
  for (const entry of readdirSync(dir)) {
    const full = path.join(dir, entry);
    const info = statSync(full);
    if (info.isDirectory()) {
      results.push(...walkFiles(full));
    } else if (info.isFile()) {
      results.push(full);
    }
  }
  return results;
}

function stripCssComments(css) {
  return css.replace(/\/\*[\s\S]*?\*\//g, "");
}

/** 提取指定选择器顶层块（按花括号深度匹配），并从主干中剔除。 */
function stripThemeBlocks(css) {
  const blocks = [];
  let cursor = 0;
  let output = "";
  const themeHeaderRe =
    /(?:^|\n)\s*(?::root(?:\s*,\s*\[data-theme="light"\])?|\[data-theme="dark"\])\s*\{/g;
  for (;;) {
    themeHeaderRe.lastIndex = cursor;
    const match = themeHeaderRe.exec(css);
    if (!match) {
      output += css.slice(cursor);
      break;
    }
    output += css.slice(cursor, match.index);
    const braceStart = css.indexOf("{", match.index);
    let depth = 0;
    let braceEnd = -1;
    for (let i = braceStart; i < css.length; i += 1) {
      if (css[i] === "{") depth += 1;
      else if (css[i] === "}") {
        depth -= 1;
        if (depth === 0) {
          braceEnd = i;
          break;
        }
      }
    }
    assert.notEqual(braceEnd, -1, "CSS 主题块括号未闭合");
    blocks.push({
      header: css.slice(match.index, braceStart).trim(),
      body: css.slice(braceStart + 1, braceEnd),
    });
    cursor = braceEnd + 1;
  }
  return { blocks, remainder: output };
}

/** 按选择器提取 CSS 规则声明体，避免对属性顺序产生脆弱依赖。 */
function extractRuleBody(css, selector) {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const match = new RegExp(`${escaped}\\s*\\{([^}]*)\\}`).exec(css);
  return match ? match[1] : null;
}

function hasCssDecl(body, prop, valueRe) {
  const escaped = prop.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const declRe = new RegExp(`(?:^|;)\\s*${escaped}\\s*:\\s*([^;]+)`, "i");
  const match = declRe.exec(body);
  return match !== null && valueRe.test(match[1].trim());
}

function hexToRgb(hex) {
  const clean = hex.replace("#", "");
  return [0, 2, 4].map((i) => parseInt(clean.slice(i, i + 2), 16));
}

function blendRgb(fg, alpha, bg) {
  return fg.map((channel, i) => channel * alpha + bg[i] * (1 - alpha));
}

function relativeLuminance(rgb) {
  const channels = rgb.map((value) => {
    const s = value / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2];
}

function contrastRatio(rgbA, rgbB) {
  const lumA = relativeLuminance(rgbA);
  const lumB = relativeLuminance(rgbB);
  return (Math.max(lumA, lumB) + 0.05) / (Math.min(lumA, lumB) + 0.05);
}

// 1. m1b_helpers.ts 严格零 import / re-export 检查
const helpersSrc = readWeb("src/lib/m1b_helpers.ts");
assert.equal(/^\s*import\b/m.test(helpersSrc), false, "m1b_helpers.ts 不得包含 import 语句");
assert.equal(/\bimport\s*\(/.test(helpersSrc), false, "m1b_helpers.ts 不得包含动态 import()");
assert.equal(
  /^\s*export\b[\s\S]*?\bfrom\s*["']/m.test(helpersSrc),
  false,
  "m1b_helpers.ts 不得包含 export ... from 语句",
);

// 2. 纯函数行为断言
assert.equal(resolveTheme(null), "light");
assert.equal(resolveTheme(undefined), "light");
assert.equal(resolveTheme("light"), "light");
assert.equal(resolveTheme("invalid"), "light");
assert.equal(resolveTheme("dark"), "dark");

assert.equal(nextTheme("light"), "dark");
assert.equal(nextTheme("dark"), "light");

assert.equal(maskSecretPreview(""), "");
assert.equal(maskSecretPreview("short"), "****");
assert.equal(maskSecretPreview("1234567890"), "****7890");
assert.equal(maskSecretPreview("sk-1234567890abcd"), "sk-****abcd");

assert.equal(formatBytes(0), "0 B");
assert.equal(formatBytes(-10), "0 B");
assert.equal(formatBytes(Number.NaN), "0 B");
assert.equal(formatBytes(512), "512 B");
assert.equal(formatBytes(1024), "1.0 KB");
assert.equal(formatBytes(1536), "1.5 KB");
assert.equal(formatBytes(1024 * 1024), "1.0 MB");

assert.deepEqual(
  NATURAL_STEPS.map((s) => [s.number, s.id, s.label]),
  [
    [1, "data", "准备数据"],
    [2, "select", "选型配置"],
    [3, "train", "训练监控"],
    [4, "eval", "评测验证"],
    [5, "export", "导出使用"],
  ],
);

assert.equal(parseFriendlyError(409, "busy", null, 17).title, "当前有任务正在运行");
assert.equal(parseFriendlyError(409, "leak", null, 11).title, "检测到数据泄漏风险");
assert.equal(parseFriendlyError(409, "approval", null, 6).title, "需要你的确认才能继续");
assert.equal(parseFriendlyError(401, "unauthorized", null, null).title, "需要访问令牌才能操作");
assert.equal(parseFriendlyError(500, "boom", null, null).title, "服务内部处理失败");
assert.equal(parseFriendlyError(null, "Failed to fetch", null, null).title, "无法连接到控制面服务");
assert.equal(parseFriendlyError(422, "bad", "请修改端口号", null).suggestion, "请修改端口号");

assert.equal(shouldShowTokenPrompt(false, null), false);
assert.equal(shouldShowTokenPrompt(false, 200), false);
assert.equal(shouldShowTokenPrompt(true, null), true);
assert.equal(shouldShowTokenPrompt(false, 401), true);
assert.equal(shouldShowTokenPrompt(true, 401), true);

assert.equal(suggestSlugFromDisplayName("客服机器人"), "");
assert.equal(suggestSlugFromDisplayName("Customer Bot v1"), "customer-bot-v1");
assert.equal(suggestSlugFromDisplayName("123模型"), "proj-123");

// 3. index.html 离线资源（link/script/img）与无闪烁主题脚本
const indexHtml = readWeb("index.html");
assert.equal(
  /fonts\.googleapis\.com|fonts\.gstatic\.com/i.test(indexHtml),
  false,
  "index.html 不得引用 Google Fonts",
);
assert.equal(
  /<link[^>]+href=["']https?:\/\//i.test(indexHtml),
  false,
  "index.html 不得引用外部样式或资源链接",
);
assert.equal(
  /<script[^>]+src=["']https?:\/\//i.test(indexHtml),
  false,
  "index.html 不得引用外部 script 资源",
);
assert.equal(
  /<img[^>]+src=["']https?:\/\//i.test(indexHtml),
  false,
  "index.html 不得引用外部图片资源",
);
assert.ok(indexHtml.includes("ftflow.theme"), "index.html 应包含防闪烁主题脚本读取 ftflow.theme");
assert.ok(indexHtml.includes("document.documentElement.dataset.theme"), "index.html 应提前设置 dataset.theme");
assert.ok(indexHtml.includes('var theme = "light";'), "index.html 默认主题应为 light");
assert.ok(indexHtml.includes('meta[name="theme-color"]'), "index.html 应同步 theme-color meta");

// 4. styles.css 去注释结构校验（离线资源、双主题令牌、窄屏 popover、深色 --bad 对比度）
const rawCss = readWeb("src/styles.css");
const cssNoComments = stripCssComments(rawCss);
assert.equal(
  /fonts\.googleapis\.com|fonts\.gstatic\.com/i.test(cssNoComments),
  false,
  "styles.css 不得引用 Google Fonts",
);
assert.equal(/@import\s+["']?https?:\/\//i.test(cssNoComments), false, "styles.css 不得引用外部 @import");
assert.equal(/url\(\s*["']?https?:\/\//i.test(cssNoComments), false, "styles.css 不得引用外部 url()");

const { blocks, remainder } = stripThemeBlocks(cssNoComments);
const lightBlock = blocks.find((b) => b.header.includes(":root"));
const darkBlock = blocks.find((b) => b.header.includes('[data-theme="dark"]'));
assert.ok(lightBlock, "styles.css 应定义 :root 亮色主题块");
assert.ok(darkBlock, 'styles.css 应定义 [data-theme="dark"] 暗色主题块');
assert.ok(/color-scheme\s*:\s*light\s*;/.test(lightBlock.body), ":root 块必须声明 color-scheme: light");
assert.ok(/color-scheme\s*:\s*dark\s*;/.test(darkBlock.body), "dark 块必须声明 color-scheme: dark");

assert.equal(
  /rgba?\(/.test(remainder),
  false,
  "styles.css 主题块之外不得包含硬编码 rgb()/rgba() 颜色",
);
assert.equal(
  /#[0-9a-fA-F]{3,8}\b/.test(remainder),
  false,
  "styles.css 主题块之外不得包含硬编码 #hex 颜色",
);

const media768Idx = cssNoComments.indexOf("@media (max-width: 768px)");
assert.notEqual(media768Idx, -1, "styles.css 应包含 @media (max-width: 768px)");
const popoverBody = extractRuleBody(cssNoComments.slice(media768Idx), ".token-popover");
assert.ok(popoverBody !== null, "窄屏媒体查询内应定义 .token-popover 规则");
assert.ok(hasCssDecl(popoverBody, "position", /^fixed$/i), "窄屏 .token-popover 应为 position: fixed");
assert.ok(hasCssDecl(popoverBody, "left", /^12px$/i), "窄屏 .token-popover 应设置 left: 12px");
assert.ok(hasCssDecl(popoverBody, "right", /^12px$/i), "窄屏 .token-popover 应设置 right: 12px");
assert.ok(hasCssDecl(popoverBody, "width", /^auto$/i), "窄屏 .token-popover 应设置 width: auto");
assert.ok(hasCssDecl(popoverBody, "max-height", /100d?vh/i), "窄屏 .token-popover 应设置 max-height 防裁切");
assert.ok(hasCssDecl(popoverBody, "overflow-y", /^auto$/i), "窄屏 .token-popover 应设置 overflow-y: auto");

const darkBadMatch = darkBlock.body.match(/--bad\s*:\s*(#[0-9a-fA-F]{6})/);
const darkPanelMatch = darkBlock.body.match(/--panel\s*:\s*(#[0-9a-fA-F]{6})/);
const darkPanel2Match = darkBlock.body.match(/--panel-2\s*:\s*(#[0-9a-fA-F]{6})/);
const darkAccentWeakMatch = darkBlock.body.match(
  /--accent-weak\s*:\s*rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([\d.]+)\s*\)/,
);
const darkBadWeakMatch = darkBlock.body.match(
  /--bad-weak\s*:\s*rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([\d.]+)\s*\)/,
);
assert.ok(
  darkBadMatch && darkPanelMatch && darkPanel2Match && darkAccentWeakMatch && darkBadWeakMatch,
  "应能读取深色 --bad / --panel / --panel-2 / --accent-weak / --bad-weak",
);
const badRgb = hexToRgb(darkBadMatch[1]);
const panelRgb = hexToRgb(darkPanelMatch[1]);
const panel2Rgb = hexToRgb(darkPanel2Match[1]);
const accentWeakFg = [
  Number(darkAccentWeakMatch[1]),
  Number(darkAccentWeakMatch[2]),
  Number(darkAccentWeakMatch[3]),
];
const accentWeakAlpha = Number(darkAccentWeakMatch[4]);
const weakFg = [
  Number(darkBadWeakMatch[1]),
  Number(darkBadWeakMatch[2]),
  Number(darkBadWeakMatch[3]),
];
const weakAlpha = Number(darkBadWeakMatch[4]);

const panel2BadRatio = contrastRatio(badRgb, blendRgb(weakFg, weakAlpha, panel2Rgb));
const activeItemBg = blendRgb(accentWeakFg, accentWeakAlpha, panelRgb);
const activeBadgeBadRatio = contrastRatio(badRgb, blendRgb(weakFg, weakAlpha, activeItemBg));
assert.ok(
  panel2BadRatio >= 4.5,
  `深色 --bad 在 --bad-weak@panel-2 上对比度须 >= 4.5:1，实测 ${panel2BadRatio.toFixed(2)}:1`,
);
assert.ok(
  activeBadgeBadRatio >= 4.5,
  `深色 .project-item.active .badge.bad 对比度须 >= 4.5:1，实测 ${activeBadgeBadRatio.toFixed(2)}:1`,
);

// 5. 递归扫描 web/src/：零明文 token（可选）占位符，.tsx 零硬编码 hex/rgba
const allSrcFiles = walkFiles(path.join(WEB_DIR, "src"));
for (const file of allSrcFiles) {
  const rel = path.relative(WEB_DIR, file);
  const content = readFileSync(file, "utf8");
  assert.equal(
    content.includes('placeholder="token（可选）"'),
    false,
    `${rel} 不得保留无条件明文 placeholder="token（可选）"`,
  );
  if (file.endsWith(".tsx")) {
    assert.equal(
      /#[0-9a-fA-F]{3,8}\b/.test(content),
      false,
      `${rel} 不得包含硬编码 #hex 颜色`,
    );
    assert.equal(
      /rgba?\(/.test(content),
      false,
      `${rel} 不得包含硬编码 rgb()/rgba() 颜色`,
    );
  }
}

// 6. 零 any 检查（含 App.tsx 与 DataReports.tsx）及静态契约断言
for (const relPath of [
  "src/lib/m1b_helpers.ts",
  "src/components/HomeView.tsx",
  "src/components/TopBar.tsx",
  "src/components/Sidebar.tsx",
  "src/components/FriendlyErrorBanner.tsx",
  "src/components/DataReports.tsx",
  "src/App.tsx",
]) {
  const content = readWeb(relPath);
  assert.equal(/:\s*any\b|\bas\s+any\b/.test(content), false, `${relPath} 不得使用 any 逃逸`);
}

const homeSrc = readWeb("src/components/HomeView.tsx");
assert.ok(homeSrc.includes("我有数据，直接微调"), "HomeView.tsx 缺少数据直通入口");
assert.ok(homeSrc.includes("我只有想法，AI 帮我规划和造数据"), "HomeView.tsx 缺少想法规划入口");
assert.ok(homeSrc.includes("一键试用示例数据"), "HomeView.tsx 缺少一键试用示例按钮");
assert.ok(homeSrc.includes("createTutorialProject("), "HomeView.tsx 应调用 createTutorialProject");
assert.ok(homeSrc.includes("busyRef"), "HomeView.tsx 应使用 busyRef 防止双击并发创建示例工程");
assert.ok(homeSrc.includes("entry.display_name || entry.name"), "HomeView.tsx 最近工程应优先显示 display_name");

const topBarSrc = readWeb("src/components/TopBar.tsx");
assert.ok(topBarSrc.includes("shouldShowTokenPrompt("), "TopBar.tsx 应按需显示令牌解锁入口");
assert.ok(topBarSrc.includes("const [showDraft, setShowDraft] = useState(false);"), "TopBar.tsx 令牌明文开关应默认 false");
assert.ok(topBarSrc.includes('type={showDraft ? "text" : "password"}'), "TopBar.tsx 令牌输入框应默认掩码");
assert.ok(topBarSrc.includes("onApplyToken("), "TopBar.tsx 应用令牌时应触发显式刷新回调");
assert.ok(topBarSrc.includes("aria-pressed={isSimple}"), "TopBar.tsx 模式开关应声明 aria-pressed");
for (const label of ["首页", "工作台", "在线试聊", "AI 助手", "环境体检", "设置中心"]) {
  assert.ok(topBarSrc.includes(label), `TopBar.tsx 缺少主导航项：${label}`);
}

const sidebarSrc = readWeb("src/components/Sidebar.tsx");
assert.ok(sidebarSrc.includes("PlusIcon"), "Sidebar.tsx 新建按钮应使用 PlusIcon");
assert.ok(sidebarSrc.includes("entry.display_name || entry.name"), "Sidebar.tsx 应优先显示 display_name");
assert.ok(sidebarSrc.includes("aria-current="), "Sidebar.tsx 当前选中工程应声明 aria-current");
assert.ok(sidebarSrc.includes("SlidersIcon"), "Sidebar.tsx 应包含工程管理图标入口");
assert.ok(sidebarSrc.includes("回收站"), "Sidebar.tsx 应包含回收站快捷入口");

const settingsSrc = readWeb("src/components/SettingsPanel.tsx");
assert.ok(settingsSrc.includes("show_key: false"), "SettingsPanel.tsx API 密钥明文开关应默认 false");
assert.ok(settingsSrc.includes("show_hf_token: false"), "SettingsPanel.tsx HF Token 明文开关应默认 false");
assert.ok(settingsSrc.includes("show_ms_token: false"), "SettingsPanel.tsx ModelScope Token 明文开关应默认 false");
assert.ok(settingsSrc.includes("const [show, setShow] = useState(false);"), "SettingsPanel.tsx 控制面令牌明文开关应默认 false");
assert.ok(settingsSrc.includes('type={show ? "text" : "password"}'), "SettingsPanel.tsx 密钥输入框应默认掩码");
assert.ok(settingsSrc.includes("控制台访问令牌"), "SettingsPanel.tsx 应隔离控制面访问令牌卡片");
assert.ok(settingsSrc.includes("secrets.json"), "SettingsPanel.tsx 应说明与工作区 secrets.json 隔离");

const doctorSrc = readWeb("src/components/DoctorPanel.tsx");
assert.ok(doctorSrc.includes("runningJobsCount"), "DoctorPanel.tsx 应接收 runningJobsCount");
assert.ok(doctorSrc.includes("R1/R7"), "DoctorPanel.tsx 应提示 R1/R7 运行中保护");
assert.ok(doctorSrc.includes("confirmOpen") && doctorSrc.includes("确认并执行修复"), "DoctorPanel.tsx 应保留 R4 二次确认");

const manageSrc = readWeb("src/components/ProjectManageModal.tsx");
for (const fn of ["renameProject", "cloneProject", "getProjectDisk", "trashProject", "purgeTrash"]) {
  assert.ok(manageSrc.includes(fn), `ProjectManageModal.tsx 应接入 ${fn}`);
}

const dataReportsSrc = readWeb("src/components/DataReports.tsx");
assert.ok(dataReportsSrc.includes("请先在第 1 步完成「构建数据」"), "DataReports.tsx 应更新为第 1 步构建数据提示");

const appSrc = readWeb("src/App.tsx");
assert.ok(appSrc.includes('useState<ActiveView>("home")'), "App.tsx 默认初始视图应为 home");
assert.ok(appSrc.includes("Promise.allSettled(["), "App.tsx refresh 应独立处理 /api/health 避免 401 误标未连接");
assert.ok(appSrc.includes("runningJobsCount={runningJobsCount}"), "App.tsx 应向 DoctorPanel 传入 runningJobsCount");
assert.ok(appSrc.includes("<ExportDeployPanel"), "App.tsx 第 5 步应挂载 ExportDeployPanel");
assert.equal(/[✓✗]/.test(appSrc), false, "App.tsx 不得保留裸 ✓/✗ 字符");

const stepPositions = [
  "第 1 步 · 准备数据",
  "第 2 步 · 选型配置",
  "第 3 步 · 训练监控",
  "第 4 步 · 评测验证",
  "第 5 步 · 导出使用",
].map((label) => {
  const idx = appSrc.indexOf(label);
  assert.notEqual(idx, -1, `App.tsx 缺少自然 5 步标题：${label}`);
  return idx;
});
for (let i = 1; i < stepPositions.length; i += 1) {
  assert.ok(stepPositions[i] > stepPositions[i - 1], "App.tsx 自然 5 步渲染顺序不正确");
}

console.log(
  `m1b_onboarding 自检通过：helpers 纯函数、离线主题令牌（panel-2 ${panel2BadRatio.toFixed(2)}:1 / active badge ${activeBadgeBadRatio.toFixed(2)}:1）、窄屏 popover、零明文默认与自然 5 步主线均符合预期`,
);
