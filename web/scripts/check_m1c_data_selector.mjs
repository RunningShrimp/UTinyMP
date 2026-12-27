// M1-C 数据工作台、五系列模型目录与可视化选型自检：node web/scripts/check_m1c_data_selector.mjs
import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  ALLOWED_SCHEDULERS,
  CATALOG_SERIES,
  PRESET_NOTE,
  asImportFormat,
  catalogTierLabel,
  filterCatalogModels,
  formatEtaMinutes,
  formatHeadroom,
  hasAllowedUploadExtension,
  presetLabel,
  presetMeta,
  readinessBadge,
  readinessMeta,
  templateFormats,
  validateConfigDraft,
} from "../src/lib/m1c_helpers.ts";
import { ApiError, downloadDataTemplate, parseDriftConflict } from "../src/lib/api.ts";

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

// 1. m1c_helpers.ts 零依赖与纯函数行为断言
const helpersSrc = readWeb("src/lib/m1c_helpers.ts");
assert.equal(/^\s*import\b/m.test(helpersSrc), false, "m1c_helpers.ts 不得包含 import");
assert.equal(/\bimport\s*\(/.test(helpersSrc), false, "m1c_helpers.ts 不得包含动态 import()");
assert.equal(
  /^\s*export\b[\s\S]*?\bfrom\s*["']/m.test(helpersSrc),
  false,
  "m1c_helpers.ts 不得包含 export ... from",
);

assert.deepEqual(readinessMeta("ready"), { label: "样本充足", tone: "ok" });
assert.deepEqual(readinessMeta("low"), { label: "样本偏少", tone: "warn" });
assert.deepEqual(readinessMeta("blocked"), { label: "不足 3 条（无法切分）", tone: "bad" });
assert.deepEqual(readinessMeta("unknown"), { label: "不足 3 条（无法切分）", tone: "bad" });
assert.equal(readinessBadge({ status: "ready" }).cssClass, "ok");
assert.equal(readinessBadge("low").cssClass, "warn");
assert.equal(readinessBadge(null).cssClass, "bad");

for (const name of ["a.xlsx", "A.XLSX", "d.csv", "e.jsonl", "f.json", "  x.xlsx  "]) {
  assert.equal(hasAllowedUploadExtension(name), true, `应允许后缀：${name}`);
}
for (const name of ["a.xls", "b.exe", "c.txt", "", "xlsx"]) {
  assert.equal(hasAllowedUploadExtension(name), false, `应拒绝后缀：${name}`);
}

assert.equal(asImportFormat("jsonl"), "jsonl");
assert.equal(asImportFormat("json"), "json");
assert.equal(asImportFormat("csv"), "csv");
assert.equal(asImportFormat("xlsx"), "xlsx");
assert.equal(asImportFormat("xls"), null);
assert.equal(asImportFormat(""), null);

assert.deepEqual(
  templateFormats().map((item) => item.fmt),
  ["xlsx", "csv", "jsonl"],
);

assert.deepEqual(CATALOG_SERIES, ["Qwen", "DeepSeek", "Llama", "Gemma", "GLM"]);
assert.equal(catalogTierLabel("tiny"), "超轻量");
assert.equal(catalogTierLabel("small"), "轻量甜点");
assert.equal(catalogTierLabel("medium"), "主流中型");
assert.equal(catalogTierLabel("large"), "高阶大型");

const sampleCatalog = [
  { id: "Qwen/Qwen3-4B", hf_id: "Qwen/Qwen3-4B", series: "Qwen", family: "Qwen3", tier: "small", summary: "中文通用" },
  { id: "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", hf_id: null, series: "DeepSeek", family: "DeepSeek-R1", tier: "medium", summary: "推理蒸馏" },
  { id: "LLM-Research/Llama-3.2-3B-Instruct", hf_id: "meta-llama/Llama-3.2-3B-Instruct", series: "Llama", family: "Llama3.2", tier: "small", summary: "英文生态" },
  { id: "google/gemma-2-2b-it", hf_id: "google/gemma-2-2b-it", series: "Gemma", family: "Gemma2", tier: "tiny", summary: "轻量多语" },
  { id: "ZhipuAI/glm-4-9b-chat", hf_id: "THUDM/glm-4-9b-chat", series: "GLM", family: "GLM4", tier: "large", summary: "长文本对话" },
];
assert.equal(filterCatalogModels(sampleCatalog, "all", "all", "").length, 5);
assert.equal(filterCatalogModels(sampleCatalog, "GLM", "all", "")[0].id, "ZhipuAI/glm-4-9b-chat");
assert.equal(filterCatalogModels(sampleCatalog, "all", "small", "").length, 2);
assert.equal(filterCatalogModels(sampleCatalog, "all", "all", "meta-llama")[0].series, "Llama");
assert.equal(filterCatalogModels(sampleCatalog, "all", "all", "推理")[0].series, "DeepSeek");
assert.equal(filterCatalogModels(sampleCatalog, "Qwen", "large", "").length, 0);

assert.equal(presetLabel("speed"), "速度优先");
assert.equal(presetLabel("balanced"), "平衡推荐");
assert.equal(presetLabel("quality"), "效果优先");
assert.equal(presetLabel("custom"), "custom");
assert.equal(presetMeta("speed").note, PRESET_NOTE);
assert.equal(presetMeta("balanced").note, PRESET_NOTE);
assert.equal(presetMeta("quality").note, PRESET_NOTE);

assert.equal(formatEtaMinutes(null), "—");
assert.equal(formatEtaMinutes(Number.NaN), "—");
assert.equal(formatEtaMinutes(-1), "—");
assert.equal(formatEtaMinutes(0), "0 分钟");
assert.equal(formatEtaMinutes(0.4), "约不到 1 分钟");
assert.equal(formatEtaMinutes(3.26), "约 3.3 分钟");
assert.equal(formatEtaMinutes(12.6), "约 13 分钟");
assert.equal(formatEtaMinutes(60), "约 1 小时");
assert.equal(formatEtaMinutes(95), "约 1 小时 35 分钟");

assert.equal(formatHeadroom(null, 12).tone, "warn");
assert.equal(formatHeadroom(4, 0).tone, "warn");
assert.equal(formatHeadroom(4, 12).tone, "ok");
assert.equal(formatHeadroom(10, 12).tone, "warn");
assert.equal(formatHeadroom(15, 12).tone, "bad");
assert.equal(formatHeadroom(15, 12).ratio, 1);

const validDraft = {
  epochs: 3,
  lr: 1e-4,
  batch_size: 2,
  grad_accum: 8,
  cutoff_len: 1024,
  lora_rank: 16,
  lora_alpha: 32,
  warmup_ratio: 0.03,
  scheduler: "cosine",
  method: "lora",
  precision: "bf16",
  model_id: "Qwen/Qwen2.5-0.5B-Instruct",
  model_source: "modelscope",
};
assert.equal(validateConfigDraft(validDraft), null);
assert.ok(validateConfigDraft({ ...validDraft, cutoff_len: 1000 })?.includes("64"));
assert.ok(validateConfigDraft({ ...validDraft, epochs: Number.NaN }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, lr: Number.POSITIVE_INFINITY }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, epochs: 1.5 }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, batch_size: 65 }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, grad_accum: 0 }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, lora_rank: 257 }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, lora_alpha: 0 }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, warmup_ratio: 0.6 }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, scheduler: "bad_sched" }) !== null);
for (const sched of ALLOWED_SCHEDULERS) {
  assert.equal(validateConfigDraft({ ...validDraft, scheduler: sched }), null);
}
assert.ok(validateConfigDraft({ ...validDraft, method: "dpo" }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, precision: "fp32" }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, model_source: "ftp" }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, model_id: "a".repeat(257) }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, model_id: "   " }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, model_id: "Qwen/Qwen3\n4B" }) !== null);
assert.ok(validateConfigDraft({ ...validDraft, model_id: "Qwen/Qwen3\x7f" }) !== null);
for (const badHubId of ["../org/m", "/abs/model", "~home/m", "org/model name", "org\\model"]) {
  assert.ok(
    validateConfigDraft({ model_id: badHubId, model_source: "modelscope" }) !== null,
    `Hub modelscope 应拒绝：${badHubId}`,
  );
  assert.ok(
    validateConfigDraft({ model_id: badHubId, model_source: "hf" }) !== null,
    `Hub hf 应拒绝：${badHubId}`,
  );
}
assert.equal(validateConfigDraft({ model_id: "/opt/models/qwen", model_source: "local" }), null);

// 2. 运行时 mock 验证 downloadDataTemplate（Authorization / Blob URL / revoke / 安全文件名）与 parseDriftConflict
async function testDownloadTemplateAndConflict() {
  const calls = [];
  const revoked = [];
  const appended = [];
  let removed = false;
  let clicked = false;
  let createdCount = 0;

  const origFetch = globalThis.fetch;
  const origDocument = globalThis.document;
  const origWindow = globalThis.window;
  const origCreateObj = URL.createObjectURL;
  const origRevokeObj = URL.revokeObjectURL;

  try {
    URL.createObjectURL = () => {
      createdCount += 1;
      return `blob:mock-${createdCount}`;
    };
    URL.revokeObjectURL = (url) => { revoked.push(url); };
    globalThis.document = {
      createElement: () => ({
        href: "",
        download: "",
        rel: "",
        parentNode: { removeChild: () => { removed = true; } },
        click: () => { clicked = true; },
        remove: () => { removed = true; },
      }),
      body: { appendChild: (el) => { appended.push(el); } },
    };
    globalThis.window = { setTimeout: (fn) => { fn(); return 1; } };

    globalThis.fetch = async (url, init) => {
      calls.push({ url, init });
      return new Response(new Blob(["ok"]), {
        status: 200,
        headers: { "content-disposition": 'attachment; filename="template-safe.xlsx"' },
      });
    };
    const safeName = await downloadDataTemplate("xlsx", "tok-123");
    assert.equal(safeName, "template-safe.xlsx");
    assert.equal(calls[0].url, "/api/data/templates/xlsx");
    assert.equal(calls[0].init.headers.Authorization, "Bearer tok-123");
    assert.equal(appended[0].download, "template-safe.xlsx");
    assert.equal(clicked, true);
    assert.equal(removed, true);
    assert.deepEqual(revoked, ["blob:mock-1"]);

    clicked = false;
    removed = false;
    globalThis.fetch = async () =>
      new Response(new Blob(["ok"]), {
        status: 200,
        headers: { "content-disposition": 'attachment; filename="../evil.xlsx"' },
      });
    const fallbackName = await downloadDataTemplate("xlsx", "tok-123");
    assert.equal(fallbackName, "ftflow-template.xlsx");
    assert.equal(appended[1].download, "ftflow-template.xlsx");
    assert.equal(clicked, true);
    assert.equal(removed, true);
    assert.deepEqual(revoked, ["blob:mock-1", "blob:mock-2"]);
  } finally {
    globalThis.fetch = origFetch;
    globalThis.document = origDocument;
    globalThis.window = origWindow;
    URL.createObjectURL = origCreateObj;
    URL.revokeObjectURL = origRevokeObj;
  }

  const conflictErr = new ApiError(409, "drift detected", null, "confirm overwrite", 6, {
    hand_edited_files: ["train/recipe.yaml"],
    adopted_files: ["recipe.yaml"],
    drifts: [{ file: "train/recipe.yaml", pointer: "/training/steps/0/lora/rank", key: "lora_rank", spec_value: 16, code_value: 8 }],
  });
  const parsed = parseDriftConflict(conflictErr);
  assert.ok(parsed !== null);
  assert.deepEqual(parsed.hand_edited_files, ["train/recipe.yaml"]);
  assert.deepEqual(parsed.adopted_files, ["recipe.yaml"]);
  assert.equal(parsed.drifts[0].key, "lora_rank");
  assert.equal(parseDriftConflict(new ApiError(409, "busy", null, null, 17, {})), null);
  assert.equal(parseDriftConflict(new ApiError(400, "bad", null, null, 2, { drifts: [] })), null);
  assert.equal(parseDriftConflict(new Error("boom")), null);
}

await testDownloadTemplateAndConflict();

// 3. 递归静态扫描：全 .tsx 零 hex / rgb(a) / any 注解；全 web/src 零裸模板 <a href>；styles.css 非主题块零裸色值
const allSrcFiles = walkFiles(path.join(WEB_DIR, "src"));
const anyAnnotationRe =
  /:\s*any\b|\bas\s+any\b|<\s*any\s*>|\bany\s*\[\s*\]|\bArray\s*<\s*any\s*>|\bPromise\s*<\s*any\s*>|\bSet\s*<\s*any\s*>|\b(?:Map|Record)\s*<[^,>]+,\s*any\s*>/;
for (const file of allSrcFiles) {
  const rel = path.relative(WEB_DIR, file);
  const content = readFileSync(file, "utf8");
  assert.equal(
    /<a\b[^>]*href=[^>]*\/api\/data\/templates/i.test(content),
    false,
    `${rel} 不得使用裸 <a href> 直链 /api/data/templates`,
  );
  if (file.endsWith(".tsx")) {
    assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(content), false, `${rel} 不得包含 #hex 字面量`);
    assert.equal(/rgba?\(/.test(content), false, `${rel} 不得包含 rgb()/rgba() 字面量`);
    assert.equal(anyAnnotationRe.test(content), false, `${rel} 不得包含 TS any 注解`);
  }
}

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

for (const relPath of [
  "src/components/NewProjectModal.tsx",
  "src/components/DataLabPanel.tsx",
  "src/components/ModelConfigPanel.tsx",
  "src/components/ModelCatalogModal.tsx",
  "src/components/DriftConflictModal.tsx",
  "src/components/HomeView.tsx",
]) {
  const content = readWeb(relPath);
  assert.equal(
    /\b(confirm|alert|prompt)\s*\(/.test(content),
    false,
    `${relPath} 不得调用原生 confirm/alert/prompt（含 window.*）`,
  );
}

// 4. 组件结构锚点校验
const newProjectSrc = readWeb("src/components/NewProjectModal.tsx");
assert.ok(newProjectSrc.includes(".xlsx"), "NewProjectModal.tsx 应支持 .xlsx");
assert.ok(newProjectSrc.includes("previewUploadedSheet"), "NewProjectModal.tsx 应支持 Sheet 预览切换");
assert.ok(newProjectSrc.includes("ftflow-xlsx-sheet"), "NewProjectModal.tsx 应渲染 Sheet 选择器");
assert.ok(newProjectSrc.includes("loadTutorialIntoProject"), "NewProjectModal.tsx 应接入示例加载");
assert.ok(newProjectSrc.includes("downloadDataTemplate"), "NewProjectModal.tsx 应使用鉴权模板下载");
const importFnStart = newProjectSrc.indexOf("async function handleConfirmImport()");
const importFnEnd = newProjectSrc.indexOf("function resetUpload()", importFnStart);
assert.ok(importFnStart !== -1 && importFnEnd > importFnStart, "应能定位 handleConfirmImport");
const importFnBody = newProjectSrc.slice(importFnStart, importFnEnd);
assert.ok(
  importFnBody.includes("sheet: preview.selected_sheet") &&
    importFnBody.includes("const signature = JSON.stringify(payload)") &&
    importFnBody.includes("importKeyRef.current.signature !== signature"),
  "NewProjectModal.tsx 的 importKeyRef 签名须包含 sheet",
);
assert.ok(newProjectSrc.includes("toApiProjectMethod("), "NewProjectModal.tsx 须保留 toApiProjectMethod(");
assert.ok(newProjectSrc.includes('<option value="auto">'), "NewProjectModal.tsx 须保留 auto 选项");

const dataLabSrc = readWeb("src/components/DataLabPanel.tsx");
for (const anchor of [
  "loadTutorialIntoProject",
  "dedupeData",
  "downloadDataTemplate",
  'split !== "raw"',
  "raw_rows",
  "rebuild_error",
  "rebuilt",
]) {
  assert.ok(dataLabSrc.includes(anchor), `DataLabPanel.tsx 缺少关键锚点：${anchor}`);
}

const catalogSrc = readWeb("src/components/ModelCatalogModal.tsx");
for (const anchor of [
  "fetchModelCatalog",
  "CATALOG_SERIES",
  "filterCatalogModels",
  "catalogTierLabel",
  "validateConfigDraft",
  "已缓存",
  "maxLength={128}",
  "mountedRef",
  "onErrorRef",
  'role="dialog"',
  'aria-modal="true"',
]) {
  assert.ok(catalogSrc.includes(anchor), `ModelCatalogModal.tsx 缺少关键锚点：${anchor}`);
}

const driftSrc = readWeb("src/components/DriftConflictModal.tsx");
for (const anchor of [
  "hand_edited_files",
  "adopted_files",
  "drifts",
  "放弃手改并覆盖写入",
  "取消保留手改",
  'role="dialog"',
  'aria-modal="true"',
]) {
  assert.ok(driftSrc.includes(anchor), `DriftConflictModal.tsx 缺少关键锚点：${anchor}`);
}

const configSrc = readWeb("src/components/ModelConfigPanel.tsx");
for (const anchor of [
  "parseDriftConflict",
  "force_overwrite: true",
  "newIdempotencyKey",
  "PRESET_NOTE",
  "disabled={isMps}",
  "validateConfigDraft",
  "saveProjectConfig",
  "ModelCatalogModal",
  "DriftConflictModal",
  "mountedRef",
  "onErrorRef",
  "draft.method !== savedMeta.method",
  "savedSpecOverride",
  "effectiveSpec",
  "specAtSaveRef",
  "正在加载当前工程配置",
]) {
  assert.ok(configSrc.includes(anchor), `ModelConfigPanel.tsx 缺少关键锚点：${anchor}`);
}

// 5. HomeView 与 App.tsx 接线校验
const homeSrc = readWeb("src/components/HomeView.tsx");
assert.ok(homeSrc.includes(".xlsx") && homeSrc.includes("Excel"), "HomeView.tsx 应提及 Excel (.xlsx)");

const appSrc = readWeb("src/App.tsx");
assert.ok(appSrc.includes(".xlsx"), "App.tsx #step-1 文案应提及 .xlsx");
assert.equal(/[✓✗]/.test(appSrc), false, "App.tsx 不得包含裸 ✓/✗");
assert.ok(
  appSrc.includes("const spec = detail?.name === selected ? (detail.spec ?? null) : null;"),
  "App.tsx 须用 detail?.name === selected 守卫 spec，防跨工程串读",
);
assert.ok(
  appSrc.includes("const actions: ProjectAction[] = detail?.name === selected ? (detail.actions ?? []) : [];"),
  "App.tsx 须用 detail?.name === selected 守卫 actions，防跨工程串读",
);
assert.ok(
  appSrc.includes("const [recommendDetailsOpen, setRecommendDetailsOpen] = useState(false);"),
  "App.tsx 须声明 recommendDetailsOpen 默认折叠状态",
);
const changeCbStart = appSrc.indexOf("const handleDataOrConfigChanged =");
const changeCbEnd = appSrc.indexOf("function updateUiMode", changeCbStart);
assert.ok(changeCbStart !== -1 && changeCbEnd > changeCbStart, "应能定位 handleDataOrConfigChanged");
const changeCbBody = appSrc.slice(changeCbStart, changeCbEnd);
assert.ok(
  changeCbBody.includes("setDetailTick") && changeCbBody.includes("setRecommendRefreshKey"),
  "handleDataOrConfigChanged 须同步递增 detailTick 与 recommendRefreshKey",
);
const authCbStart = appSrc.indexOf("const handleChildAuthError =");
const authCbBody = appSrc.slice(authCbStart, changeCbStart);
assert.ok(
  authCbBody.includes("status === 401") && authCbBody.includes("setLastAuthStatus(401)"),
  "handleChildAuthError 须透传 401",
);

const step1Idx = appSrc.indexOf('id="step-1"');
const step2Idx = appSrc.indexOf('id="step-2"');
const step3Idx = appSrc.indexOf('id="step-3"');
const devBranchIdx = appSrc.indexOf("{/* 选型推荐（11a + UX-05）");
assert.ok(step1Idx > 0 && step2Idx > step1Idx && step3Idx > step2Idx && devBranchIdx > step3Idx);
const step1Slice = appSrc.slice(step1Idx, step2Idx);
const step2Slice = appSrc.slice(step2Idx, step3Idx);
const devSlice = appSrc.slice(devBranchIdx, appSrc.indexOf("<ProjectCodePage", devBranchIdx));

assert.ok(
  step1Slice.includes("<DataLabPanel") &&
    step1Slice.includes("onDataChanged={handleDataOrConfigChanged}") &&
    step1Slice.includes("onError={handleChildAuthError}"),
  "App.tsx #step-1 须挂载 DataLabPanel 并接线刷新与 401 透传",
);
assert.ok(
  step2Slice.includes("<ModelConfigPanel") &&
    step2Slice.includes("simpleMode={true}") &&
    step2Slice.includes("onConfigSaved={handleDataOrConfigChanged}") &&
    step2Slice.includes("onError={handleChildAuthError}") &&
    step2Slice.includes("open={recommendDetailsOpen}") &&
    /\{recommendDetailsOpen\s*\?\s*\([\s\S]*?<RecommendCard/.test(step2Slice) &&
    /<details[\s\S]*?<RecommendCard/.test(step2Slice),
  "App.tsx 简洁模式 #step-2 须挂载 ModelConfigPanel 并仅在 recommendDetailsOpen 为真时懒挂载 RecommendCard",
);
assert.ok(
  devSlice.includes("<ModelConfigPanel") &&
    devSlice.includes("simpleMode={false}") &&
    devSlice.includes("onConfigSaved={handleDataOrConfigChanged}") &&
    devSlice.includes("onError={handleChildAuthError}") &&
    devSlice.includes("<RecommendCard") &&
    !devSlice.includes("<details"),
  "App.tsx 开发者模式须并列挂载 ModelConfigPanel 与直接可见的 RecommendCard",
);

console.log(
  "m1c_data_selector 自检通过：helpers 纯函数、鉴权模板下载与 409 解析运行时校验、全站安全静态扫描与双模式接线均符合预期",
);
