import type { components } from "../api.generated";
import {
  ApiError,
  asObject,
  buildQuery,
  downloadBlob,
  getJson,
  isSafeDownloadFilename,
  postJson,
  postJsonWithoutIdempotency,
  readArray,
  readFinite,
  readNumber,
  readString,
  stringRows,
  type JsonObject,
  type OptionalKeys,
} from "./client";
import { parseJob, type Job } from "./jobs";

export type CatalogModelItem = {
  id: string;
  hf_id: string | null;
  series: string;
  family: string;
  params_b: number;
  tier: string;
  download_gb: number;
  chinese_score: number;
  summary: string;
  vram_lora_gb: number;
  vram_qlora_gb: number;
  vram_full_gb: number;
  feasible: boolean;
  recommended_method: string | null;
  liger_supported: boolean;
  cached: boolean;
};

export type ModelCatalogResponse = {
  models: CatalogModelItem[];
  series: string[];
  budget_gb: number | null;
  accelerator: string;
  target: string;
};

export type ModelCatalogQuery = {
  series?: string;
  tier?: string;
  q?: string;
  target?: string;
};

function parseCatalogModel(value: unknown): CatalogModelItem | null {
  const obj = asObject(value);
  const id = obj ? readString(obj, "id") : null;
  if (!obj || id === null) return null;
  return {
    id,
    hf_id: readString(obj, "hf_id"),
    series: readString(obj, "series") ?? "",
    family: readString(obj, "family") ?? "",
    params_b: readNumber(obj, "params_b") ?? 0,
    tier: readString(obj, "tier") ?? "",
    download_gb: readNumber(obj, "download_gb") ?? 0,
    chinese_score: readNumber(obj, "chinese_score") ?? 0,
    summary: readString(obj, "summary") ?? "",
    vram_lora_gb: readNumber(obj, "vram_lora_gb") ?? 0,
    vram_qlora_gb: readNumber(obj, "vram_qlora_gb") ?? 0,
    vram_full_gb: readNumber(obj, "vram_full_gb") ?? 0,
    feasible: obj.feasible === true,
    recommended_method: readString(obj, "recommended_method"),
    liger_supported: obj.liger_supported === true,
    cached: obj.cached === true,
  };
}

/** 读取五系列模型目录与当前硬件可行性/缓存状态（GET /api/models/catalog）。 */
export async function fetchModelCatalog(
  token: string,
  query: ModelCatalogQuery = {},
): Promise<ModelCatalogResponse> {
  if (query.q && query.q.length > 128) {
    throw new Error("搜索关键词不能超过 128 个字符");
  }
  const qs = buildQuery({
    series: query.series,
    tier: query.tier,
    q: query.q,
    target: query.target,
  });
  const body = await getJson(`/models/catalog${qs}`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("模型目录响应不合法");
  return {
    models: readArray(obj, "models")
      .map(parseCatalogModel)
      .filter((item): item is CatalogModelItem => item !== null),
    series: stringRows(obj, "series"),
    budget_gb: readNumber(obj, "budget_gb"),
    accelerator: readString(obj, "accelerator") ?? "cpu",
    target: readString(obj, "target") ?? (query.target ?? "local"),
  };
}


export type LlamaCppStatus = {
  installed: boolean;
  convert_script: string | null;
  quantize_binary: string | null;
  gguf_python_available: boolean;
  platform_key: string;
  pinned_tag: string;
  manifest_verified: boolean;
  download_available: boolean;
  env_var: string;
  offline_hint: string;
  cache_dir: string;
};

export type LlamaCppInstallResult = {
  ok: boolean;
  installed?: boolean;
  replayed?: boolean;
  tag?: string | null;
  platform_key?: string | null;
  cache_dir?: string | null;
  status: LlamaCppStatus;
};

function parseLlamaCppStatus(value: unknown): LlamaCppStatus {
  const obj = asObject(value);
  if (!obj) throw new Error("llama.cpp 状态响应不合法");
  return {
    installed: obj.installed === true,
    convert_script: readString(obj, "convert_script"),
    quantize_binary: readString(obj, "quantize_binary"),
    gguf_python_available: obj.gguf_python_available === true,
    platform_key: readString(obj, "platform_key") ?? "",
    pinned_tag: readString(obj, "pinned_tag") ?? "",
    manifest_verified: obj.manifest_verified === true,
    download_available: obj.download_available === true,
    env_var: readString(obj, "env_var") ?? "FTFLOW_LLAMA_CPP_DIR",
    offline_hint: readString(obj, "offline_hint") ?? "",
    cache_dir: readString(obj, "cache_dir") ?? "",
  };
}

/** 无副作用探测 llama.cpp 安装与清单核验状态（GET /api/llama-cpp/status）。 */
export async function fetchLlamaCppStatus(token: string): Promise<LlamaCppStatus> {
  const body = await getJson("/llama-cpp/status", token);
  return parseLlamaCppStatus(body);
}

/** 确认安装 llama.cpp（POST /api/llama-cpp/install，发送 Idempotency-Key）。 */
export async function installLlamaCpp(
  token: string,
  confirm: boolean,
  idempotencyKey?: string,
): Promise<LlamaCppInstallResult> {
  const body = await postJson("/llama-cpp/install", token, { confirm }, idempotencyKey);
  const obj = asObject(body);
  if (!obj) throw new Error("llama.cpp 安装响应不合法");
  return {
    ok: obj.ok === true,
    ...("installed" in obj ? { installed: obj.installed === true } : {}),
    ...("replayed" in obj ? { replayed: obj.replayed === true } : {}),
    ...("tag" in obj ? { tag: readString(obj, "tag") } : {}),
    ...("platform_key" in obj ? { platform_key: readString(obj, "platform_key") } : {}),
    ...("cache_dir" in obj ? { cache_dir: readString(obj, "cache_dir") } : {}),
    status: parseLlamaCppStatus(obj.status),
  };
}

export type ModelExportFormat = components["schemas"]["ModelExportRequest"]["format"];
export type ModelExportQuant = components["schemas"]["ModelExportRequest"]["quant"];

export type ModelExportRequest = OptionalKeys<
  Omit<components["schemas"]["ModelExportRequest"], "dry_run">,
  "adapter" | "quant" | "ollama_name" | "register"
> & {
  target?: string;
};

export type ModelExportPreview = {
  ok: boolean;
  dry_run: boolean;
  project: string;
  export_id: string;
  format: ModelExportFormat;
  quant: ModelExportQuant | null;
  adapter: string;
  template: string;
  template_warning: string | null;
  output_dir: string;
  local_path: string;
  git_ignored: boolean | null;
  target?: string | null;
  commands: string[];
  manifest_path: string;
  cli: string;
};

export type ModelExportStartResult = {
  job: Job;
  replayed: boolean;
  command?: string;
  export_id?: string;
  output_dir?: string;
  template?: string;
  template_warning?: string | null;
  target?: string | null;
  cli?: string;
};

export type ModelExportFile = {
  path: string;
  size: number | null;
  sha256: string | null;
};

export type ModelExportItem = {
  export_id: string;
  base_model: string | null;
  adapter: string | null;
  format: string;
  quant: string | null;
  template: string | null;
  template_warning: string | null;
  cleaned_intermediate: string[];
  git_ignored: boolean;
  git_commit: string | null;
  created_at: string | null;
  local_path: string;
  ollama_command: string | null;
  files: ModelExportFile[];
  remote_target?: string | null;
  remote_job_id?: string | null;
  remote_cleaned?: boolean;
};

function buildModelExportPayload(req: ModelExportRequest, dryRun: boolean): JsonObject {
  const payload: JsonObject = {
    format: req.format,
    dry_run: dryRun,
  };
  if (req.adapter !== undefined && req.adapter !== "") payload.adapter = req.adapter;
  if (req.quant !== undefined) payload.quant = req.quant;
  if (req.ollama_name !== undefined && req.ollama_name !== "") {
    payload.ollama_name = req.ollama_name;
  }
  if (req.register !== undefined) payload.register = req.register;
  if (req.target !== undefined && req.target.trim() !== "") {
    payload.target = req.target.trim();
  }
  return payload;
}

/** 预检模型导出命令与输出目录（dry_run: true，免 Idempotency-Key）。 */
export async function previewModelExport(
  name: string,
  token: string,
  req: ModelExportRequest,
): Promise<ModelExportPreview> {
  const body = await postJsonWithoutIdempotency(
    `/projects/${encodeURIComponent(name)}/model/exports`,
    token,
    buildModelExportPayload(req, true),
  );
  const obj = asObject(body);
  if (!obj) throw new Error("模型导出预检响应不合法");
  const fmtRaw = readString(obj, "format");
  const fmt: ModelExportFormat =
    fmtRaw === "gguf" || fmtRaw === "ollama" ? fmtRaw : "merged";
  const quantRaw = readString(obj, "quant");
  const quant: ModelExportQuant | null =
    quantRaw === "q4_k_m" || quantRaw === "q8_0" || quantRaw === "f16" ? quantRaw : null;
  return {
    ok: obj.ok === true,
    dry_run: obj.dry_run !== false,
    project: readString(obj, "project") ?? name,
    export_id: readString(obj, "export_id") ?? "",
    format: fmt,
    quant,
    adapter: readString(obj, "adapter") ?? "",
    template: readString(obj, "template") ?? "",
    template_warning: readString(obj, "template_warning"),
    output_dir: readString(obj, "output_dir") ?? "",
    local_path: readString(obj, "local_path") ?? "",
    git_ignored: typeof obj.git_ignored === "boolean" ? obj.git_ignored : null,
    ...("target" in obj ? { target: readString(obj, "target") } : {}),
    commands: readArray(obj, "commands").filter((item): item is string => typeof item === "string"),
    manifest_path: readString(obj, "manifest_path") ?? "",
    cli: readString(obj, "cli") ?? "",
  };
}

/** 发起后台模型导出任务（dry_run: false，发送 Idempotency-Key）。 */
export async function startModelExport(
  name: string,
  token: string,
  req: ModelExportRequest,
  idempotencyKey?: string,
): Promise<ModelExportStartResult> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/model/exports`,
    token,
    buildModelExportPayload(req, false),
    idempotencyKey,
  );
  const obj = asObject(body);
  const job = obj ? parseJob(obj.job) : null;
  if (!obj || !job) throw new Error("启动模型导出响应不合法");
  return {
    job,
    replayed: obj.replayed === true,
    ...("command" in obj ? { command: readString(obj, "command") ?? undefined } : {}),
    ...("export_id" in obj ? { export_id: readString(obj, "export_id") ?? undefined } : {}),
    ...("output_dir" in obj ? { output_dir: readString(obj, "output_dir") ?? undefined } : {}),
    ...("template" in obj ? { template: readString(obj, "template") ?? undefined } : {}),
    ...("template_warning" in obj
      ? { template_warning: readString(obj, "template_warning") }
      : {}),
    ...("target" in obj ? { target: readString(obj, "target") } : {}),
    ...("cli" in obj ? { cli: readString(obj, "cli") ?? undefined } : {}),
  };
}

function parseModelExportItem(value: unknown): ModelExportItem | null {
  const obj = asObject(value);
  const exportId = obj ? readString(obj, "export_id") : null;
  if (!obj || exportId === null) return null;
  const files = readArray(obj, "files").flatMap((item): ModelExportFile[] => {
    const row = asObject(item);
    const path = row ? readString(row, "path") : null;
    if (!row || path === null) return [];
    return [{ path, size: readNumber(row, "size"), sha256: readString(row, "sha256") }];
  });
  return {
    export_id: exportId,
    base_model: readString(obj, "base_model"),
    adapter: readString(obj, "adapter"),
    format: readString(obj, "format") ?? "",
    quant: readString(obj, "quant"),
    template: readString(obj, "template"),
    template_warning: readString(obj, "template_warning"),
    cleaned_intermediate: readArray(obj, "cleaned_intermediate").filter(
      (item): item is string => typeof item === "string",
    ),
    git_ignored: obj.git_ignored === true,
    git_commit: readString(obj, "git_commit"),
    created_at: readString(obj, "created_at"),
    local_path: readString(obj, "local_path") ?? "",
    ollama_command: readString(obj, "ollama_command"),
    files,
    ...("remote_target" in obj ? { remote_target: readString(obj, "remote_target") } : {}),
    ...("remote_job_id" in obj ? { remote_job_id: readString(obj, "remote_job_id") } : {}),
    ...("remote_cleaned" in obj ? { remote_cleaned: obj.remote_cleaned === true } : {}),
  };
}

/** 列出工程已完成的模型导出记录（GET /api/projects/{name}/model/exports）。 */
export async function fetchModelExports(name: string, token: string): Promise<ModelExportItem[]> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/model/exports`, token);
  const obj = asObject(body);
  if (!obj) return [];
  return readArray(obj, "exports")
    .map(parseModelExportItem)
    .filter((item): item is ModelExportItem => item !== null);
}

const EXPORT_ID_CLIENT_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

function validateClientExportId(exportId: string): string {
  if (
    !exportId ||
    exportId === "." ||
    exportId === ".." ||
    exportId.includes("\0") ||
    exportId.includes("\\") ||
    exportId.includes("/") ||
    !EXPORT_ID_CLIENT_RE.test(exportId)
  ) {
    throw new ApiError(400, "非法的导出 ID");
  }
  return exportId;
}

function encodeSafeExportRelPath(filename: string): { encoded: string; fallback: string } {
  if (!filename || filename.includes("\0") || filename.includes("\\") || filename.startsWith("/")) {
    throw new ApiError(400, "非法的文件路径");
  }
  const segments = filename.split("/");
  if (segments.some((seg) => seg === "" || seg === "." || seg === "..")) {
    throw new ApiError(400, "非法的文件路径");
  }
  const last = segments[segments.length - 1];
  if (last.toLowerCase() === "cmd.json") {
    throw new ApiError(400, "禁止下载 cmd.json");
  }
  const fallback = isSafeDownloadFilename(last) ? last : "download.bin";
  return { encoded: segments.map(encodeURIComponent).join("/"), fallback };
}

/** 鉴权下载单个导出文件（校验路径段并逐段 encodeURIComponent，Blob 触发下载）。 */
export async function downloadExportFile(
  name: string,
  exportId: string,
  filename: string,
  token: string,
): Promise<string> {
  const safeId = validateClientExportId(exportId);
  const { encoded, fallback } = encodeSafeExportRelPath(filename);
  return downloadBlob(
    `/projects/${encodeURIComponent(name)}/model/exports/${encodeURIComponent(safeId)}/files/${encoded}`,
    token,
    fallback,
  );
}

export type RemoteExportCleanupResult = {
  ok: boolean;
  export_id: string;
  remote_target: string | null;
  remote_job_id: string | null;
  remote_cleaned: boolean;
  removed_paths: string[];
  freed_bytes: number;
  audit_ref: string;
};

/** 确认清理远端导出的临时产物（POST /api/projects/{name}/model/exports/{export_id}/remote-cleanup）。 */
export async function cleanupRemoteExport(
  name: string,
  exportId: string,
  confirm: boolean,
  token: string,
  idempotencyKey?: string,
): Promise<RemoteExportCleanupResult> {
  const safeId = validateClientExportId(exportId);
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/model/exports/${encodeURIComponent(safeId)}/remote-cleanup`,
    token,
    { confirm },
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("清理远端导出产物响应不合法");
  return {
    ok: obj.ok !== false,
    export_id: readString(obj, "export_id") ?? safeId,
    remote_target: readString(obj, "target") ?? readString(obj, "remote_target"),
    remote_job_id: readString(obj, "remote_job_id"),
    remote_cleaned:
      "cleaned" in obj ? obj.cleaned === true : obj.remote_cleaned === true,
    removed_paths: stringRows(obj, "removed_paths"),
    freed_bytes: readFinite(obj, "freed_bytes") ?? 0,
    audit_ref: readString(obj, "audit_ref") ?? "",
  };
}

export type RoiCurrency = "CNY" | "USD";
export type RoiApiPreset = "default" | "frontier" | "fast";
export type RoiDeployMode = "local_ollama" | "cloud_gpu";
export type RoiTaskType =
  | "dynamic_knowledge_qa"
  | "distill_small_model"
  | "structured_tool_use"
  | "domain_style_ocr"
  | "other";
export type RoiRecommendationType =
  | "recommend_finetune"
  | "try_prompt_rag_first"
  | "marginal_roi";

export type RoiEstimatePayload = {
  monthly_requests: number;
  avg_input_tokens: number;
  avg_output_tokens: number;
  currency?: RoiCurrency;
  api_preset?: RoiApiPreset;
  api_input_per_1m?: number | string | null;
  api_output_per_1m?: number | string | null;
  deploy_mode?: RoiDeployMode;
  monthly_infra_cost?: number | string | null;
  one_time_train_cost?: number | string;
  task_type?: RoiTaskType;
};

export type RoiEstimateResult = {
  currency: RoiCurrency;
  recommendation: RoiRecommendationType;
  monthly_api_cost: string;
  monthly_self_hosted_cost: string;
  monthly_savings: string;
  one_time_train_cost: string;
  payback_days: string | null;
  annual_net_savings: string;
  reasons: string[];
  suggested_baseline: string;
};

function readDecimalString(obj: JsonObject, key: string): string | null {
  const value = obj[key];
  if (typeof value === "string") return value;
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return null;
}

function buildRoiRequestBody(payload: RoiEstimatePayload): JsonObject {
  const body: JsonObject = {
    monthly_requests: payload.monthly_requests,
    avg_input_tokens: payload.avg_input_tokens,
    avg_output_tokens: payload.avg_output_tokens,
  };
  if (payload.currency !== undefined) body.currency = payload.currency;
  if (payload.api_preset !== undefined) body.api_preset = payload.api_preset;
  if (payload.api_input_per_1m !== undefined) body.api_input_per_1m = payload.api_input_per_1m;
  if (payload.api_output_per_1m !== undefined) body.api_output_per_1m = payload.api_output_per_1m;
  if (payload.deploy_mode !== undefined) body.deploy_mode = payload.deploy_mode;
  if (payload.monthly_infra_cost !== undefined) {
    body.monthly_infra_cost = payload.monthly_infra_cost;
  }
  if (payload.one_time_train_cost !== undefined) {
    body.one_time_train_cost = payload.one_time_train_cost;
  }
  if (payload.task_type !== undefined) body.task_type = payload.task_type;
  return body;
}

function parseRoiCurrency(raw: string | null): RoiCurrency {
  if (raw === "USD") return "USD";
  return "CNY";
}

function parseRoiRecommendation(raw: string | null): RoiRecommendationType {
  if (raw === "recommend_finetune" || raw === "try_prompt_rag_first" || raw === "marginal_roi") {
    return raw;
  }
  return "marginal_roi";
}

/** 测算微调 ROI 与是否建议微调（POST /api/roi/estimate，纯计算接口）。 */
export async function estimateRoi(
  payload: RoiEstimatePayload,
  token: string,
): Promise<RoiEstimateResult> {
  const body = await postJsonWithoutIdempotency(
    "/roi/estimate",
    token,
    buildRoiRequestBody(payload),
  );
  const obj = asObject(body);
  if (!obj) throw new Error("ROI 测算响应不合法");
  return {
    currency: parseRoiCurrency(readString(obj, "currency")),
    recommendation: parseRoiRecommendation(readString(obj, "recommendation")),
    monthly_api_cost: readDecimalString(obj, "monthly_api_cost") ?? "0.00",
    monthly_self_hosted_cost: readDecimalString(obj, "monthly_self_hosted_cost") ?? "0.00",
    monthly_savings: readDecimalString(obj, "monthly_savings") ?? "0.00",
    one_time_train_cost: readDecimalString(obj, "one_time_train_cost") ?? "0.00",
    payback_days: readDecimalString(obj, "payback_days"),
    annual_net_savings: readDecimalString(obj, "annual_net_savings") ?? "0.00",
    reasons: stringRows(obj, "reasons"),
    suggested_baseline: readString(obj, "suggested_baseline") ?? "",
  };
}


// ------------------------------------------------ M2-B 双源模型拉取与公开数据集检索导入

export type ModelCacheInfo = {
  model_id: string;
  cached: boolean;
  source: string;
  path: string | null;
  revision: string | null;
  files: number;
  bytes: number;
  has_config: boolean;
};

export type FetchModelCacheOptions = {
  model_id?: string;
  source?: string;
  hf_id?: string;
};

export type ModelPullStartOptions = {
  model_id?: string;
  source?: "modelscope" | "hf";
  revision?: string;
  idempotencyKey?: string;
};

export type ModelPullStartResult = {
  job_id: string;
  status: string;
  kind: string;
  model_id: string;
  source: string;
  sse_url: string;
  replayed: boolean;
};


/** 只读查询工程目标模型缓存状态（GET /api/projects/{name}/models/cache）。 */
export async function fetchModelCache(
  name: string,
  token: string,
  opts: FetchModelCacheOptions = {},
): Promise<ModelCacheInfo> {
  const qs = buildQuery(
    { model_id: opts.model_id, source: opts.source, hf_id: opts.hf_id },
    { trim: true },
  );
  const body = await getJson(`/projects/${encodeURIComponent(name)}/models/cache${qs}`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("模型缓存响应不合法");
  return {
    model_id: readString(obj, "model_id") ?? opts.model_id ?? "",
    cached: obj.cached === true,
    source: readString(obj, "source") ?? opts.source ?? "",
    path: readString(obj, "path"),
    revision: readString(obj, "revision"),
    files: readFinite(obj, "files") ?? 0,
    bytes: readFinite(obj, "bytes") ?? 0,
    has_config: obj.has_config === true,
  };
}

/** 派发后台模型拉取任务（POST /api/projects/{name}/models/pull，支持 202 与 200 重放）。 */
export async function startModelPull(
  name: string,
  token: string,
  opts: ModelPullStartOptions = {},
): Promise<ModelPullStartResult> {
  const payload: JsonObject = {};
  if (opts.model_id !== undefined) payload.model_id = opts.model_id;
  if (opts.source !== undefined) payload.source = opts.source;
  if (opts.revision !== undefined) payload.revision = opts.revision;
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/models/pull`,
    token,
    payload,
    opts.idempotencyKey,
  );
  const obj = asObject(body);
  const jobId = obj ? readString(obj, "job_id") : null;
  if (!obj || jobId === null) throw new Error("模型拉取响应不合法");
  return {
    job_id: jobId,
    status: readString(obj, "status") ?? "",
    kind: readString(obj, "kind") ?? "",
    model_id: readString(obj, "model_id") ?? opts.model_id ?? "",
    source: readString(obj, "source") ?? opts.source ?? "",
    sse_url: readString(obj, "sse_url") ?? "",
    replayed: obj.replayed === true,
  };
}
