/** 纯校验、解析与净化助手：统一收口重复常量与结构守卫。 */

export const PROJECT_NAME_RE = /^[a-z][a-z0-9-]{1,38}$/;
export const ALLOWED_UPLOAD_EXTENSIONS = [".jsonl", ".json", ".csv", ".xlsx"] as const;
export const DEFAULT_MAX_CHAT_UPLOAD_BYTES = 100 * 1024 * 1024;
export const MAX_CHAT_UPLOAD_FILENAME_CHARS = 255;
export const MAX_CHAT_LINKS = 12;
export const MAX_CHAT_CARDS = 8;
export const MAX_CARD_ACTIONS = 8;
export const MAX_CARD_LINKS = 8;

export const ALLOWED_SCHEDULERS = [
  "linear",
  "cosine",
  "cosine_with_restarts",
  "polynomial",
  "constant",
  "constant_with_warmup",
] as const;

export const ALLOWED_METHODS = ["full", "lora", "qlora"] as const;
export const ALLOWED_PRECISIONS = ["bf16", "fp16"] as const;
export const ALLOWED_MODEL_SOURCES = ["modelscope", "hf", "local", "http"] as const;

export type ImportFormatValue = "jsonl" | "json" | "csv" | "xlsx";
export type DataTemplateFormat = "csv" | "jsonl" | "xlsx";

export type ConfigDraftInput = {
  readonly epochs?: number | null;
  readonly lr?: number | null;
  readonly batch_size?: number | null;
  readonly grad_accum?: number | null;
  readonly cutoff_len?: number | null;
  readonly lora_rank?: number | null;
  readonly lora_alpha?: number | null;
  readonly warmup_ratio?: number | null;
  readonly scheduler?: string | null;
  readonly method?: string | null;
  readonly precision?: string | null;
  readonly model_id?: string | null;
  readonly model_source?: string | null;
};

export type ArchiveHint = {
  allowed: boolean;
  reason: string;
};

export type SeedDraftItem = {
  id?: string;
  input: string;
};

export type ParseSeedLinesResult = {
  seeds: SeedDraftItem[];
  errors: string[];
};

export type DistillProgress = {
  completed: number;
  total: number;
  done: number;
  failed: number;
  cached: number;
};

export type ModelPullProgress = {
  modelId: string | null;
  source: string | null;
  bytesDone: number | null;
  bytesTotal: number | null;
  percent: number | null;
  speedBps: number | null;
  etaS: number | null;
  filesDone: number | null;
  filesTotal: number | null;
  currentFile: string | null;
};

export type DeepLinkView = "home" | "workspace" | "playground" | "chat" | "doctor";
export type DeepLinkStep = "step-1" | "step-2" | "step-3" | "step-4" | "step-5";
export type DeepLinkSubview =
  | "data_lab"
  | "synth"
  | "public_hub"
  | "model_config"
  | "recommend"
  | "eval"
  | "export"
  | "code"
  | "logs"
  | "series";

export type ChatCardActionKind = "send_message" | "deep_link" | "open_upload" | "reopen";

export type ChatCardKind =
  | "upload_data"
  | "data_branch"
  | "selector_summary"
  | "target_picker"
  | "post_train"
  | "export_summary"
  | "eval_summary"
  | "playground_status"
  | "logs_excerpt"
  | "diagnose_summary";

export type DeepLinkSpec = {
  view: DeepLinkView;
  project?: string | null;
  step?: DeepLinkStep | null;
  subview?: DeepLinkSubview | null;
  job_id?: string | null;
  report_ref?: string | null;
  label?: string | null;
};

export type ChatCardAction = {
  id: string;
  label: string;
  kind: ChatCardActionKind;
  text?: string | null;
  link?: DeepLinkSpec | null;
};

export type ChatCardSpec = {
  kind: ChatCardKind;
  title: string;
  summary: string;
  payload: Record<string, unknown>;
  actions: ChatCardAction[];
  links: DeepLinkSpec[];
};

export type UploadValidationResult =
  | { ok: true; ext: string }
  | { ok: false; reason: string };

const CUTOFF_MULTIPLE = 64;
const MAX_MODEL_ID_LEN = 256;
const MAX_REPORT_REF_LEN = 256;
const MAX_LABEL_LEN = 40;
const MAX_CARD_TITLE_LEN = 80;
const MAX_CARD_SUMMARY_LEN = 300;
const MAX_ACTION_ID_LEN = 48;
const MAX_ACTION_LABEL_LEN = 24;
const MAX_ACTION_TEXT_LEN = 500;
const PROGRESS_PREFIX = "[distill-progress] ";
const PROGRESS_FIELDS = ["completed", "total", "done", "failed", "cached"] as const;
const MODEL_PULL_PROGRESS_EVENT = "model.pull.progress";
const LICENSE_UNKNOWN = "unknown";
const MIN_PORT = 1;
const MAX_PORT = 65535;

const JOB_ID_RE = /^[A-Za-z0-9._-]{1,64}$/;
const REPORT_REF_RE = /^[A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+)*$/;
const ALIAS_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$/;
const PORT_RE = /^[0-9]{1,5}$/;
const SSH_PREFIX_RE = /^\s*ssh\s+/i;
const SSH_PORT_FLAG_RE = /(?:^|\s)-p\s+\d+(?:\s|$)/;
const SINGLE_USER_HOST_RE = /^[^\s@]+@[^\s@:]+(?::\d{1,5})?$/;
const COMPOSITE_SPLIT_RE = /[,;/+|]|\s+(?:and|or)\s+/i;
const GPL3_RE = /^(?:gnu-)?(a|l)?gpl-?v?3(?:\.0)?(?:-(?:only|or-later)|\+)?$/;
const CC_BY_NC_SHORT_RE = /^(cc-by-nc-(?:(?:sa|nd)-)?[1-4])$/;

const ARCHIVE_EXCLUDED_DIRS = new Set([
  ".git",
  ".venv",
  "__pycache__",
  "datasets",
  "artifacts",
  "experiments",
  "reports",
  "cache",
  "state",
]);
const ARCHIVE_EXCLUDED_PREFIXES = ["distill/cache", "distill/traces", "distill/reports"];
const ARCHIVE_SECRET_NAMES = new Set(["secrets.json", ".env"]);
const ARCHIVE_SECRET_SUFFIXES = [".pem", ".key"];

// 与 src/ftflow/agent/dataset_hub.py 中的 LICENSE_DENY 保持镜像，仅供前端预览提示；最终准入以后端为准。
const LICENSE_DENY: ReadonlySet<string> = new Set([
  "cc-by-nc",
  "cc-by-nc-1.0",
  "cc-by-nc-2.0",
  "cc-by-nc-3.0",
  "cc-by-nc-4.0",
  "cc-by-nc-sa-1.0",
  "cc-by-nc-sa-2.0",
  "cc-by-nc-sa-3.0",
  "cc-by-nc-sa-4.0",
  "cc-by-nc-nd-1.0",
  "cc-by-nc-nd-2.0",
  "cc-by-nc-nd-3.0",
  "cc-by-nc-nd-4.0",
  "research-only",
  "non-commercial",
  "gpl-3.0",
  "agpl-3.0",
  "lgpl-3.0",
  "proprietary",
]);

const LICENSE_ALIASES: Readonly<Record<string, string>> = {
  noncommercial: "non-commercial",
  researchonly: "research-only",
};

const DEEP_LINK_VIEWS: ReadonlySet<string> = new Set([
  "home",
  "workspace",
  "playground",
  "chat",
  "doctor",
]);
const DEEP_LINK_STEPS: ReadonlySet<string> = new Set([
  "step-1",
  "step-2",
  "step-3",
  "step-4",
  "step-5",
]);
const DEEP_LINK_SUBVIEWS: ReadonlySet<string> = new Set([
  "data_lab",
  "synth",
  "public_hub",
  "model_config",
  "recommend",
  "eval",
  "export",
  "code",
  "logs",
  "series",
]);
const CHAT_CARD_KINDS: ReadonlySet<string> = new Set([
  "upload_data",
  "data_branch",
  "selector_summary",
  "target_picker",
  "post_train",
  "export_summary",
  "eval_summary",
  "playground_status",
  "logs_excerpt",
  "diagnose_summary",
]);
const CHAT_CARD_ACTION_KINDS: ReadonlySet<string> = new Set([
  "send_message",
  "deep_link",
  "open_upload",
  "reopen",
]);

/** 判断值是否为非数组普通对象。 */
export function asPlainObject(value: unknown): Record<string, unknown> | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  return value as Record<string, unknown>;
}

/** 检查字符串是否包含 ASCII 控制字符（< 0x20 或 0x7f）。 */
export function hasControlChars(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
}

/** 校验上传文件名后缀是否在白名单内（含 .xlsx）。 */
export function hasAllowedUploadExtension(filename: string): boolean {
  const lower = filename.trim().toLowerCase();
  return ALLOWED_UPLOAD_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

/** 将服务端返回的 format 字符串收窄为合法导入格式枚举。 */
export function asImportFormat(raw: string): ImportFormatValue | null {
  if (raw === "jsonl" || raw === "json" || raw === "csv" || raw === "xlsx") return raw;
  return null;
}

function checkIntRange(
  value: number | null | undefined,
  label: string,
  min: number,
  max: number,
): string | null {
  if (value === undefined || value === null) return null;
  if (typeof value !== "number" || !Number.isInteger(value)) {
    return `${label} 必须是整数`;
  }
  if (value < min || value > max) {
    return `${label} 必须在 ${min} 到 ${max} 之间`;
  }
  return null;
}

function checkFloatRange(
  value: number | null | undefined,
  label: string,
  min: number,
  max: number,
): string | null {
  if (value === undefined || value === null) return null;
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return `${label} 必须是有限数字`;
  }
  if (value < min || value > max) {
    return `${label} 必须在 ${min} 到 ${max} 之间`;
  }
  return null;
}

function isSafeHubId(modelId: string): boolean {
  if (!modelId || hasControlChars(modelId) || /\s/.test(modelId)) return false;
  if (modelId.includes("\\") || modelId.startsWith("/") || modelId.startsWith("~")) return false;
  return !modelId.split("/").includes("..");
}

function checkModelFields(draft: ConfigDraftInput): string | null {
  if (draft.model_id !== undefined && draft.model_id !== null) {
    if (hasControlChars(draft.model_id)) return "model_id 不能包含控制字符";
    if (draft.model_id.length > MAX_MODEL_ID_LEN) {
      return `model_id 长度必须在 1 到 ${MAX_MODEL_ID_LEN} 个字符之间`;
    }
    const trimmed = draft.model_id.trim();
    if (trimmed.length < 1) {
      return `model_id 长度必须在 1 到 ${MAX_MODEL_ID_LEN} 个字符之间`;
    }
    if (draft.model_source !== "local" && !isSafeHubId(trimmed)) {
      return `非法的 Hub model_id：${trimmed}`;
    }
  }
  if (
    draft.model_source !== undefined &&
    draft.model_source !== null &&
    !ALLOWED_MODEL_SOURCES.some((item) => item === draft.model_source)
  ) {
    return `不支持的模型来源：${draft.model_source}`;
  }
  if (
    draft.method !== undefined &&
    draft.method !== null &&
    !ALLOWED_METHODS.some((item) => item === draft.method)
  ) {
    return `不支持的微调方法：${draft.method}`;
  }
  if (
    draft.precision !== undefined &&
    draft.precision !== null &&
    !ALLOWED_PRECISIONS.some((item) => item === draft.precision)
  ) {
    return `不支持的训练精度：${draft.precision}`;
  }
  return null;
}

/** 校验可视化配置草稿（与后端 PUT /api/projects/{name}/config 边界一致）。 */
export function validateConfigDraft(draft: ConfigDraftInput): string | null {
  const err =
    checkIntRange(draft.epochs, "训练轮数 epochs", 1, 20) ??
    checkFloatRange(draft.lr, "学习率 lr", 1e-7, 1e-2) ??
    checkIntRange(draft.batch_size, "批大小 batch_size", 1, 64) ??
    checkIntRange(draft.grad_accum, "梯度累积 grad_accum", 1, 128) ??
    checkIntRange(draft.cutoff_len, "最大序列长度 cutoff_len", 128, 32768) ??
    checkIntRange(draft.lora_rank, "LoRA rank", 1, 256) ??
    checkIntRange(draft.lora_alpha, "LoRA alpha", 1, 512) ??
    checkFloatRange(draft.warmup_ratio, "预热比例 warmup_ratio", 0, 0.5) ??
    checkModelFields(draft);
  if (err !== null) return err;
  if (
    draft.cutoff_len !== undefined &&
    draft.cutoff_len !== null &&
    draft.cutoff_len % CUTOFF_MULTIPLE !== 0
  ) {
    return `最大序列长度 cutoff_len 必须是 ${CUTOFF_MULTIPLE} 的倍数`;
  }
  if (
    draft.scheduler !== undefined &&
    draft.scheduler !== null &&
    !ALLOWED_SCHEDULERS.some((item) => item === draft.scheduler)
  ) {
    return `不支持的学习率调度器：${draft.scheduler}`;
  }
  return null;
}

/** POSIX 单引号转义本地 CLI 参数，阻断任何 shell 元字符注入与空字节。 */
export function sanitizeLocalCliArg(value: string): string {
  const cleaned = value.replace(/\0/g, "");
  return `'${cleaned.replace(/'/g, "'\\''")}'`;
}

/** 判断相对路径是否属于工程骨架 ZIP（排除数据、权重、运行状态与凭据文件）。 */
export function isArchiveAllowedHint(relPath: string): ArchiveHint {
  const normalized = relPath.replace(/\\/g, "/").replace(/^(\.\/)+/, "").replace(/^\/+/, "");
  if (!normalized || normalized.includes("\0")) {
    return { allowed: false, reason: "路径为空或包含非法空字节，已排除。" };
  }
  const parts = normalized.split("/").filter((part) => part !== "" && part !== ".");
  if (parts.length === 0 || parts.includes("..")) {
    return { allowed: false, reason: "包含越界路径段（..），已排除。" };
  }
  const joined = parts.join("/");
  const base = parts[parts.length - 1].toLowerCase();
  if (ARCHIVE_EXCLUDED_PREFIXES.some((prefix) => joined === prefix || joined.startsWith(`${prefix}/`))) {
    return { allowed: false, reason: "属于蒸馏缓存、轨迹或报告目录，不会打包进骨架 ZIP。" };
  }
  if (parts.slice(0, -1).some((part) => ARCHIVE_EXCLUDED_DIRS.has(part))) {
    return { allowed: false, reason: "属于数据、权重、产物或运行状态目录，不会打包进骨架 ZIP。" };
  }
  if (
    ARCHIVE_SECRET_NAMES.has(base) ||
    base.startsWith(".env.") ||
    ARCHIVE_SECRET_SUFFIXES.some((suffix) => base.endsWith(suffix))
  ) {
    return { allowed: false, reason: "属于敏感凭据或私钥文件，已强制排除。" };
  }
  if (base === ".ds_store" || base.endsWith(".pyc") || base.endsWith(".ftflow-new")) {
    return { allowed: false, reason: "属于临时或平台生成辅助文件，已排除。" };
  }
  return { allowed: true, reason: "属于可独立交付的工程骨架代码或配置，可打入骨架 ZIP。" };
}

function parseJsonSeedLine(
  trimmed: string,
  lineNo: number,
  seenIds: Set<string>,
): { seed?: SeedDraftItem; error?: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return { error: `第 ${lineNo} 行：JSON 格式无效` };
  }
  const obj = asPlainObject(parsed);
  if (!obj) {
    return { error: `第 ${lineNo} 行：必须是 JSON 对象` };
  }
  const rawInput = obj.input;
  if (typeof rawInput !== "string" || !rawInput.trim() || rawInput.includes("\0")) {
    return { error: `第 ${lineNo} 行：input 必须是非空字符串且不含空字节` };
  }
  const rawId = obj.id;
  if (rawId !== undefined && rawId !== null) {
    if (typeof rawId !== "string" || rawId.includes("\0")) {
      return { error: `第 ${lineNo} 行：id 必须是字符串且不含空字节` };
    }
    const cleanId = rawId.trim();
    if (cleanId) {
      if (seenIds.has(cleanId)) {
        return { error: `第 ${lineNo} 行：id 重复（${cleanId}）` };
      }
      seenIds.add(cleanId);
      return { seed: { id: cleanId, input: rawInput.trim() } };
    }
  }
  return { seed: { input: rawInput.trim() } };
}

/** 解析蒸馏种子输入文本（支持纯文本行与 JSONL 对象行）。 */
export function parseSeedLines(raw: string): ParseSeedLinesResult {
  const seeds: SeedDraftItem[] = [];
  const errors: string[] = [];
  const seenIds = new Set<string>();
  const lines = (raw ?? "").split(/\r?\n/);
  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = lines[i].trim();
    if (!trimmed) continue;
    const lineNo = i + 1;
    if (trimmed.startsWith("{")) {
      const result = parseJsonSeedLine(trimmed, lineNo, seenIds);
      if (result.error) errors.push(result.error);
      else if (result.seed) seeds.push(result.seed);
      continue;
    }
    if (trimmed.includes("\0")) {
      errors.push(`第 ${lineNo} 行：文本不能包含空字节`);
      continue;
    }
    seeds.push({ input: trimmed });
  }
  return { seeds, errors };
}

function isNonNegativeInt(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0;
}

function parseProgressLine(line: string): DistillProgress | null {
  const idx = line.indexOf(PROGRESS_PREFIX);
  if (idx < 0) return null;
  const jsonPart = line.slice(idx + PROGRESS_PREFIX.length).trim();
  if (!jsonPart) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonPart);
  } catch {
    return null;
  }
  const obj = asPlainObject(parsed);
  if (!obj) return null;
  for (const field of PROGRESS_FIELDS) {
    if (!isNonNegativeInt(obj[field])) return null;
  }
  return {
    completed: obj.completed as number,
    total: obj.total as number,
    done: obj.done as number,
    failed: obj.failed as number,
    cached: obj.cached as number,
  };
}

/** 从蒸馏日志文本尾部提取最新进度快照。 */
export function extractLatestProgress(logText: string): DistillProgress | null {
  if (!logText) return null;
  const lines = logText.split(/\r?\n/);
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    const match = parseProgressLine(lines[i]);
    if (match) return match;
  }
  return null;
}

function canonicalizeValue(value: unknown, seen: WeakSet<object>): unknown {
  if (value === null || typeof value !== "object") return value;
  if (seen.has(value)) return "[Circular]";
  seen.add(value);
  try {
    if (Array.isArray(value)) {
      return value.map((item) => canonicalizeValue(item, seen));
    }
    const record = value as Record<string, unknown>;
    const sorted: Record<string, unknown> = {};
    for (const key of Object.keys(record).sort()) {
      const next = record[key];
      if (next !== undefined) sorted[key] = canonicalizeValue(next, seen);
    }
    return sorted;
  } finally {
    seen.delete(value);
  }
}

/** 生成规范化的幂等载荷键。 */
export function buildPayloadKey(action: string, payload: unknown): string {
  const seen = new WeakSet<object>();
  return `${action}:${JSON.stringify(canonicalizeValue(payload, seen))}`;
}

function readFiniteNumber(obj: Record<string, unknown>, key: string): number | null {
  const value = obj[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function readOptionalString(obj: Record<string, unknown>, key: string): string | null {
  const value = obj[key];
  return typeof value === "string" ? value : null;
}

/** 解析 model.pull.progress 事件载荷。 */
export function parseModelPullProgress(eventName: string, data: unknown): ModelPullProgress | null {
  if (eventName !== MODEL_PULL_PROGRESS_EVENT) return null;
  const obj = asPlainObject(data);
  if (!obj) return null;
  return {
    modelId: readOptionalString(obj, "model_id"),
    source: readOptionalString(obj, "source"),
    bytesDone: readFiniteNumber(obj, "bytes_done"),
    bytesTotal: readFiniteNumber(obj, "bytes_total"),
    percent: readFiniteNumber(obj, "percent"),
    speedBps: readFiniteNumber(obj, "speed_bps"),
    etaS: readFiniteNumber(obj, "eta_s"),
    filesDone: readFiniteNumber(obj, "files_done"),
    filesTotal: readFiniteNumber(obj, "files_total"),
    currentFile: readOptionalString(obj, "current_file"),
  };
}

function normalizeLicenseToken(part: string): string {
  let token = part.trim().toLowerCase();
  if (token.startsWith("license:")) {
    token = token.slice("license:".length).trim();
  }
  token = token.replace(/[\s_]+/g, "-").replace(/-{2,}/g, "-").replace(/^-+|-+$/g, "");
  if (!token) return "";
  if (Object.prototype.hasOwnProperty.call(LICENSE_ALIASES, token)) {
    return LICENSE_ALIASES[token];
  }
  const gplMatch = GPL3_RE.exec(token);
  if (gplMatch !== null) return `${gplMatch[1] ?? ""}gpl-3.0`;
  const ccMatch = CC_BY_NC_SHORT_RE.exec(token);
  if (ccMatch !== null) return `${ccMatch[1]}.0`;
  return token;
}

function collectLicenseTokens(raw: unknown, out: string[]): void {
  if (raw === null || raw === undefined || typeof raw === "boolean") return;
  if (Array.isArray(raw)) {
    for (const item of raw) collectLicenseTokens(item, out);
    return;
  }
  if (raw instanceof Set) {
    for (const item of raw) collectLicenseTokens(item, out);
    return;
  }
  if (typeof raw !== "string") return;
  const cleaned = raw.replace(/[()]/g, " ");
  for (const part of cleaned.split(COMPOSITE_SPLIT_RE)) {
    const norm = normalizeLicenseToken(part);
    if (norm && !out.includes(norm)) out.push(norm);
  }
}

/** 归一化数据集许可证标签（仅供前端展示与预检）。 */
export function normalizeLicenseClient(raw: unknown): string[] {
  const tokens: string[] = [];
  collectLicenseTokens(raw, tokens);
  return tokens.length > 0 ? tokens : [LICENSE_UNKNOWN];
}

/** 仅作前端预览提示；许可证拦截的权威门禁在后端 dataset_hub.is_denied_license。 */
export function isLicenseDeniedClient(raw: unknown): boolean {
  return normalizeLicenseClient(raw).some((token) => LICENSE_DENY.has(token));
}

/** 判断来源是否支持平台直接拉取模型。 */
export function isPullableSource(source: string): source is "modelscope" | "hf" {
  return source === "modelscope" || source === "hf";
}

function isSafeReportRef(value: unknown): value is string {
  if (typeof value !== "string" || value.length === 0 || value.length > MAX_REPORT_REF_LEN) {
    return false;
  }
  if (!REPORT_REF_RE.test(value)) return false;
  return value.split("/").every((seg) => seg !== "." && seg !== "..");
}

function readOptionalLinkField(
  obj: Record<string, unknown>,
  key: string,
  check: (value: unknown) => boolean,
): { ok: true; value: string | undefined } | { ok: false } {
  const raw = obj[key];
  if (raw === undefined || raw === null) return { ok: true, value: undefined };
  if (!check(raw)) return { ok: false };
  return { ok: true, value: raw as string };
}

/** 校验站内延迟深链（与 core/chat.py DeepLink 同口径），拒绝外链与路径穿越。 */
export function validateDeepLink(raw: unknown): DeepLinkSpec | null {
  const obj = asPlainObject(raw);
  if (!obj || typeof obj.view !== "string" || !DEEP_LINK_VIEWS.has(obj.view)) return null;
  const step = readOptionalLinkField(obj, "step", (v) => typeof v === "string" && DEEP_LINK_STEPS.has(v));
  const subview = readOptionalLinkField(obj, "subview", (v) => typeof v === "string" && DEEP_LINK_SUBVIEWS.has(v));
  const project = readOptionalLinkField(obj, "project", (v) => typeof v === "string" && PROJECT_NAME_RE.test(v));
  const jobId = readOptionalLinkField(obj, "job_id", (v) => typeof v === "string" && JOB_ID_RE.test(v));
  const reportRef = readOptionalLinkField(obj, "report_ref", isSafeReportRef);
  const label = readOptionalLinkField(obj, "label", (v) => typeof v === "string" && v.length <= MAX_LABEL_LEN);
  if (!step.ok || !subview.ok || !project.ok || !jobId.ok || !reportRef.ok || !label.ok) return null;
  return {
    view: obj.view as DeepLinkView,
    ...(project.value !== undefined ? { project: project.value } : {}),
    ...(step.value !== undefined ? { step: step.value as DeepLinkStep } : {}),
    ...(subview.value !== undefined ? { subview: subview.value as DeepLinkSubview } : {}),
    ...(jobId.value !== undefined ? { job_id: jobId.value } : {}),
    ...(reportRef.value !== undefined ? { report_ref: reportRef.value } : {}),
    ...(label.value !== undefined ? { label: label.value } : {}),
  };
}

/** 解析并过滤合法深链（默认最多 12 条）。 */
export function parseChatLinks(raw: unknown, maxItems = MAX_CHAT_LINKS): DeepLinkSpec[] {
  if (!Array.isArray(raw)) return [];
  const out: DeepLinkSpec[] = [];
  for (const item of raw) {
    const link = validateDeepLink(item);
    if (link !== null) out.push(link);
    if (out.length >= maxItems) break;
  }
  return out;
}

function parseCardAction(raw: unknown): ChatCardAction | null {
  const obj = asPlainObject(raw);
  if (!obj) return null;
  const id = obj.id;
  const label = obj.label;
  const kind = obj.kind;
  if (typeof id !== "string" || id.length < 1 || id.length > MAX_ACTION_ID_LEN) return null;
  if (typeof label !== "string" || label.length < 1 || label.length > MAX_ACTION_LABEL_LEN) return null;
  if (typeof kind !== "string" || !CHAT_CARD_ACTION_KINDS.has(kind)) return null;
  const rawText = obj.text;
  if (rawText !== undefined && rawText !== null && (typeof rawText !== "string" || rawText.length > MAX_ACTION_TEXT_LEN)) {
    return null;
  }
  const text = typeof rawText === "string" ? rawText : undefined;
  const hasLink = obj.link !== undefined && obj.link !== null;
  const link = hasLink ? validateDeepLink(obj.link) : undefined;
  if (hasLink && link === null) return null;
  if (kind === "send_message" && (!text || !text.trim())) return null;
  if (kind === "deep_link" && !link) return null;
  return {
    id,
    label,
    kind: kind as ChatCardActionKind,
    ...(text !== undefined ? { text } : {}),
    ...(link ? { link } : {}),
  };
}

/** 运行时校验单张结构化嵌入卡片。 */
export function parseChatCard(raw: unknown): ChatCardSpec | null {
  const obj = asPlainObject(raw);
  if (!obj || typeof obj.kind !== "string" || !CHAT_CARD_KINDS.has(obj.kind)) return null;
  const title = obj.title;
  if (typeof title !== "string" || title.length < 1 || title.length > MAX_CARD_TITLE_LEN || !title.trim()) {
    return null;
  }
  const rawSummary = obj.summary;
  if (rawSummary !== undefined && rawSummary !== null && (typeof rawSummary !== "string" || rawSummary.length > MAX_CARD_SUMMARY_LEN)) {
    return null;
  }
  const rawPayload = obj.payload;
  const payload = rawPayload === undefined || rawPayload === null ? {} : asPlainObject(rawPayload);
  if (!payload) return null;
  const actions: ChatCardAction[] = [];
  if (Array.isArray(obj.actions)) {
    for (const item of obj.actions) {
      const action = parseCardAction(item);
      if (action !== null) actions.push(action);
      if (actions.length >= MAX_CARD_ACTIONS) break;
    }
  }
  return {
    kind: obj.kind as ChatCardKind,
    title,
    summary: typeof rawSummary === "string" ? rawSummary : "",
    payload,
    actions,
    links: parseChatLinks(obj.links, MAX_CARD_LINKS),
  };
}

/** 解析并过滤最多 8 张结构化嵌入卡片。 */
export function parseChatCards(raw: unknown): ChatCardSpec[] {
  if (!Array.isArray(raw)) return [];
  const out: ChatCardSpec[] = [];
  for (const item of raw) {
    const card = parseChatCard(item);
    if (card !== null) out.push(card);
    if (out.length >= MAX_CHAT_CARDS) break;
  }
  return out;
}

/** 上传前校验文件名与字节大小（与后端上传白名单对齐）。 */
export function validateUploadCandidate(
  fileName: string,
  sizeBytes: number,
  maxBytes = DEFAULT_MAX_CHAT_UPLOAD_BYTES,
): UploadValidationResult {
  if (typeof fileName !== "string") return { ok: false, reason: "文件名不合法" };
  const trimmed = fileName.trim();
  if (!trimmed || trimmed === "." || trimmed === "..") {
    return { ok: false, reason: "文件名不能为空" };
  }
  if (trimmed.length > MAX_CHAT_UPLOAD_FILENAME_CHARS) {
    return { ok: false, reason: "文件名过长（最多 255 个字符）" };
  }
  if (
    fileName.includes("..") ||
    fileName.includes("/") ||
    fileName.includes("\\") ||
    hasControlChars(fileName)
  ) {
    return { ok: false, reason: "文件名包含非法字符" };
  }
  const dotIdx = trimmed.lastIndexOf(".");
  const ext = dotIdx > 0 ? trimmed.slice(dotIdx).toLowerCase() : "";
  if (!(ALLOWED_UPLOAD_EXTENSIONS as readonly string[]).includes(ext)) {
    return { ok: false, reason: "仅支持 .jsonl / .json / .csv / .xlsx 格式" };
  }
  if (typeof maxBytes !== "number" || !Number.isFinite(maxBytes) || maxBytes <= 0) {
    return { ok: false, reason: "上传大小上限配置不合法" };
  }
  if (typeof sizeBytes !== "number" || !Number.isFinite(sizeBytes) || sizeBytes <= 0) {
    return { ok: false, reason: "文件为空或大小不合法" };
  }
  if (sizeBytes > maxBytes) {
    return { ok: false, reason: `文件超过上限（最大 ${Math.floor(maxBytes / (1024 * 1024))} MiB）` };
  }
  return { ok: true, ext };
}

/** 校验远程目标别名，返回去首尾空白后的别名或 null。 */
export function validateAlias(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.startsWith("-") || trimmed.startsWith(".")) return null;
  return ALIAS_RE.test(trimmed) ? trimmed : null;
}

/** 校验 SSH 端口号，仅接受 ASCII 数字且范围为 1..65535。 */
export function validatePort(raw: string): number | null {
  const trimmed = raw.trim();
  if (!PORT_RE.test(trimmed)) return null;
  const port = Number(trimmed);
  return port >= MIN_PORT && port <= MAX_PORT ? port : null;
}

/** 判断输入文本是否像完整的 ssh 命令或 user@host 目标串。 */
export function looksLikeSshCommand(raw: string): boolean {
  const trimmed = raw.trim();
  if (!trimmed) return false;
  if (SSH_PREFIX_RE.test(trimmed)) return true;
  if (SSH_PORT_FLAG_RE.test(trimmed) && trimmed.includes("@")) return true;
  return !trimmed.includes("\n") && SINGLE_USER_HOST_RE.test(trimmed);
}
