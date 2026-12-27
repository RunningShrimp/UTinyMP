/** M2-B 双源模型拉取与公开数据集检索导入纯逻辑助手：严格零 import、仅用 Node 22 可擦除 TS 语法。 */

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

const BYTES_UNIT_BASE = 1024;
const BYTE_UNITS = ["B", "KB", "MB", "GB", "TB"] as const;
const SECONDS_PER_MINUTE = 60;
const SECONDS_PER_HOUR = 3600;
const PERCENT_MIN = 0;
const PERCENT_MAX = 100;
const PERCENT_SCALE = 10;
const MODEL_PULL_PROGRESS_EVENT = "model.pull.progress";
const LICENSE_UNKNOWN = "unknown";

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

const COMPOSITE_SPLIT_RE = /[,;/+|]|\s+(?:and|or)\s+/i;
const GPL3_RE = /^(?:gnu-)?(a|l)?gpl-?v?3(?:\.0)?(?:-(?:only|or-later)|\+)?$/;
const CC_BY_NC_SHORT_RE = /^(cc-by-nc-(?:(?:sa|nd)-)?[1-4])$/;
const LICENSE_ALIASES: Readonly<Record<string, string>> = {
  noncommercial: "non-commercial",
  researchonly: "research-only",
};

const HUB_SOURCE_LABELS: Readonly<Record<string, string>> = {
  modelscope: "ModelScope（魔搭）",
  hf: "HuggingFace",
  local: "本地路径",
  http: "HTTP 链接",
  opendatalab: "OpenDataLab",
  kaggle: "Kaggle",
};

function readFiniteNumber(obj: Record<string, unknown>, key: string): number | null {
  const value = obj[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function readOptionalString(obj: Record<string, unknown>, key: string): string | null {
  const value = obj[key];
  return typeof value === "string" ? value : null;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) return "-";
  let value = bytes;
  let unitIdx = 0;
  while (value >= BYTES_UNIT_BASE && unitIdx < BYTE_UNITS.length - 1) {
    value /= BYTES_UNIT_BASE;
    unitIdx += 1;
  }
  return unitIdx === 0
    ? `${Math.round(value)} ${BYTE_UNITS[unitIdx]}`
    : `${value.toFixed(1)} ${BYTE_UNITS[unitIdx]}`;
}

export function formatSpeed(bps: number | null | undefined): string {
  if (typeof bps !== "number" || !Number.isFinite(bps) || bps <= 0) return "-";
  return `${formatBytes(bps)}/s`;
}

export function formatEta(seconds: number | null | undefined): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return "-";
  const total = Math.round(seconds);
  if (total < SECONDS_PER_MINUTE) return `${total} 秒`;
  if (total < SECONDS_PER_HOUR) {
    const mins = Math.floor(total / SECONDS_PER_MINUTE);
    const rem = total % SECONDS_PER_MINUTE;
    return rem === 0 ? `${mins} 分` : `${mins} 分 ${rem} 秒`;
  }
  const hours = Math.floor(total / SECONDS_PER_HOUR);
  const mins = Math.floor((total % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE);
  return `${hours} 小时 ${mins} 分`;
}

export function clampProgressPercent(pct: number | null | undefined): number {
  if (typeof pct !== "number" || !Number.isFinite(pct) || pct <= PERCENT_MIN) {
    return PERCENT_MIN;
  }
  if (pct >= PERCENT_MAX) return PERCENT_MAX;
  return Math.round(pct * PERCENT_SCALE) / PERCENT_SCALE;
}

export function parseModelPullProgress(eventName: string, data: unknown): ModelPullProgress | null {
  if (eventName !== MODEL_PULL_PROGRESS_EVENT) return null;
  if (typeof data !== "object" || data === null || Array.isArray(data)) return null;
  const obj = data as Record<string, unknown>;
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

export function normalizeLicenseClient(raw: unknown): string[] {
  const tokens: string[] = [];
  collectLicenseTokens(raw, tokens);
  return tokens.length > 0 ? tokens : [LICENSE_UNKNOWN];
}

/** 仅作前端预览提示；许可证拦截的权威门禁在后端 dataset_hub.is_denied_license。 */
export function isLicenseDeniedClient(raw: unknown): boolean {
  return normalizeLicenseClient(raw).some((token) => LICENSE_DENY.has(token));
}

export function hubSourceLabel(source: string): string {
  if (Object.prototype.hasOwnProperty.call(HUB_SOURCE_LABELS, source)) {
    return HUB_SOURCE_LABELS[source];
  }
  return source || "未知来源";
}

export function isPullableSource(source: string): source is "modelscope" | "hf" {
  return source === "modelscope" || source === "hf";
}
