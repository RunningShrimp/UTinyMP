/** M1-C 前端纯逻辑助手：严格零 import、仅用 Node 22 可擦除 TS 语法。 */

export const ALLOWED_UPLOAD_EXTENSIONS = [".jsonl", ".json", ".csv", ".xlsx"] as const;

export type ImportFormatValue = "jsonl" | "json" | "csv" | "xlsx";

export type DataTemplateFormat = "csv" | "jsonl" | "xlsx";

export type TemplateFormatItem = {
  readonly fmt: DataTemplateFormat;
  readonly label: string;
};

export type ReadinessTone = "ok" | "warn" | "bad";

export type ReadinessMeta = {
  readonly label: string;
  readonly tone: ReadinessTone;
};

export type ReadinessBadge = ReadinessMeta & {
  readonly cssClass: ReadinessTone;
};

export const CATALOG_SERIES = ["Qwen", "DeepSeek", "Llama", "Gemma", "GLM"] as const;
export const CATALOG_TIERS = ["tiny", "small", "medium", "large"] as const;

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

export const PRESET_NOTE = "预设仅调整轮次、上下文与 LoRA 参数，不会静默替换当前基座模型。";

const TEMPLATE_FORMATS: readonly TemplateFormatItem[] = [
  { fmt: "xlsx", label: "下载 Excel 模板 (.xlsx)" },
  { fmt: "csv", label: "下载 CSV 模板 (.csv)" },
  { fmt: "jsonl", label: "下载 JSONL 模板 (.jsonl)" },
];

const TIER_LABELS: Readonly<Record<string, string>> = {
  tiny: "超轻量",
  small: "轻量甜点",
  medium: "主流中型",
  large: "高阶大型",
};

const PRESET_LABELS: Readonly<Record<string, string>> = {
  speed: "速度优先",
  balanced: "平衡推荐",
  quality: "效果优先",
};

const PRESET_DESCRIPTIONS: Readonly<Record<string, string>> = {
  speed: "缩短轮次与上下文并减小 LoRA rank，适合快速试跑验证。",
  balanced: "采用硬件感知默认推荐配置，兼顾训练速度与稳定效果。",
  quality: "增加训练轮次与 LoRA rank 并适度放长上下文，追求更稳效果。",
};

const CUTOFF_MULTIPLE = 64;
const MAX_MODEL_ID_LEN = 256;

export type CatalogFilterItem = {
  readonly id: string;
  readonly hf_id?: string | null;
  readonly series: string;
  readonly family: string;
  readonly tier: string;
  readonly summary?: string;
};

export type PresetMeta = {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly note: string;
};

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

export type HeadroomFormat = {
  readonly label: string;
  readonly ratio: number;
  readonly tone: ReadinessTone;
};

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

/** 返回可下载的数据模板清单。 */
export function templateFormats(): readonly TemplateFormatItem[] {
  return TEMPLATE_FORMATS;
}

/** 将样本就绪度状态映射为中文标签与语义色调。 */
export function readinessMeta(status: string): ReadinessMeta {
  if (status === "ready") return { label: "样本充足", tone: "ok" };
  if (status === "low") return { label: "样本偏少", tone: "warn" };
  return { label: "不足 3 条（无法切分）", tone: "bad" };
}

/** 兼容对象或状态字符串的就绪度徽标辅助。 */
export function readinessBadge(
  input: string | { readonly status?: string | null } | null | undefined,
): ReadinessBadge {
  const status = typeof input === "string" ? input : (input?.status ?? "blocked");
  const meta = readinessMeta(status);
  return { label: meta.label, tone: meta.tone, cssClass: meta.tone };
}

/** 将模型参数量档位映射为中文说明。 */
export function catalogTierLabel(tier: string): string {
  return TIER_LABELS[tier] ?? tier;
}

/** 按系列、档位与关键字过滤五系列模型目录（纯函数）。 */
export function filterCatalogModels<T extends CatalogFilterItem>(
  models: readonly T[],
  series: string,
  tier: string,
  query: string,
): T[] {
  const seriesKey = series.trim().toLowerCase();
  const tierKey = tier.trim().toLowerCase();
  const needle = query.trim().toLowerCase();
  return models.filter((item) => {
    if (seriesKey && seriesKey !== "all" && item.series.toLowerCase() !== seriesKey) {
      return false;
    }
    if (tierKey && tierKey !== "all" && item.tier.toLowerCase() !== tierKey) {
      return false;
    }
    if (!needle) return true;
    const haystack = `${item.id} ${item.hf_id ?? ""} ${item.family} ${item.summary ?? ""}`.toLowerCase();
    return haystack.includes(needle);
  });
}

/** 预设档位中文标签。 */
export function presetLabel(id: string): string {
  return PRESET_LABELS[id.toLowerCase()] ?? id;
}

/** 预设档位完整元信息（附不替换基座模型的说明）。 */
export function presetMeta(id: string): PresetMeta {
  const key = id.toLowerCase();
  return {
    id: key,
    label: PRESET_LABELS[key] ?? id,
    description: PRESET_DESCRIPTIONS[key] ?? "",
    note: PRESET_NOTE,
  };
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

/** 检查字符串是否包含 ASCII 控制字符（< 0x20 或 0x7f）。 */
export function hasControlChars(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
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

/** 格式化预计训练耗时（分钟 → 面向用户的中文时长）。 */
export function formatEtaMinutes(minutes: number | null | undefined): string {
  if (minutes === null || minutes === undefined || !Number.isFinite(minutes) || minutes < 0) {
    return "—";
  }
  if (minutes === 0) return "0 分钟";
  if (minutes < 1) return "约不到 1 分钟";
  if (minutes < 60) {
    const rounded = minutes >= 10 ? Math.round(minutes) : Number(minutes.toFixed(1));
    return `约 ${rounded} 分钟`;
  }
  const totalMins = Math.round(minutes);
  const hours = Math.floor(totalMins / 60);
  const remain = totalMins % 60;
  return remain === 0 ? `约 ${hours} 小时` : `约 ${hours} 小时 ${remain} 分钟`;
}

/** 格式化显存占用与预算余量（供可视化余量条展示）。 */
export function formatHeadroom(
  estimatedGb: number | null | undefined,
  budgetGb: number | null | undefined,
): HeadroomFormat {
  if (
    estimatedGb === null ||
    estimatedGb === undefined ||
    !Number.isFinite(estimatedGb) ||
    budgetGb === null ||
    budgetGb === undefined ||
    !Number.isFinite(budgetGb) ||
    budgetGb <= 0
  ) {
    return { label: "显存余量暂不可估", ratio: 0, tone: "warn" };
  }
  const ratio = Math.max(0, estimatedGb / budgetGb);
  const clamped = Math.min(1, ratio);
  const free = budgetGb - estimatedGb;
  if (ratio > 1) {
    return {
      label: `预计 ${estimatedGb.toFixed(1)} GB / 预算 ${budgetGb.toFixed(1)} GB（超出 ${Math.abs(free).toFixed(1)} GB）`,
      ratio: 1,
      tone: "bad",
    };
  }
  if (ratio >= 0.8) {
    return {
      label: `预计 ${estimatedGb.toFixed(1)} GB / 预算 ${budgetGb.toFixed(1)} GB（剩余 ${free.toFixed(1)} GB，偏紧）`,
      ratio: clamped,
      tone: "warn",
    };
  }
  return {
    label: `预计 ${estimatedGb.toFixed(1)} GB / 预算 ${budgetGb.toFixed(1)} GB（剩余 ${free.toFixed(1)} GB，充足）`,
    ratio: clamped,
    tone: "ok",
  };
}
