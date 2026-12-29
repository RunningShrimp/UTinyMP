/** 领域 UI 映射与状态策略助手：统一 Tone 与徽标/标签/错误转译。 */

import type { ExecutionPlanLike } from "./format";
import { asPlainObject, type DataTemplateFormat, type DeepLinkSpec } from "./validation";

export type Tone = "ok" | "warn" | "bad" | "muted";
export type ThemeMode = "light" | "dark";
export const THEME_STORAGE_KEY = "ftflow.theme";

export type NaturalStepId = "data" | "select" | "train" | "eval" | "export";

export type NaturalStep = {
  readonly id: NaturalStepId;
  readonly number: number;
  readonly label: string;
};

export const NATURAL_STEPS: readonly NaturalStep[] = [
  { id: "data", number: 1, label: "准备数据" },
  { id: "select", number: 2, label: "选型配置" },
  { id: "train", number: 3, label: "训练监控" },
  { id: "eval", number: 4, label: "评测验证" },
  { id: "export", number: 5, label: "导出使用" },
];

export const CATALOG_SERIES = ["Qwen", "DeepSeek", "Llama", "Gemma", "GLM"] as const;
export const CATALOG_TIERS = ["tiny", "small", "medium", "large"] as const;
export const PRESET_NOTE = "预设仅调整轮次、上下文与 LoRA 参数，不会静默替换当前基座模型。";

export type FriendlyError = {
  title: string;
  suggestion: string;
};

export type TemplateFormatItem = {
  readonly fmt: DataTemplateFormat;
  readonly label: string;
};

export type ReadinessMeta = {
  readonly label: string;
  readonly tone: Exclude<Tone, "muted">;
};

export type ReadinessBadge = ReadinessMeta & {
  readonly cssClass: Exclude<Tone, "muted">;
};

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

export type HealthMeta = {
  label: string;
  tone: Tone;
};

export type EpochProgress = {
  pct: number;
  label: string;
};

export type MetricDirection = "lower" | "higher" | "neutral";

export type MetricDirectionMeta = {
  key: string;
  direction: MetricDirection;
  directionLabel: string;
  label: string;
  hint: string;
  tone: Tone;
};

export type BlindSide = "base" | "finetuned";
export type BlindVoteWinner = BlindSide | "tie" | "both_bad";

export type BlindOrder = {
  order: [BlindSide, BlindSide];
  swapped: boolean;
};

export type BlindVoteTurnInput = {
  turn_index: number;
  prompt: string;
  base_answer?: string;
  finetuned_answer?: string;
  order: [BlindSide, BlindSide];
  vote: BlindVoteWinner | null;
  revealed?: boolean;
  note?: string;
};

export type BlindVoteSummary = {
  total_turns: number;
  voted_turns: number;
  base_wins: number;
  finetuned_wins: number;
  ties: number;
  both_bad: number;
  unvoted: number;
  revealed_winner: BlindSide | "tie" | "none";
};

export type BlindVoteExportTurn = {
  turn_index: number;
  prompt: string;
  base_answer: string;
  finetuned_answer: string;
  order: [BlindSide, BlindSide];
  swapped: boolean;
  vote: BlindVoteWinner | null;
  revealed: boolean;
  note?: string;
};

export type BlindVoteExport = {
  version: 1;
  summary: BlindVoteSummary;
  turns: BlindVoteExportTurn[];
};

export type TemplateFamilyBadge = {
  family: string;
  label: string;
  warning: string | null;
  isFallback: boolean;
};

export type SampleStatusBadge = {
  readonly label: string;
  readonly tone: Tone;
};

export type UnpricedWarningInput = {
  readonly unpriced?: boolean;
  readonly judgePriceUnverified?: boolean;
  readonly unpricedCurrencies?: readonly string[];
  readonly warnings?: readonly string[];
};

export type RunApprovalPlan = {
  readonly unpriced?: boolean;
  readonly judgePriceUnverified?: boolean;
  readonly hasBudget?: boolean;
};

export type ChatStateMeta = {
  label: string;
  tone: Tone;
};

export type TargetFailureKind =
  | "host_key_unconfirmed"
  | "host_key_mismatch"
  | "running_jobs_confirm"
  | "unreachable"
  | "other";

export type TargetFailureClassification = {
  kind: TargetFailureKind;
  detail: string;
  hint: string | null;
  runningJobs: number | null;
};

const NETWORK_ERROR_RE = /failed to fetch|networkerror|load failed|econnrefused|fetch failed/i;
const ERROR_TEXT_RE = /(?:error|traceback|exception|out of memory|failed)|\boom\b/i;
const BENIGN_ZERO_ERROR_RE =
  /(?:\bno\s+(?:errors?|exceptions?|failures?)\b|(?<![.\da-zA-Z_])0+(?:\.0+)?\s+(?:errors?|exceptions?|failed)\b|\b(?:num_)?(?:errors?|exceptions?|failed)(?:[_\s-]+(?:rate|count))?\s*(?:[=:]\s*|\s+)0+(?:\.0+)?%?(?![.\da-zA-Z_]))/gi;
const EXIT_CODE_PATTERN = /\bexit(?:[_\s-]+code)?\s*(?:[=:]\s*|\s+)(-?\d+)/gi;
const FNV_OFFSET_BASIS = 2166136261;
const FNV_PRIME = 16777619;
const EXIT_APPROVAL_REQUIRED = 6;
const EXIT_UNREACHABLE = 13;
const TYPE_HOST_KEY_UNCONFIRMED = "urn:ftflow:error:host-key-unconfirmed";
const TYPE_HOST_KEY_MISMATCH = "urn:ftflow:error:host-key-mismatch";
const TYPE_APPROVAL_REQUIRED = "urn:ftflow:error:approval-required";
const TYPE_UPSTREAM = "urn:ftflow:error:upstream";
const PROJECT_SLUG_MAX_LEN = 39;

const CODE_ERROR_MAP: Readonly<Record<number, FriendlyError>> = {
  6: { title: "需要你的确认才能继续", suggestion: "请核对变更内容并点击确认后再执行。" },
  10: { title: "环境预检或配置未通过", suggestion: "请前往「环境体检」检查缺失项，或核对表单配置。" },
  11: { title: "检测到数据泄漏风险", suggestion: "请先修复训练集与评测集的重叠或缺失分片，再重新评测。" },
  13: { title: "远端机器暂时无法连接", suggestion: "请检查 SSH 目标地址、网络连通性与密钥配置。" },
  14: { title: "超出预算上限", suggestion: "请调小合成数量或提高预算限制后再试。" },
  15: { title: "教师模型接口调用失败", suggestion: "请前往「设置中心」检查蒸馏教师地址、模型名与密钥。" },
  17: { title: "当前有任务正在运行", suggestion: "请等待在跑任务结束，或先停止任务后再重试。" },
  18: { title: "远端主机指纹变化或未确认", suggestion: "请先核对远端主机指纹，确认安全后再重新连接。" },
};

const STATUS_ERROR_MAP: Readonly<Record<number, FriendlyError>> = {
  401: { title: "需要访问令牌才能操作", suggestion: "请在顶栏解锁或前往「设置中心 → 控制面安全」填写访问令牌。" },
  403: { title: "没有权限执行此操作", suggestion: "请确认控制面访问令牌是否正确。" },
  404: { title: "目标内容不存在", suggestion: "可能已被移入回收站或已删除，请刷新列表后再试。" },
  409: { title: "操作冲突，暂时无法执行", suggestion: "请确认是否存在同名工程、在跑任务或重复请求，稍后重试。" },
  413: { title: "文件体积超过上限", suggestion: "请拆分或压缩数据文件后重新上传（最大 100 MiB）。" },
  422: { title: "输入内容不符合要求", suggestion: "请检查表单字段的格式、范围或必填项。" },
};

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

const JOB_STATUS_LABELS: Readonly<Record<string, string>> = {
  queued: "排队中",
  running: "运行中",
  succeeded: "已完成",
  failed: "已失败",
  cancelled: "已取消",
  lost: "远端失联",
};

const PIPELINE_STATUS_LABELS: Readonly<Record<string, string>> = {
  queued: "排队中",
  running: "执行中",
  paused: "等待审批",
  succeeded: "已完成",
  failed: "已失败",
  cancelled: "已取消",
};

const PIPELINE_STEP_LABELS: Readonly<Record<string, string>> = {
  idle: "待执行",
  running: "执行中",
  done: "已完成",
  skipped: "已跳过（沿用当前配置）",
  paused: "等待审批",
  error: "失败",
  cancelled: "已取消",
};

const METRIC_META_MAP: Readonly<Record<string, MetricDirectionMeta>> = {
  loss: {
    key: "loss",
    direction: "lower",
    directionLabel: "越低越好",
    label: "损失值 (Loss)",
    hint: "越低越好：衡量模型对标准答案的预测误差。",
    tone: "ok",
  },
  ppl: {
    key: "ppl",
    direction: "lower",
    directionLabel: "越低越好",
    label: "困惑度 (PPL)",
    hint: "越低越好：反映模型生成标准答案时的不确定性。",
    tone: "ok",
  },
  char_f1: {
    key: "char_f1",
    direction: "higher",
    directionLabel: "越高越好",
    label: "字符 F1",
    hint: "越高越好：衡量模型回答与标准答案的字符重合度。",
    tone: "ok",
  },
  eval_loss: {
    key: "eval_loss",
    direction: "lower",
    directionLabel: "越低越好",
    label: "验证损失 (Eval Loss)",
    hint: "越低越好：衡量模型在验证集上的预测误差。",
    tone: "ok",
  },
  train_loss: {
    key: "train_loss",
    direction: "lower",
    directionLabel: "越低越好",
    label: "训练损失 (Train Loss)",
    hint: "越低越好：衡量模型在训练集上的预测误差。",
    tone: "ok",
  },
};

const EXPORT_FORMAT_LABELS: Readonly<Record<string, string>> = {
  merged: "合并权重（Merged）",
  gguf: "GGUF 量化模型",
  ollama: "Ollama 导入包（GGUF + Modelfile）",
};

const QUANT_OPTION_HINTS: Readonly<Record<string, string>> = {
  q4_k_m: "4-bit 均衡量化（推荐，体积小、速度较快）；量化完成后会自动清理中间 f16 文件。",
  q8_0: "8-bit 高精度量化（质量更接近原权重，体积约翻倍）；量化完成后会自动清理中间 f16 文件。",
  f16: "保留完整半精度 f16 GGUF 文件（体积最大，不会触发二次量化或自动清理中间 f16 文件）。",
};

const TEMPLATE_FAMILY_LABELS: Readonly<Record<string, string>> = {
  qwen: "Qwen ChatML 模板",
  deepseekr1: "DeepSeek-R1 模板",
  deepseek: "DeepSeek 模板",
  llama3: "Llama 3 模板",
  gemma: "Gemma 模板",
  glm4: "GLM-4 模板",
};

const VERIFY_CHECK_LABELS: Readonly<Record<string, string>> = {
  SPEC: "Spec 规范校验：project.yaml 结构与字段合法",
  G1: "G1 零平台依赖：生成工程不 import ftflow",
  G2: "G2 启动说明完备：README 包含标准三条运行命令",
  G3: "G3 全相对路径：脚本与配置不含宿主绝对路径",
  G4: "G4 依赖版本钉死：requirements.txt 全部固定版本",
  G5: "G5 独立运行验收：脱离平台目录后可独立执行数据构建",
  G6: "G6 无 Agent 残留：生成工程不包含平台侧 agent 目录或配置",
};

const HUB_SOURCE_LABELS: Readonly<Record<string, string>> = {
  modelscope: "ModelScope（魔搭）",
  hf: "HuggingFace",
  local: "本地路径",
  http: "HTTP 链接",
  opendatalab: "OpenDataLab",
  kaggle: "Kaggle",
};

const CHAT_STATE_LABELS: Readonly<Record<string, ChatStateMeta>> = {
  drafting: { label: "草稿分析中", tone: "muted" },
  clarifying: { label: "等待补充信息", tone: "warn" },
  briefing: { label: "等待确认简报", tone: "warn" },
  approved: { label: "简报已批准", tone: "ok" },
  staging: { label: "工程准备中", tone: "warn" },
  running: { label: "任务执行中", tone: "warn" },
  done: { label: "训练完成（可继续对话）", tone: "ok" },
  failed: { label: "执行失败（可补充重试）", tone: "bad" },
  cancelled: { label: "已取消", tone: "muted" },
};

const SIMPLE_SUBVIEW_ANCHORS: Readonly<Record<string, string>> = {
  data_lab: "step-1",
  synth: "step-1",
  public_hub: "step-1",
  model_config: "step-2",
  recommend: "step-2",
  logs: "job-monitor-section",
  series: "job-monitor-section",
  eval: "step-4",
  export: "step-5",
  code: "dev-code-section",
};

const DEV_SUBVIEW_ANCHORS: Readonly<Record<string, string>> = {
  data_lab: "dev-data-reports",
  synth: "dev-data-reports",
  public_hub: "dev-data-reports",
  eval: "dev-data-reports",
  model_config: "dev-model-config",
  recommend: "dev-model-config",
  logs: "job-monitor-section",
  series: "job-monitor-section",
  export: "dev-export-section",
  code: "dev-code-section",
};

/** 将弹窗微调方式选项转为创建工程接口载荷；"auto" 映射为 null 交由后端自动探测。 */
export function toApiProjectMethod(
  method: "auto" | "lora" | "qlora" | "full",
): "lora" | "qlora" | "full" | null {
  return method === "auto" ? null : method;
}

/** 创建会话后若已落入终态，则需补拉详情以取回首轮服务端错误/结束消息。 */
export function shouldReloadCreatedConversation(
  state: string,
  terminalStates: ReadonlySet<string>,
): boolean {
  return terminalStates.has(state);
}

/** 计算在线试聊刷新后的目标阶段；静默刷新期间保留 starting 以防闪烁。 */
export function resolvePlaygroundPhase(
  current: "loading" | "stopped" | "starting" | "running",
  status: { running: boolean; ready: boolean },
  silent: boolean,
): "stopped" | "starting" | "running" {
  if (status.running && status.ready) return "running";
  if (status.running) return "starting";
  if (silent && current === "starting") return "starting";
  return "stopped";
}

/** 解析主题偏好：仅 "dark" 启用暗色，其余情况默认亮色。 */
export function resolveTheme(stored: string | null | undefined): ThemeMode {
  return stored === "dark" ? "dark" : "light";
}

/** 切换目标主题。 */
export function nextTheme(current: ThemeMode): ThemeMode {
  return current === "dark" ? "light" : "dark";
}

function resolveErrorEntry(
  status: number | null,
  detail: string,
  code: number | null,
): FriendlyError {
  const byCode = code !== null ? CODE_ERROR_MAP[code] : undefined;
  if (byCode) return byCode;
  const byStatus = status !== null ? STATUS_ERROR_MAP[status] : undefined;
  if (byStatus) return byStatus;
  if (status !== null && status >= 500) {
    return { title: "服务内部处理失败", suggestion: "请展开下方技术详情查看原因，并检查后端服务日志。" };
  }
  if (status === null && NETWORK_ERROR_RE.test(detail)) {
    return { title: "无法连接到控制面服务", suggestion: "请确认 ftflow web 正在运行，然后点击刷新重试。" };
  }
  return { title: "操作未完成", suggestion: "请展开下方技术详情了解具体原因，或稍后重试。" };
}

/** 将退出码、HTTP 状态与网络错误转译为面向新手的标题与下一步建议。 */
export function parseFriendlyError(
  status: number | null,
  detail: string,
  hint: string | null,
  code: number | null,
): FriendlyError {
  const customHint = hint && hint.trim() ? hint.trim() : null;
  const entry = resolveErrorEntry(status, detail, code);
  return { title: entry.title, suggestion: customHint ?? entry.suggestion };
}

/** 与后端 lifecycle.derive_slug 的 ASCII 规则一致；无 ASCII 时返回空串交由后端派生。 */
export function suggestSlugFromDisplayName(displayName: string): string {
  const cleaned = displayName.trim();
  if (!cleaned) return "";
  const ascii = cleaned
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  if (!ascii) return "";
  const prefixed = !/^[a-z]/.test(ascii) || ascii.length < 2 ? `proj-${ascii}` : ascii;
  return prefixed.slice(0, PROJECT_SLUG_MAX_LEN).replace(/-+$/g, "");
}

/** 仅当后端要求鉴权或最近请求返回 401 时提示输入控制面访问令牌。 */
export function shouldShowTokenPrompt(authRequired: boolean, lastStatus: number | null): boolean {
  return authRequired || lastStatus === 401;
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

/** 任务状态 → 中文标签；未知状态原样透出便于排障。 */
export function jobStatusLabel(status: string): string {
  return JOB_STATUS_LABELS[status] ?? status;
}

/** 健康状态 → 白话徽标文案与语义色调。 */
export function healthMeta(status: string | null | undefined): HealthMeta {
  if (status === "ok") return { label: "健康", tone: "ok" };
  if (status === "warn") return { label: "需关注", tone: "warn" };
  if (status === "error" || status === "bad") return { label: "异常", tone: "bad" };
  return { label: "待采样", tone: "muted" };
}

function formatEpochNumber(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

/** 按后端同口径（epoch_index + epoch / total_epochs）计算训练轮次进度。 */
export function computeEpochProgress(
  epoch: number | null,
  totalEpochs: number | null,
  epochIndex?: number | null,
): EpochProgress {
  const validTotal =
    totalEpochs !== null && Number.isFinite(totalEpochs) && totalEpochs > 0
      ? Math.max(1, totalEpochs)
      : null;
  if (epoch === null || !Number.isFinite(epoch) || validTotal === null) {
    if (validTotal !== null) {
      return { pct: 0, label: `第 0 / ${formatEpochNumber(validTotal)} 轮（等待采样）` };
    }
    return { pct: 0, label: "等待进度采样" };
  }
  const safeIndex =
    epochIndex !== null && epochIndex !== undefined && Number.isFinite(epochIndex)
      ? Math.max(0, epochIndex)
      : 0;
  const done = Math.max(0, safeIndex + Math.max(0, epoch));
  const pct = Math.min(100, Math.round((done / validTotal) * 100));
  return {
    pct,
    label: `第 ${formatEpochNumber(done)} / ${formatEpochNumber(validTotal)} 轮（${pct}%）`,
  };
}

/** 按关键字大小写不敏感过滤日志行；空关键字返回全部行。 */
export function filterLogLines(text: string, keyword: string): string[] {
  if (!text) return [];
  const lines = text.split(/\r?\n/);
  if (lines.length > 0 && lines[lines.length - 1] === "") lines.pop();
  const needle = keyword.trim().toLowerCase();
  if (!needle) return lines;
  return lines.filter((line) => line.toLowerCase().includes(needle));
}

/** 识别错误/异常/OOM/非零退出码日志行，排除 0 errors / error=0 等零计数。 */
export function isErrorLogLine(line: string): boolean {
  if (!line) return false;
  const cleaned = line.replace(BENIGN_ZERO_ERROR_RE, " ");
  if (ERROR_TEXT_RE.test(cleaned)) return true;
  const exitRe = new RegExp(EXIT_CODE_PATTERN.source, EXIT_CODE_PATTERN.flags);
  for (;;) {
    const match = exitRe.exec(line);
    if (match === null) break;
    const code = Number.parseInt(match[1], 10);
    if (Number.isFinite(code) && code !== 0) return true;
  }
  return false;
}

/** 流水线整体状态 → 中文标签。 */
export function pipelineStatusLabel(status: string): string {
  return PIPELINE_STATUS_LABELS[status] ?? status;
}

/** 流水线单步状态 → 中文标签（区分 skipped 与 done/idle）。 */
export function pipelineStepLabel(status: string): string {
  return PIPELINE_STEP_LABELS[status] ?? status;
}

/** 返回指标方向语义、中文名称与说明（与后端 eval_report.METRIC_SPECS 同口径）。 */
export function metricDirectionMeta(key: string): MetricDirectionMeta {
  const normalized = key.trim().toLowerCase();
  const hit = METRIC_META_MAP[normalized];
  if (hit) return hit;
  return {
    key,
    direction: "neutral",
    directionLabel: "中性参考",
    label: key.trim() || "指标",
    hint: "中性参考指标，请结合业务场景判断变化方向。",
    tone: "muted",
  };
}

function fnv1aHash(input: string): number {
  let hash = FNV_OFFSET_BASIS;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, FNV_PRIME);
  }
  return hash >>> 0;
}

function mix32(value: number): number {
  let h = value >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

/** 按 seedKey + turnIndex 确定性决定盲测 A/B 顺序，避免界面重绘时答案左右跳动。 */
export function shuffleBlindOrder(seedKey: string, turnIndex: number): BlindOrder {
  const safeTurn = Number.isFinite(turnIndex) ? Math.trunc(turnIndex) : 0;
  const swapped = (mix32(fnv1aHash(`${seedKey}:${safeTurn}`)) & 1) === 1;
  return {
    order: swapped ? ["finetuned", "base"] : ["base", "finetuned"],
    swapped,
  };
}

function resolveOverallBlindWinner(
  baseWins: number,
  finetunedWins: number,
  ties: number,
): BlindSide | "tie" | "none" {
  if (baseWins === 0 && finetunedWins === 0 && ties === 0) return "none";
  if (finetunedWins > baseWins) return "finetuned";
  if (baseWins > finetunedWins) return "base";
  return "tie";
}

/** 汇总多轮盲测投票结果，生成可下载且已揭晓胜负统计的 JSON 载荷。 */
export function parseBlindVoteExport(turns: BlindVoteTurnInput[]): BlindVoteExport {
  let baseWins = 0;
  let finetunedWins = 0;
  let ties = 0;
  let bothBad = 0;
  let unvoted = 0;
  const normalizedTurns: BlindVoteExportTurn[] = turns.map((turn) => {
    const order: [BlindSide, BlindSide] = [turn.order[0], turn.order[1]];
    if (turn.vote === "base") baseWins += 1;
    else if (turn.vote === "finetuned") finetunedWins += 1;
    else if (turn.vote === "tie") ties += 1;
    else if (turn.vote === "both_bad") bothBad += 1;
    else unvoted += 1;
    const item: BlindVoteExportTurn = {
      turn_index: turn.turn_index,
      prompt: turn.prompt,
      base_answer: turn.base_answer ?? "",
      finetuned_answer: turn.finetuned_answer ?? "",
      order,
      swapped: order[0] === "finetuned",
      vote: turn.vote,
      revealed: turn.revealed ?? true,
    };
    const trimmedNote = turn.note?.trim();
    if (trimmedNote) item.note = trimmedNote;
    return item;
  });
  return {
    version: 1,
    summary: {
      total_turns: normalizedTurns.length,
      voted_turns: normalizedTurns.length - unvoted,
      base_wins: baseWins,
      finetuned_wins: finetunedWins,
      ties,
      both_bad: bothBad,
      unvoted,
      revealed_winner: resolveOverallBlindWinner(baseWins, finetunedWins, ties),
    },
    turns: normalizedTurns,
  };
}

/** 将导出格式枚举映射为面向用户的中文标签。 */
export function exportFormatLabel(fmt: string): string {
  const key = fmt.trim().toLowerCase();
  return EXPORT_FORMAT_LABELS[key] ?? (fmt.trim() || "未知格式");
}

/** 返回量化档位说明，明确提示 q4_k_m/q8_0 完成后的 f16 自动清理策略。 */
export function quantOptionHint(quant: string): string {
  const key = quant.trim().toLowerCase();
  return QUANT_OPTION_HINTS[key] ?? "未知量化档位，请确认选择 q4_k_m、q8_0 或 f16。";
}

/** 构造导出模板族徽标信息，并对未识别模型架构的回退告警做显式标识。 */
export function templateFamilyBadge(
  template: string,
  warning?: string | null,
): TemplateFamilyBadge {
  const key = template.trim().toLowerCase();
  const cleanWarning = warning && warning.trim() ? warning.trim() : null;
  const label =
    TEMPLATE_FAMILY_LABELS[key] ?? (template.trim() ? `${template.trim()} 模板` : "默认模板");
  return {
    family: key || "unknown",
    label,
    warning: cleanWarning,
    isFallback: cleanWarning !== null,
  };
}

/** 返回工程独立验收检查项（SPEC / G1–G6）的中文说明。 */
export function verifyCheckLabel(gateId: string): string {
  const key = gateId.trim().toUpperCase();
  return VERIFY_CHECK_LABELS[key] ?? (gateId.trim() || "未知检查项");
}

/** 汇总未核价与评委单价未核验告警。 */
export function detectUnpricedWarning(plan: UnpricedWarningInput): string | null {
  const messages = new Set<string>();
  if (plan.unpriced === true) {
    messages.add("教师未配置单价，法币总价未知（仅按 token 统计）");
  }
  if (plan.judgePriceUnverified === true) {
    messages.add("评委单价未核验，评委费用未计入法币总额");
  }
  if (Array.isArray(plan.unpricedCurrencies)) {
    const clean = plan.unpricedCurrencies.map((item) => item.trim()).filter((item) => item.length > 0);
    if (clean.length > 0) messages.add(`未核价来源：${clean.join("、")}`);
  }
  if (Array.isArray(plan.warnings)) {
    for (const raw of plan.warnings) {
      if (typeof raw !== "string") continue;
      const text = raw.trim();
      if (text) messages.add(text);
    }
  }
  return messages.size > 0 ? Array.from(messages).join("；") : null;
}

/** 将蒸馏样本状态映射为徽标文案与语义色调。 */
export function distillSampleStatusLabel(
  status: string,
  verdict: string,
  traceSource: string,
): SampleStatusBadge {
  const normStatus = (status ?? "").trim().toLowerCase();
  const normVerdict = (verdict ?? "").trim().toLowerCase();
  const normSource = (traceSource ?? "").trim().toLowerCase();
  if (normStatus === "failed") return { label: "失败", tone: "bad" };
  if (normVerdict === "fail") return { label: "判定未通过", tone: "bad" };
  if (normStatus === "ok") {
    if (normVerdict === "pass") {
      return normSource === "none"
        ? { label: "通过（无思考链）", tone: "warn" }
        : { label: "通过", tone: "ok" };
    }
    if (normVerdict === "skip") {
      return normSource === "none"
        ? { label: "跳过（无思考链）", tone: "warn" }
        : { label: "已跳过", tone: "muted" };
    }
    return normSource === "none"
      ? { label: "成功（无思考链）", tone: "warn" }
      : { label: "已完成", tone: "ok" };
  }
  if (normVerdict === "pass") return { label: "通过", tone: "ok" };
  if (normVerdict === "skip") return { label: "已跳过", tone: "muted" };
  return { label: "待处理", tone: "muted" };
}

/** 判断蒸馏运行计划是否必须经人工审批确认。 */
export function needsApprovalForRun(plan: RunApprovalPlan): boolean {
  return (
    plan.unpriced === true ||
    plan.judgePriceUnverified === true ||
    plan.hasBudget === false
  );
}

/** 将模型或数据集来源映射为中文展示名。 */
export function hubSourceLabel(source: string): string {
  if (Object.prototype.hasOwnProperty.call(HUB_SOURCE_LABELS, source)) {
    return HUB_SOURCE_LABELS[source];
  }
  return source || "未知来源";
}

/** done/failed 会话允许发消息重开新迭代，cancelled 不重开流。 */
export function shouldReopenStream(prevState: string | null | undefined): boolean {
  return prevState === "done" || prevState === "failed";
}

/** 将会话状态映射为中文标签与语义色调。 */
export function chatStateLabel(state: string): ChatStateMeta {
  if (Object.prototype.hasOwnProperty.call(CHAT_STATE_LABELS, state)) {
    return CHAT_STATE_LABELS[state];
  }
  return { label: state || "未知状态", tone: "muted" };
}

/** 判断审批卡是否为起训 deploy 审批（允许在卡片中切换执行目标）。 */
export function isTrainDeployApproval(
  kind: string,
  payload: Readonly<Record<string, unknown>> | undefined,
): boolean {
  if (kind !== "deploy" || !payload) return false;
  const action = payload.action;
  return action === undefined || action === null || action === "" || action === "train";
}

/** 将深链映射为工作台页面内可滚动的 DOM 锚点 ID。 */
export function resolveDeepLinkAnchorId(link: DeepLinkSpec, isSimple: boolean): string | null {
  const subview = link.subview ?? "";
  if (isSimple) {
    if (subview && Object.prototype.hasOwnProperty.call(SIMPLE_SUBVIEW_ANCHORS, subview)) {
      return SIMPLE_SUBVIEW_ANCHORS[subview];
    }
    return link.step ?? null;
  }
  if (subview && Object.prototype.hasOwnProperty.call(DEV_SUBVIEW_ANCHORS, subview)) {
    return DEV_SUBVIEW_ANCHORS[subview];
  }
  return null;
}

function readOptionalString(source: Record<string, unknown> | null, key: string): string | null {
  if (!source) return null;
  const value = source[key];
  return typeof value === "string" && value.length > 0 ? value : null;
}

function readOptionalNumber(source: Record<string, unknown> | null, key: string): number | null {
  if (!source) return null;
  const value = source[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** 将目标接口错误对象安全归类，先区分主机指纹异常再看退出码。 */
export function classifyTargetFailure(error: unknown): TargetFailureClassification {
  const obj = asPlainObject(error);
  const extra = obj ? asPlainObject(obj.extra) : null;
  const type = readOptionalString(obj, "type");
  const code = readOptionalNumber(obj, "code");
  const detail =
    readOptionalString(obj, "detail") ??
    readOptionalString(obj, "message") ??
    (typeof error === "string" && error.length > 0 ? error : "操作失败");
  const hint = readOptionalString(obj, "hint");
  const rawRunningJobs =
    readOptionalNumber(extra, "running_jobs") ?? readOptionalNumber(obj, "running_jobs");
  const runningJobs =
    rawRunningJobs !== null && Number.isInteger(rawRunningJobs) && rawRunningJobs > 0
      ? rawRunningJobs
      : null;

  if (type === TYPE_HOST_KEY_UNCONFIRMED) {
    return { kind: "host_key_unconfirmed", detail, hint, runningJobs: null };
  }
  if (type === TYPE_HOST_KEY_MISMATCH) {
    return { kind: "host_key_mismatch", detail, hint, runningJobs: null };
  }
  if (
    code === EXIT_APPROVAL_REQUIRED ||
    (type === TYPE_APPROVAL_REQUIRED && runningJobs !== null)
  ) {
    return { kind: "running_jobs_confirm", detail, hint, runningJobs };
  }
  if (code === EXIT_UNREACHABLE || type === TYPE_UPSTREAM) {
    return { kind: "unreachable", detail, hint, runningJobs: null };
  }
  return { kind: "other", detail, hint, runningJobs: null };
}

/** 仅当远端 agent 正在运行且检测到版本漂移时展示升级提示条。 */
export function shouldShowDriftBanner(
  status: { running?: boolean; drift?: boolean } | null | undefined,
): boolean {
  return Boolean(status && status.running === true && status.drift === true);
}

/** 仅在目标尚无保存私钥且主机指纹已确认或勾选首次信任时允许密码引导。 */
export function isPasswordBootstrapAllowed(state: {
  hasKey: boolean;
  fingerprintConfirmed: boolean;
  acceptNewChecked: boolean;
}): boolean {
  return Boolean(!state.hasKey && (state.fingerprintConfirmed || state.acceptNewChecked));
}

/** 仅当使用受管 venv 且尚未完成引导时提示首次安装耗时。 */
export function shouldShowBootstrapNotice(plan: ExecutionPlanLike): boolean {
  return plan.mode === "managed_venv" && plan.needs_venv_bootstrap === true;
}

/** 根据执行模式、回退与首次引导标志计算徽章语义色调。 */
export function planBadgeTone(plan: ExecutionPlanLike): Exclude<Tone, "bad"> {
  if (plan.fallback_used === true || plan.needs_venv_bootstrap === true) return "warn";
  if (plan.mode === "container" || plan.mode === "managed_venv") return "ok";
  return "muted";
}
