/** M1-E 纯前端助手：零 import、Node 22 可擦除 TS 语法、无 any（供构建与 node 自检复用）。 */

export type MetricDirection = "lower" | "higher" | "neutral";
export type MetricTone = "ok" | "warn" | "bad" | "muted";

export type MetricDirectionMeta = {
  key: string;
  direction: MetricDirection;
  directionLabel: string;
  label: string;
  hint: string;
  tone: MetricTone;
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

export type ArchiveHint = {
  allowed: boolean;
  reason: string;
};

const METRIC_META_MAP: Record<string, MetricDirectionMeta> = {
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

const EXPORT_FORMAT_LABELS: Record<string, string> = {
  merged: "合并权重（Merged）",
  gguf: "GGUF 量化模型",
  ollama: "Ollama 导入包（GGUF + Modelfile）",
};

const QUANT_OPTION_HINTS: Record<string, string> = {
  q4_k_m: "4-bit 均衡量化（推荐，体积小、速度较快）；量化完成后会自动清理中间 f16 文件。",
  q8_0: "8-bit 高精度量化（质量更接近原权重，体积约翻倍）；量化完成后会自动清理中间 f16 文件。",
  f16: "保留完整半精度 f16 GGUF 文件（体积最大，不会触发二次量化或自动清理中间 f16 文件）。",
};

const TEMPLATE_FAMILY_LABELS: Record<string, string> = {
  qwen: "Qwen ChatML 模板",
  deepseekr1: "DeepSeek-R1 模板",
  deepseek: "DeepSeek 模板",
  llama3: "Llama 3 模板",
  gemma: "Gemma 模板",
  glm4: "GLM-4 模板",
};

const VERIFY_CHECK_LABELS: Record<string, string> = {
  SPEC: "Spec 规范校验：project.yaml 结构与字段合法",
  G1: "G1 零平台依赖：生成工程不 import ftflow",
  G2: "G2 启动说明完备：README 包含标准三条运行命令",
  G3: "G3 全相对路径：脚本与配置不含宿主绝对路径",
  G4: "G4 依赖版本钉死：requirements.txt 全部固定版本",
  G5: "G5 独立运行验收：脱离平台目录后可独立执行数据构建",
  G6: "G6 无 Agent 残留：生成工程不包含平台侧 agent 目录或配置",
};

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
const FNV_OFFSET_BASIS = 2166136261;
const FNV_PRIME = 16777619;
const BYTES_PER_UNIT = 1024;
const ONE_DECIMAL_EPSILON = 1e-9;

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

/** 将裁判评分（1–5 有限数值）格式化为可读文本，非有限值返回占位符 "—"。 */
export function formatJudgeScore(score: number | null | undefined): string {
  if (typeof score !== "number" || !Number.isFinite(score)) return "—";
  const roundedOne = Math.round(score * 10) / 10;
  if (Math.abs(score - roundedOne) < ONE_DECIMAL_EPSILON) return roundedOne.toFixed(1);
  return score.toFixed(2);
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
  const votedTurns = normalizedTurns.length - unvoted;
  return {
    version: 1,
    summary: {
      total_turns: normalizedTurns.length,
      voted_turns: votedTurns,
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
  const label = TEMPLATE_FAMILY_LABELS[key] ?? (template.trim() ? `${template.trim()} 模板` : "默认模板");
  return {
    family: key || "unknown",
    label,
    warning: cleanWarning,
    isFallback: cleanWarning !== null,
  };
}

/** 将字节数格式化为人类可读体积（B / KB / MB / GB）；负数或非有限值返回 "—"。 */
export function formatBytes(bytes: number | null | undefined): string {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < BYTES_PER_UNIT) return `${Math.round(bytes)} B`;
  const kb = bytes / BYTES_PER_UNIT;
  if (kb < BYTES_PER_UNIT) return `${kb.toFixed(1)} KB`;
  const mb = kb / BYTES_PER_UNIT;
  if (mb < BYTES_PER_UNIT) return `${mb.toFixed(1)} MB`;
  return `${(mb / BYTES_PER_UNIT).toFixed(2)} GB`;
}

/** POSIX 单引号转义本地 CLI 参数，阻断任何 shell 元字符注入与空字节。 */
export function sanitizeLocalCliArg(value: string): string {
  const cleaned = value.replace(/\0/g, "");
  return `'${cleaned.replace(/'/g, "'\\''")}'`;
}

/** 返回工程独立验收检查项（SPEC / G1–G6）的中文说明。 */
export function verifyCheckLabel(gateId: string): string {
  const key = gateId.trim().toUpperCase();
  return VERIFY_CHECK_LABELS[key] ?? (gateId.trim() || "未知检查项");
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
