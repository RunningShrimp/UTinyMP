/** M1-D 纯前端助手：零 import、Node 22 可擦除 TS 语法、无 any（供构建与 node 自检复用）。 */

export type HealthTone = "ok" | "warn" | "bad" | "muted";

export type HealthMeta = {
  label: string;
  tone: HealthTone;
};

export type EpochProgress = {
  pct: number;
  label: string;
};

const JOB_STATUS_LABELS: Record<string, string> = {
  queued: "排队中",
  running: "运行中",
  succeeded: "已完成",
  failed: "已失败",
  cancelled: "已取消",
  lost: "远端失联",
};

const PIPELINE_STATUS_LABELS: Record<string, string> = {
  queued: "排队中",
  running: "执行中",
  paused: "等待审批",
  succeeded: "已完成",
  failed: "已失败",
  cancelled: "已取消",
};

const PIPELINE_STEP_LABELS: Record<string, string> = {
  idle: "待执行",
  running: "执行中",
  done: "已完成",
  skipped: "已跳过（沿用当前配置）",
  paused: "等待审批",
  error: "失败",
  cancelled: "已取消",
};

const ERROR_TEXT_RE = /(?:error|traceback|exception|out of memory|failed)|\boom\b/i;
const BENIGN_ZERO_ERROR_RE =
  /(?:\bno\s+(?:errors?|exceptions?|failures?)\b|(?<![.\da-zA-Z_])0+(?:\.0+)?\s+(?:errors?|exceptions?|failed)\b|\b(?:num_)?(?:errors?|exceptions?|failed)(?:[_\s-]+(?:rate|count))?\s*(?:[=:]\s*|\s+)0+(?:\.0+)?%?(?![.\da-zA-Z_]))/gi;
const EXIT_CODE_PATTERN = /\bexit(?:[_\s-]+code)?\s*(?:[=:]\s*|\s+)(-?\d+)/gi;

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
  if (Number.isInteger(value)) return String(value);
  return value.toFixed(1);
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
  if (lines.length > 0 && lines[lines.length - 1] === "") {
    lines.pop();
  }
  const needle = keyword.trim().toLowerCase();
  if (!needle) return lines;
  return lines.filter((line) => line.toLowerCase().includes(needle));
}

/** 识别错误/异常/OOM/非零退出码日志行，用于高亮提示；排除 0 errors / error=0 等零计数。 */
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

/** 流水线单步状态标签别名，兼容 task-4-brief 与计划文档命名。 */
export function pipelineStepStatusLabel(status: string): string {
  return pipelineStepLabel(status);
}

/** 格式化模型下载体积：已缓存或 0 GB 时明确提示免下载。 */
export function formatDownloadSize(gb: number | null, cached?: boolean | null): string {
  if (cached === true || gb === 0) return "已本地缓存（免下载）";
  if (gb === null || !Number.isFinite(gb) || gb < 0) return "大小未知";
  if (gb > 0 && gb < 0.1) return "约需下载 < 0.1 GB";
  const text = Number.isInteger(gb) ? String(gb) : gb.toFixed(1);
  return `约需下载 ${text} GB`;
}
