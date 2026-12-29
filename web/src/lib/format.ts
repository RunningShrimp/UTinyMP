/** 纯格式化与展示文案助手：无框架依赖、无副作用。 */

export type TargetOptionInput = {
  alias: string;
  label?: string | null;
  host?: string | null;
  gpu?: string | null;
};

export type TargetHardwareLike = {
  accelerator?: string | null;
  gpu_name?: string | null;
  vram_total_mib?: number | null;
  cuda_version?: string | null;
  arch?: string | null;
  stale?: boolean | null;
  cpu_count?: number | null;
  ram_total_gb?: number | null;
  memory_gb?: number | null;
  gpu_count?: number | null;
};

export type ExecutionMode = "container" | "managed_venv" | "host";

export type RuntimeEngine = "podman" | "docker";

export type CudaWheelLike = {
  cuda_tag?: string | null;
  torch_version?: string | null;
  torch_index_url?: string | null;
  install_flash_attn?: boolean | null;
  attention_backend?: string | null;
};

export type ExecutionPlanLike = {
  mode: ExecutionMode;
  engine?: RuntimeEngine | null;
  image?: string | null;
  cuda_wheel?: CudaWheelLike | null;
  python_executable?: string | null;
  needs_venv_bootstrap?: boolean | null;
  fallback_used?: boolean | null;
  reasons?: string[] | null;
};

export type HeadroomFormat = {
  readonly label: string;
  readonly ratio: number;
  readonly tone: "ok" | "warn" | "bad";
};

const BYTE_UNITS = ["B", "KB", "MB", "GB", "TB"] as const;
const BYTES_PER_UNIT = 1024;
const SECONDS_PER_MINUTE = 60;
const SECONDS_PER_HOUR = 3600;
const PERCENT_MIN = 0;
const PERCENT_MAX = 100;
const PERCENT_SCALE = 10;
const SMALL_COST_THRESHOLD = 0.01;
const ONE_DECIMAL_EPSILON = 1e-9;
const MIB_PER_GIB = 1024;

const CURRENCY_LABELS: Readonly<Record<string, string>> = {
  USD: "美元 (USD)",
  CNY: "人民币 (CNY)",
  MIXED: "多币种（不混算）",
  UNPRICED: "未核价（仅按 token）",
};

function formatRounded(value: number): string {
  const rounded = Math.round(value * 10) / 10;
  return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1);
}

function trimmedText(value: string | null | undefined): string {
  return typeof value === "string" ? value.trim() : "";
}

/** 与后端 core/settings.py:mask_secret 同口径的密钥掩码预览。 */
export function maskSecretPreview(raw: string): string {
  if (!raw) return "";
  if (raw.length < 8) return "****";
  if (raw.length < 12) return `****${raw.slice(-4)}`;
  return `${raw.slice(0, 3)}****${raw.slice(-4)}`;
}

/** 将字节数格式化为人类可读体积（1024 进制）；负值/空值/非有限值返回占位符。 */
export function formatBytes(bytes: number | null | undefined, fallback = "—"): string {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) {
    return fallback;
  }
  let value = bytes;
  let unitIdx = 0;
  while (value >= BYTES_PER_UNIT && unitIdx < BYTE_UNITS.length - 1) {
    value /= BYTES_PER_UNIT;
    unitIdx += 1;
  }
  return unitIdx === 0
    ? `${Math.round(value)} ${BYTE_UNITS[unitIdx]}`
    : `${value.toFixed(1)} ${BYTE_UNITS[unitIdx]}`;
}

/** 将吞吐速率（字节/秒）格式化为可读文本。 */
export function formatSpeed(bps: number | null | undefined): string {
  if (typeof bps !== "number" || !Number.isFinite(bps) || bps <= 0) return "—";
  return `${formatBytes(bps)}/s`;
}

/** 将秒数格式化为可读倒计时文本。 */
export function formatEta(seconds: number | null | undefined): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return "—";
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

/** 将进度百分比裁剪到 [0, 100] 并保留 1 位小数。 */
export function clampProgressPercent(pct: number | null | undefined): number {
  if (typeof pct !== "number" || !Number.isFinite(pct) || pct <= PERCENT_MIN) {
    return PERCENT_MIN;
  }
  if (pct >= PERCENT_MAX) return PERCENT_MAX;
  return Math.round(pct * PERCENT_SCALE) / PERCENT_SCALE;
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

/** 格式化模型下载体积：已缓存或 0 GB 时明确提示免下载。 */
export function formatDownloadSize(gb: number | null, cached?: boolean | null): string {
  if (cached === true || gb === 0) return "已本地缓存（免下载）";
  if (gb === null || !Number.isFinite(gb) || gb < 0) return "大小未知";
  if (gb > 0 && gb < 0.1) return "约需下载 < 0.1 GB";
  const text = Number.isInteger(gb) ? String(gb) : gb.toFixed(1);
  return `约需下载 ${text} GB`;
}

/** 将裁判评分（1–5 有限数值）格式化为可读文本，非有限值返回占位符 "—"。 */
export function formatJudgeScore(score: number | null | undefined): string {
  if (typeof score !== "number" || !Number.isFinite(score)) return "—";
  const roundedOne = Math.round(score * 10) / 10;
  if (Math.abs(score - roundedOne) < ONE_DECIMAL_EPSILON) return roundedOne.toFixed(1);
  return score.toFixed(2);
}

function formatAmount(amount: number): string {
  const abs = Math.abs(amount);
  return abs > 0 && abs < SMALL_COST_THRESHOLD ? amount.toFixed(4) : amount.toFixed(2);
}

function collectCurrencyEntries(
  map: Record<string, number> | null | undefined,
): Array<[string, number]> {
  if (!map || typeof map !== "object" || Array.isArray(map)) return [];
  const merged = new Map<string, number>();
  for (const [rawKey, rawValue] of Object.entries(map)) {
    const key = rawKey.trim().toUpperCase();
    if (!key || typeof rawValue !== "number" || !Number.isFinite(rawValue)) continue;
    merged.set(key, (merged.get(key) ?? 0) + rawValue);
  }
  return Array.from(merged.entries()).sort(([a], [b]) => a.localeCompare(b));
}

/** 将多币种金额映射格式化为按币种排序的分项文本。 */
export function formatCurrencyMap(map: Record<string, number> | null | undefined): string {
  const entries = collectCurrencyEntries(map);
  if (entries.length === 0) return "—";
  return entries.map(([currency, amount]) => `${currency} ${formatAmount(amount)}`).join(" · ");
}

/** 格式化蒸馏费用，严格区分多币种与未核价状态（不混算）。 */
export function formatDistillCost(
  amount: number | null | undefined,
  currency: string,
  costsByCurrency?: Record<string, number> | null,
): string {
  const normalizedCurrency = (currency ?? "").trim().toUpperCase();
  const entries = collectCurrencyEntries(costsByCurrency);
  if (entries.length > 1 || normalizedCurrency === "MIXED") {
    return entries.length > 0 ? formatCurrencyMap(costsByCurrency) : "多币种（详见分项）";
  }
  if (normalizedCurrency === "UNPRICED") {
    return entries.length > 0 ? formatCurrencyMap(costsByCurrency) : "未核价（仅按 token）";
  }
  if (amount === null || amount === undefined || !Number.isFinite(amount)) {
    return entries.length > 0 ? formatCurrencyMap(costsByCurrency) : "—";
  }
  return normalizedCurrency
    ? `${formatAmount(amount)} ${normalizedCurrency}`
    : formatAmount(amount);
}

/** 返回预算币种的中文展示标签。 */
export function budgetCurrencyLabel(currency: string | null | undefined): string {
  if (typeof currency !== "string") return "—";
  const key = currency.trim().toUpperCase();
  return CURRENCY_LABELS[key] ?? "—";
}

/** 格式化执行目标下拉文案。 */
export function formatTargetOption(target: TargetOptionInput): string {
  const alias = target.alias.trim();
  const label = target.label?.trim() ?? "";
  if (alias === "local") {
    return label && label !== "local" ? `${label} (local)` : "本机 (local)";
  }
  const primary = label && label !== alias ? `${label} (${alias})` : alias;
  const parts = [primary];
  const host = target.host?.trim() ?? "";
  const gpu = target.gpu?.trim() ?? "";
  if (host) parts.push(host);
  if (gpu) parts.push(gpu);
  return parts.join(" · ");
}

function formatCpuFallback(hw: TargetHardwareLike): string {
  const parts: string[] = [];
  const hasCpu =
    typeof hw.cpu_count === "number" && Number.isFinite(hw.cpu_count) && hw.cpu_count > 0;
  const rawRam = hw.ram_total_gb ?? hw.memory_gb;
  const ramGb =
    typeof rawRam === "number" && Number.isFinite(rawRam) && rawRam > 0 ? rawRam : null;
  const accel = typeof hw.accelerator === "string" ? hw.accelerator.trim().toLowerCase() : "";
  if (accel === "mps") {
    parts.push("Apple MPS");
  } else if (accel === "cpu" || hasCpu || ramGb !== null) {
    parts.push("CPU");
  }
  if (hasCpu) parts.push(`${hw.cpu_count} 核`);
  if (ramGb !== null) parts.push(`${formatRounded(ramGb)} GB 内存`);
  if (parts.length > 0) return parts.join(" · ");
  if (accel === "cpu" && typeof hw.arch === "string" && hw.arch && hw.arch !== "unknown") {
    return `CPU · ${hw.arch}`;
  }
  return "暂无硬件信息";
}

/** 生成适合表格与卡片展示的简洁硬件摘要。 */
export function formatTargetHardwareSummary(hw: TargetHardwareLike | null | undefined): string {
  if (!hw || hw.stale === true) return "暂无硬件信息";
  const gpuName = typeof hw.gpu_name === "string" ? hw.gpu_name.trim() : "";
  if (!gpuName && hw.arch === "unknown") return "暂无硬件信息";
  if (!gpuName) return formatCpuFallback(hw);
  const gpuCount =
    typeof hw.gpu_count === "number" && Number.isInteger(hw.gpu_count) && hw.gpu_count > 1
      ? hw.gpu_count
      : null;
  const parts: string[] = [gpuCount !== null ? `${gpuCount}x ${gpuName}` : gpuName];
  if (
    typeof hw.vram_total_mib === "number" &&
    Number.isFinite(hw.vram_total_mib) &&
    hw.vram_total_mib > 0
  ) {
    parts.push(`${formatRounded(hw.vram_total_mib / MIB_PER_GIB)} GiB`);
  }
  const cuda = typeof hw.cuda_version === "string" ? hw.cuda_version.trim() : "";
  if (cuda) parts.push(`CUDA ${cuda}`);
  return parts.join(" · ");
}

/** 将执行模式与容器引擎映射为紧凑徽章文案。 */
export function formatExecutionModeBadge(plan: ExecutionPlanLike): string {
  if (plan.mode === "container") {
    if (plan.engine === "docker") return "Docker";
    if (plan.engine === "podman") return "Podman";
    return "容器模式";
  }
  if (plan.mode === "managed_venv") return "托管隔离 venv";
  return "本机宿主";
}

/** 格式化 CUDA wheel 与注意力后端摘要，无 CUDA 标签时返回占位文案。 */
export function formatCudaWheelSummary(wheel: CudaWheelLike | null | undefined): string {
  const cudaTag = trimmedText(wheel?.cuda_tag);
  if (!cudaTag) return "无 CUDA 需求";
  const parts: string[] = [`CUDA ${cudaTag}`];
  const torchVersion = trimmedText(wheel?.torch_version);
  if (torchVersion) parts.push(`PyTorch ${torchVersion}`);
  const attentionBackend = trimmedText(wheel?.attention_backend);
  if (attentionBackend) parts.push(attentionBackend);
  return parts.join(" · ");
}

/** 去除规划理由列表中的首尾空白与空项。 */
export function formatPlanReasons(reasons: ReadonlyArray<string> | null | undefined): string[] {
  if (!reasons) return [];
  const cleaned: string[] = [];
  for (const item of reasons) {
    if (typeof item !== "string") continue;
    const text = item.trim();
    if (text) cleaned.push(text);
  }
  return cleaned;
}
