/** M3-A 云卡目标与遥测纯逻辑助手：严格零 import、仅用 Node 22 可擦除 TS 语法。 */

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

const ALIAS_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$/;
const PORT_RE = /^[0-9]{1,5}$/;
const SSH_PREFIX_RE = /^\s*ssh\s+/i;
const SSH_PORT_FLAG_RE = /(?:^|\s)-p\s+\d+(?:\s|$)/;
const SINGLE_USER_HOST_RE = /^[^\s@]+@[^\s@:]+(?::\d{1,5})?$/;

const MIN_PORT = 1;
const MAX_PORT = 65535;
const MIB_PER_GIB = 1024;
const EXIT_APPROVAL_REQUIRED = 6;
const EXIT_UNREACHABLE = 13;

const TYPE_HOST_KEY_UNCONFIRMED = "urn:ftflow:error:host-key-unconfirmed";
const TYPE_HOST_KEY_MISMATCH = "urn:ftflow:error:host-key-mismatch";
const TYPE_APPROVAL_REQUIRED = "urn:ftflow:error:approval-required";
const TYPE_UPSTREAM = "urn:ftflow:error:upstream";

function asRecord(value: unknown): Record<string, unknown> | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  return value as Record<string, unknown>;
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

function readPositiveInt(value: number | null): number | null {
  if (value === null || !Number.isInteger(value) || value <= 0) return null;
  return value;
}

function formatRounded(value: number): string {
  const rounded = Math.round(value * 10) / 10;
  return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1);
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

/** 将目标接口错误对象安全归类，先区分主机指纹异常再看退出码。 */
export function classifyTargetFailure(error: unknown): TargetFailureClassification {
  const obj = asRecord(error);
  const extra = obj ? asRecord(obj.extra) : null;
  const type = readOptionalString(obj, "type");
  const code = readOptionalNumber(obj, "code");
  const detail =
    readOptionalString(obj, "detail") ??
    readOptionalString(obj, "message") ??
    (typeof error === "string" && error.length > 0 ? error : "操作失败");
  const hint = readOptionalString(obj, "hint");
  const rawRunningJobs =
    readOptionalNumber(extra, "running_jobs") ?? readOptionalNumber(obj, "running_jobs");
  const runningJobs = readPositiveInt(rawRunningJobs);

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

function formatCpuFallback(hw: TargetHardwareLike): string {
  const parts: string[] = [];
  const hasCpu = typeof hw.cpu_count === "number" && Number.isFinite(hw.cpu_count) && hw.cpu_count > 0;
  const rawRam = hw.ram_total_gb ?? hw.memory_gb;
  const ramGb = typeof rawRam === "number" && Number.isFinite(rawRam) && rawRam > 0 ? rawRam : null;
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
