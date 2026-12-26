/** M1-B 前端纯逻辑助手：严格零 import、仅用 Node 22 可擦除 TS 语法。 */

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

export type FriendlyError = {
  title: string;
  suggestion: string;
};

const BYTE_UNITS = ["B", "KB", "MB", "GB", "TB"] as const;
const NETWORK_ERROR_RE = /failed to fetch|networkerror|load failed|econnrefused|fetch failed/i;

/** 解析主题偏好：仅 "dark" 启用暗色，其余情况（含缺失/非法值）默认亮色。 */
export function resolveTheme(stored: string | null | undefined): ThemeMode {
  return stored === "dark" ? "dark" : "light";
}

/** 切换目标主题。 */
export function nextTheme(current: ThemeMode): ThemeMode {
  return current === "dark" ? "light" : "dark";
}

/** 与后端 core/settings.py:mask_secret 同口径的密钥掩码预览。 */
export function maskSecretPreview(raw: string): string {
  if (!raw) return "";
  if (raw.length < 8) return "****";
  if (raw.length < 12) return `****${raw.slice(-4)}`;
  return `${raw.slice(0, 3)}****${raw.slice(-4)}`;
}

/** 将字节数格式化为人类可读体积（1024 进制）。 */
export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  let value = bytes;
  let unitIdx = 0;
  while (value >= 1024 && unitIdx < BYTE_UNITS.length - 1) {
    value /= 1024;
    unitIdx += 1;
  }
  const unit = BYTE_UNITS[unitIdx];
  return unitIdx === 0 ? `${Math.round(value)} ${unit}` : `${value.toFixed(1)} ${unit}`;
}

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

const PROJECT_SLUG_MAX_LEN = 39;

/** 与后端 lifecycle.derive_slug 的 ASCII 规则一致；纯中文等无 ASCII 时返回空串交由后端派生 proj-<sha256[:8]>。 */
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
