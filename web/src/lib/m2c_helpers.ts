/** M2-C 对话助手与嵌入卡片纯逻辑助手：严格零 import、仅用 Node 22 可擦除 TS 语法。 */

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

export type ChatStateTone = "ok" | "warn" | "bad" | "muted";

export type ChatStateMeta = {
  label: string;
  tone: ChatStateTone;
};

export type TargetOptionInput = {
  alias: string;
  label?: string | null;
  host?: string | null;
  gpu?: string | null;
};

export const ALLOWED_CHAT_UPLOAD_EXTENSIONS = [".jsonl", ".json", ".csv", ".xlsx"] as const;
export const DEFAULT_MAX_CHAT_UPLOAD_BYTES = 100 * 1024 * 1024;
export const MAX_CHAT_UPLOAD_FILENAME_CHARS = 255;
export const MAX_CHAT_LINKS = 12;
export const MAX_CHAT_CARDS = 8;
export const MAX_CARD_ACTIONS = 8;
export const MAX_CARD_LINKS = 8;

const MAX_REPORT_REF_LEN = 256;
const MAX_LABEL_LEN = 40;
const MAX_CARD_TITLE_LEN = 80;
const MAX_CARD_SUMMARY_LEN = 300;
const MAX_ACTION_ID_LEN = 48;
const MAX_ACTION_LABEL_LEN = 24;
const MAX_ACTION_TEXT_LEN = 500;

const PROJECT_NAME_RE = /^[a-z][a-z0-9-]{1,38}$/;
const JOB_ID_RE = /^[A-Za-z0-9._-]{1,64}$/;
const REPORT_REF_RE = /^[A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+)*$/;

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

function asPlainObject(value: unknown): Record<string, unknown> | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  return value as Record<string, unknown>;
}

function hasControlChar(text: string): boolean {
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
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

/** 解析并过滤最多 12 条合法深链。 */
export function parseChatLinks(raw: unknown): DeepLinkSpec[] {
  if (!Array.isArray(raw)) return [];
  const out: DeepLinkSpec[] = [];
  for (const item of raw) {
    const link = validateDeepLink(item);
    if (link !== null) out.push(link);
    if (out.length >= MAX_CHAT_LINKS) break;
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

function parseSingleChatCard(raw: unknown): ChatCardSpec | null {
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
  const links: DeepLinkSpec[] = [];
  if (Array.isArray(obj.links)) {
    for (const item of obj.links) {
      const link = validateDeepLink(item);
      if (link !== null) links.push(link);
      if (links.length >= MAX_CARD_LINKS) break;
    }
  }
  return {
    kind: obj.kind as ChatCardKind,
    title,
    summary: typeof rawSummary === "string" ? rawSummary : "",
    payload,
    actions,
    links,
  };
}

/** 解析并过滤最多 8 张结构化嵌入卡片。 */
export function parseChatCards(raw: unknown): ChatCardSpec[] {
  if (!Array.isArray(raw)) return [];
  const out: ChatCardSpec[] = [];
  for (const item of raw) {
    const card = parseSingleChatCard(item);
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
    hasControlChar(fileName)
  ) {
    return { ok: false, reason: "文件名包含非法字符" };
  }
  const dotIdx = trimmed.lastIndexOf(".");
  const ext = dotIdx > 0 ? trimmed.slice(dotIdx).toLowerCase() : "";
  if (!(ALLOWED_CHAT_UPLOAD_EXTENSIONS as readonly string[]).includes(ext)) {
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

/** done/failed 会话允许发消息重开新迭代，cancelled 不重开流。 */
export function shouldReopenStream(prevState: string | null | undefined): boolean {
  return prevState === "done" || prevState === "failed";
}

/** 将会话状态映射为中文标签与语义色调（own-property 安全查表）。 */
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
  if (kind !== "deploy") return false;
  if (!payload) return false;
  const action = payload.action;
  return action === undefined || action === null || action === "" || action === "train";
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
