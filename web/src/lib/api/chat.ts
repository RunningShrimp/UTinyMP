import type { components } from "../api.generated";
import {
  parseChatCards,
  parseChatLinks,
  type ChatCardSpec,
  type DeepLinkSpec,
} from "../validation";
import {
  BASE,
  asObject,
  authHeaders,
  getJson,
  postJson,
  readArray,
  readJson,
  readNumber,
  readObject,
  readString,
  resolveApiUrl,
  type JsonObject,
} from "./client";
import { parseTaskBrief, type TaskBrief } from "./projects";

// ---------------------------------------------------------------- 会话域（chat，T-M1-17/18）
//
// 契约源：src/ftflow/api/app.py 五条路由 + core/chat.py 消息协议对象
// （docs/design/agent-workflow/09-contracts.md §2/§5 为对照稿）。
// 字段名保持线上形状（snake_case），与 Job 同一口径。

export type ChatDecision = components["schemas"]["ApprovalDecisionRequest"]["decision"];

export type ConversationBrief = TaskBrief;

export type Conversation = {
  id: string;
  title: string;
  state: string;
  stage: string;
  project: string | null;
  job_id: string | null;
  brief: ConversationBrief | null;
  created_at: string;
  updated_at: string;
};

export type ChatTextContent = {
  text: string;
  cards?: ChatCardSpec[];
  links?: DeepLinkSpec[];
};

export type ChatToolCallContent = {
  call_id: string;
  name: string;
  params: JsonObject;
};

export type ChatToolResultContent = {
  call_id: string;
  ok: boolean;
  summary: string;
  job_id: string | null;
  exit_code: number | null;
};

export type ChatApprovalContent = {
  approval_id: string;
  kind: string;
  summary: string;
  diff_ref: string | null;
  expires_at: string;
};

export type ChatStageContent = {
  stage: string;
  from_state: string | null;
  to_state: string;
  note: string | null;
};

export type ChatErrorContent = {
  code: number;
  message: string;
  retryable: boolean;
  hint: string | null;
};

export type ChatFindingEvidence = {
  path: string;
  line: number | null;
  text: string;
};

export type ChatFinding = {
  id: string;
  signal: string;
  severity: string;
  conclusion: string;
  suggestion: string | null;
  evidence: ChatFindingEvidence[];
};

export type ChatTrainReportContent = {
  status: string;
  elapsed_s: number | null;
  epochs: number | null;
  final_loss: number | null;
  eval_loss: number | null;
  vram_peak_mib: number | null;
  tokens_per_s: number | null;
  findings: ChatFinding[];
  evidence: string[];
  buttons: string[];
  links?: DeepLinkSpec[];
};

export type ApprovalDetail = {
  approval_id: string;
  kind: string;
  payload: JsonObject;
  status: string;
  expires_at: string;
  created_at: string;
  decided_at: string | null;
  decided_by: string | null;
};

export type ChatTarget = {
  alias: string;
  label: string;
  kind: string;
  host: string | null;
  user: string | null;
  port: number | null;
  gpu: string | null;
  vram_gb: number | null;
};

export type ChatUploadResult = {
  upload_id: string;
  staging_path: string;
  filename: string;
  size_bytes: number;
  preview: JsonObject;
};

type ChatMessageFields = {
  seq: number;
  role: string;
  refs: string[];
  ts: string;
};

/** 消息协议对象 {seq, role, type, content, refs, ts}；content 按 type 判别（09 §2）。 */
export type ChatMessage =
  | (ChatMessageFields & { type: "text"; content: ChatTextContent })
  | (ChatMessageFields & { type: "tool_call"; content: ChatToolCallContent })
  | (ChatMessageFields & { type: "tool_result"; content: ChatToolResultContent })
  | (ChatMessageFields & { type: "approval"; content: ChatApprovalContent })
  | (ChatMessageFields & { type: "stage"; content: ChatStageContent })
  | (ChatMessageFields & { type: "error"; content: ChatErrorContent })
  | (ChatMessageFields & { type: "train_report"; content: ChatTrainReportContent });

export type CreateConversationResult = {
  conversation: Conversation;
  message: ChatMessage;
};

export type ConversationDetail = {
  conversation: Conversation;
  messages: ChatMessage[];
  /** 卡片当前状态表（approval_id → pending/approved/…）：历史会话恢复时
   * 判断卡片是否还能决策的依据（卡片消息是出卡时的快照）。 */
  approvals: Record<string, string>;
  approval_details?: Record<string, ApprovalDetail>;
  targets?: ChatTarget[];
  last_event_seq?: number;
};

/** 会话列表摘要（09 §5）：七字段，不含 brief 全文。 */
export type ConversationSummary = {
  id: string;
  title: string;
  state: string;
  stage: string;
  project: string | null;
  job_id: string | null;
  updated_at: string;
};

export type SendMessageResult = {
  accepted: boolean;
  seq: number;
  replayed: boolean;
};

export type ApprovalDecisionResult = {
  approval_id: string;
  status: string;
  replayed: boolean;
};

function parseConversation(value: unknown): Conversation | null {
  const obj = asObject(value);
  if (!obj) return null;
  const id = readString(obj, "id");
  if (id === null) return null;
  return {
    id,
    title: readString(obj, "title") ?? "",
    state: readString(obj, "state") ?? "",
    stage: readString(obj, "stage") ?? "",
    project: readString(obj, "project"),
    job_id: readString(obj, "job_id"),
    brief: parseTaskBrief(obj.brief),
    created_at: readString(obj, "created_at") ?? "",
    updated_at: readString(obj, "updated_at") ?? "",
  };
}

function parseMessageFields(obj: JsonObject): ChatMessageFields | null {
  const seq = readNumber(obj, "seq");
  const role = readString(obj, "role");
  const ts = readString(obj, "ts");
  if (seq === null || role === null || ts === null) return null;
  return {
    seq,
    role,
    refs: readArray(obj, "refs").filter((item): item is string => typeof item === "string"),
    ts,
  };
}



function parseTextContent(value: unknown): ChatTextContent | null {
  const obj = asObject(value);
  const text = obj ? readString(obj, "text") : null;
  if (!obj || text === null) return null;
  const cards = parseChatCards(obj.cards);
  const links = parseChatLinks(obj.links);
  return {
    text,
    ...(cards.length > 0 ? { cards } : {}),
    ...(links.length > 0 ? { links } : {}),
  };
}

function parseToolCallContent(value: unknown): ChatToolCallContent | null {
  const obj = asObject(value);
  if (!obj) return null;
  const callId = readString(obj, "call_id");
  const name = readString(obj, "name");
  if (callId === null || name === null) return null;
  return { call_id: callId, name, params: readObject(obj, "params") ?? {} };
}

function parseToolResultContent(value: unknown): ChatToolResultContent | null {
  const obj = asObject(value);
  if (!obj) return null;
  const callId = readString(obj, "call_id");
  const summary = readString(obj, "summary");
  const ok = obj.ok;
  if (callId === null || summary === null || typeof ok !== "boolean") return null;
  return {
    call_id: callId,
    ok,
    summary,
    job_id: readString(obj, "job_id"),
    exit_code: readNumber(obj, "exit_code"),
  };
}

function parseApprovalContent(value: unknown): ChatApprovalContent | null {
  const obj = asObject(value);
  if (!obj) return null;
  const approvalId = readString(obj, "approval_id");
  const kind = readString(obj, "kind");
  const summary = readString(obj, "summary");
  const expiresAt = readString(obj, "expires_at");
  if (approvalId === null || kind === null || summary === null || expiresAt === null) return null;
  return {
    approval_id: approvalId,
    kind,
    summary,
    diff_ref: readString(obj, "diff_ref"),
    expires_at: expiresAt,
  };
}

function parseStageContent(value: unknown): ChatStageContent | null {
  const obj = asObject(value);
  if (!obj) return null;
  const stage = readString(obj, "stage");
  const toState = readString(obj, "to_state");
  if (stage === null || toState === null) return null;
  return {
    stage,
    to_state: toState,
    from_state: readString(obj, "from_state"),
    note: readString(obj, "note"),
  };
}

function parseErrorContent(value: unknown): ChatErrorContent | null {
  const obj = asObject(value);
  if (!obj) return null;
  const code = readNumber(obj, "code");
  const message = readString(obj, "message");
  const retryable = obj.retryable;
  if (code === null || message === null || typeof retryable !== "boolean") return null;
  return { code, message, retryable, hint: readString(obj, "hint") };
}

function parseFindingEvidence(value: unknown): ChatFindingEvidence | null {
  const obj = asObject(value);
  if (!obj) return null;
  const path = readString(obj, "path");
  if (path === null) return null;
  return {
    path,
    line: readNumber(obj, "line"),
    text: readString(obj, "text") ?? "",
  };
}

function parseChatFinding(value: unknown): ChatFinding | null {
  const obj = asObject(value);
  if (!obj) return null;
  const conclusion = readString(obj, "conclusion") ?? readString(obj, "message") ?? "";
  const signal = readString(obj, "signal") ?? "";
  if (!conclusion && !signal) return null;
  return {
    id: readString(obj, "id") ?? "",
    signal,
    severity: readString(obj, "severity") ?? "info",
    conclusion,
    suggestion: readString(obj, "suggestion"),
    evidence: readArray(obj, "evidence")
      .map(parseFindingEvidence)
      .filter((item): item is ChatFindingEvidence => item !== null),
  };
}

function parseTrainReportContent(value: unknown): ChatTrainReportContent | null {
  const obj = asObject(value);
  if (!obj) return null;
  const status = readString(obj, "status");
  if (status === null) return null;
  const links = parseChatLinks(obj.links);
  return {
    status,
    elapsed_s: readNumber(obj, "elapsed_s"),
    epochs: readNumber(obj, "epochs"),
    final_loss: readNumber(obj, "final_loss"),
    eval_loss: readNumber(obj, "eval_loss"),
    vram_peak_mib: readNumber(obj, "vram_peak_mib"),
    tokens_per_s: readNumber(obj, "tokens_per_s"),
    findings: readArray(obj, "findings")
      .map(parseChatFinding)
      .filter((finding): finding is ChatFinding => finding !== null),
    evidence: readArray(obj, "evidence").filter(
      (item): item is string => typeof item === "string",
    ),
    buttons: readArray(obj, "buttons").filter((item): item is string => typeof item === "string"),
    ...(links.length > 0 ? { links } : {}),
  };
}

/** 解析会话详情返回的审批完整记录（payload 原样透传为 JsonObject）。 */
export function parseApprovalDetail(raw: unknown): ApprovalDetail | null {
  const obj = asObject(raw);
  if (!obj) return null;
  const approvalId = readString(obj, "approval_id");
  const kind = readString(obj, "kind");
  const status = readString(obj, "status");
  if (approvalId === null || kind === null || status === null) return null;
  return {
    approval_id: approvalId,
    kind,
    payload: readObject(obj, "payload") ?? {},
    status,
    expires_at: readString(obj, "expires_at") ?? "",
    created_at: readString(obj, "created_at") ?? "",
    decided_at: readString(obj, "decided_at"),
    decided_by: readString(obj, "decided_by"),
  };
}

/** 解析公开执行目标（严格白名单字段，绝不读取或暴露 key）。 */
export function parseChatTarget(raw: unknown): ChatTarget | null {
  const obj = asObject(raw);
  if (!obj) return null;
  const alias = readString(obj, "alias")?.trim() ?? "";
  if (!alias) return null;
  const hw = readObject(obj, "hardware");
  const gpu =
    readString(obj, "gpu") ?? (hw ? readString(hw, "gpu_name") ?? readString(hw, "name") : null);
  const rawVramGb = readNumber(obj, "vram_gb") ?? (hw ? readNumber(hw, "vram_gb") : null);
  const rawVramMib = hw ? readNumber(hw, "vram_total_mib") : null;
  const vramGb =
    rawVramGb !== null && Number.isFinite(rawVramGb)
      ? rawVramGb
      : rawVramMib !== null && Number.isFinite(rawVramMib) && rawVramMib > 0
        ? Math.round((rawVramMib / 1024) * 10) / 10
        : null;
  const rawPort = readNumber(obj, "port");
  return {
    alias,
    label: readString(obj, "label") ?? (alias === "local" ? "本机" : alias),
    kind: readString(obj, "kind") ?? (alias === "local" ? "local" : "ssh"),
    host: readString(obj, "host"),
    user: readString(obj, "user"),
    port: rawPort !== null && Number.isFinite(rawPort) ? rawPort : null,
    gpu,
    vram_gb: vramGb,
  };
}

/** 消息协议对象解析：type 与 content 形状不符时返回 null（服务端写入时已校验，正常不发生）。 */
export function parseChatMessage(value: unknown): ChatMessage | null {
  const obj = asObject(value);
  if (!obj) return null;
  const fields = parseMessageFields(obj);
  const type = readString(obj, "type");
  if (!fields || type === null) return null;
  if (type === "text") {
    const content = parseTextContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  if (type === "tool_call") {
    const content = parseToolCallContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  if (type === "tool_result") {
    const content = parseToolResultContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  if (type === "approval") {
    const content = parseApprovalContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  if (type === "stage") {
    const content = parseStageContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  if (type === "error") {
    const content = parseErrorContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  if (type === "train_report") {
    const content = parseTrainReportContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  return null;
}

/** 新建会话（09 §5 201）：input 必填，title 可选；同键重放返回同一会话与首条消息。 */
export async function createConversation(
  token: string,
  input: string,
  title: string | null,
  idempotencyKey: string,
): Promise<CreateConversationResult> {
  const body = await postJson("/conversations", token, { input, title }, idempotencyKey);
  const obj = asObject(body);
  const conversation = obj ? parseConversation(obj.conversation) : null;
  const message = obj ? parseChatMessage(obj.message) : null;
  if (!obj || !conversation || !message) throw new Error("新建会话响应不合法");
  return { conversation, message };
}

const UNSAFE_RECORD_KEYS = new Set(["__proto__", "constructor", "prototype"]);

/** 会话详情：conversation 行 + since_seq 之后的消息（M1 前端全量拉，sinceSeq 留增量口）。 */
export async function getConversation(
  token: string,
  cid: string,
  sinceSeq = 0,
): Promise<ConversationDetail> {
  const query = sinceSeq > 0 ? `?since_seq=${sinceSeq}` : "";
  const body = await getJson(`/conversations/${encodeURIComponent(cid)}${query}`, token);
  const obj = asObject(body);
  const conversation = obj ? parseConversation(obj.conversation) : null;
  if (!obj || !conversation) throw new Error("会话详情响应不合法");
  const messages = readArray(obj, "messages")
    .map(parseChatMessage)
    .filter((message): message is ChatMessage => message !== null);
  const approvals: Record<string, string> = {};
  const rawApprovals = asObject(obj.approvals) ?? {};
  for (const [approvalId, status] of Object.entries(rawApprovals)) {
    if (UNSAFE_RECORD_KEYS.has(approvalId)) continue;
    if (typeof status === "string") approvals[approvalId] = status;
  }
  const approvalDetails: Record<string, ApprovalDetail> = {};
  const rawDetails = asObject(obj.approval_details) ?? {};
  for (const [approvalId, rawDetail] of Object.entries(rawDetails)) {
    if (UNSAFE_RECORD_KEYS.has(approvalId)) continue;
    const parsed = parseApprovalDetail(rawDetail);
    if (parsed !== null) approvalDetails[approvalId] = parsed;
  }
  const targets = readArray(obj, "targets")
    .map(parseChatTarget)
    .filter((target): target is ChatTarget => target !== null);
  const rawSeq = readNumber(obj, "last_event_seq");
  const lastEventSeq =
    rawSeq !== null && Number.isSafeInteger(rawSeq) && rawSeq >= 0 ? rawSeq : 0;
  return {
    conversation,
    messages,
    approvals,
    approval_details: approvalDetails,
    targets,
    last_event_seq: lastEventSeq,
  };
}

/** 会话列表（09 §5）：GUI 恢复/接管既有会话的入口，按 updated_at 倒序。 */
export async function listConversations(
  token: string,
  limit = 20,
): Promise<ConversationSummary[]> {
  const body = await getJson(`/conversations?limit=${limit}`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("会话列表响应不合法");
  return readArray(obj, "conversations")
    .map((item): ConversationSummary | null => {
      const row = asObject(item);
      const id = row ? readString(row, "id") : null;
      if (!row || id === null) return null;
      return {
        id,
        title: readString(row, "title") ?? "",
        state: readString(row, "state") ?? "",
        stage: readString(row, "stage") ?? "",
        project: readString(row, "project"),
        job_id: readString(row, "job_id"),
        updated_at: readString(row, "updated_at") ?? "",
      };
    })
    .filter((row): row is ConversationSummary => row !== null);
}

/** 追加用户消息（09 §5 202）：M1 在请求内同步跑完一回合，返回即含本回合产物。 */
export async function sendMessage(
  token: string,
  cid: string,
  content: string,
  idempotencyKey: string,
): Promise<SendMessageResult> {
  const body = await postJson(
    `/conversations/${encodeURIComponent(cid)}/messages`,
    token,
    { content },
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("发送消息响应不合法");
  return {
    accepted: obj.accepted === true,
    seq: readNumber(obj, "seq") ?? 0,
    replayed: obj.replayed === true,
  };
}

/** 审批决策（09 §3 200）。已决策 409 码 32：ApiError.type=urn:ftflow:error:approval-decided。 */
export async function decideApproval(
  token: string,
  cid: string,
  approvalId: string,
  decision: ChatDecision,
  note: string | null,
  idempotencyKey: string,
  options?: { target?: string | null },
): Promise<ApprovalDecisionResult> {
  const trimmedTarget = options?.target?.trim() ?? "";
  const payload: JsonObject = { decision, note };
  if (trimmedTarget) payload.target = trimmedTarget;
  const body = await postJson(
    `/conversations/${encodeURIComponent(cid)}/approvals/${encodeURIComponent(approvalId)}`,
    token,
    payload,
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("审批决策响应不合法");
  return {
    approval_id: readString(obj, "approval_id") ?? approvalId,
    status: readString(obj, "status") ?? "",
    replayed: obj.replayed === true,
  };
}

/** 建工程前会话级原始流式上传（与 uploadDataFile 同一零依赖二进制流协议）。 */
export async function uploadConversationData(
  cid: string,
  token: string,
  file: File,
): Promise<ChatUploadResult> {
  const response = await fetch(
    resolveApiUrl(`${BASE}/conversations/${encodeURIComponent(cid)}/uploads`),
    {
      method: "POST",
      headers: {
        ...authHeaders(token),
        "Content-Type": "application/octet-stream",
        "X-Filename": encodeURIComponent(file.name),
      },
      body: file,
    },
  );
  const body = await readJson(response);
  const obj = asObject(body);
  const uploadId = obj ? readString(obj, "upload_id") : null;
  const stagingPath = obj ? readString(obj, "staging_path") : null;
  if (!obj || uploadId === null || stagingPath === null) {
    throw new Error("会话上传响应不合法");
  }
  const rawSize = readNumber(obj, "size_bytes");
  return {
    upload_id: uploadId,
    staging_path: stagingPath,
    filename: readString(obj, "filename") ?? file.name,
    size_bytes: rawSize !== null && Number.isFinite(rawSize) && rawSize >= 0 ? rawSize : file.size,
    preview: readObject(obj, "preview") ?? {},
  };
}

