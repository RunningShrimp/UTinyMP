import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type RefObject,
} from "react";
import {
  ApiError,
  createConversation,
  decideApproval,
  errorText,
  getConversation,
  listConversations,
  newIdempotencyKey,
  sendMessage,
  type ApprovalDetail,
  type ChatApprovalContent,
  type ChatDecision,
  type ChatFinding,
  type ChatMessage,
  type ChatTarget,
  type ChatTrainReportContent,
  type Conversation,
  type ConversationBrief,
  type ConversationDetail,
  type ConversationSummary,
} from "../lib/api";
import { CHAT_TERMINAL_STATES, openConversationEvents } from "../lib/chat";
import { shouldReloadCreatedConversation } from "../lib/m1a_fixes";
import { shouldReopenStream, type DeepLinkSpec } from "../lib/m2c_helpers";
import {
  ChatContextBar,
  ChatEmbeddedCards,
  DeployTargetApprovalCard,
} from "./ChatActionCards";
import { ChatDataUploadCard } from "./ChatDataUploadCard";

/** 卡片决策的本地视图：服务端在会话详情里给审批当前状态表（approvals），
 *  打开会话时 seed 进来；本次会话内的新决策与 409 approval-decided 兜底
 *  叠加在其上。 */
type CardDecision = "approved" | "rejected" | "expired" | "decided";

/** 上次打开的会话：刷新/切视图后自动恢复，避免审批中的会话丢失入口。 */
const LAST_CID_KEY = "ftflow:last-conversation";

export type ChatViewProps = {
  token: string;
  simpleMode?: boolean;
  onNavigateDeepLink?: (link: DeepLinkSpec) => void;
  onProjectsChanged?: (projectName?: string | null) => void;
  onAuthError?: (error: unknown) => void;
};

type CardContext = {
  brief: ConversationBrief | null;
  approvalDetails: Readonly<Record<string, ApprovalDetail>>;
  targets: readonly ChatTarget[];
  decisionOf: (approvalId: string) => CardDecision | null;
  decisionBusy: string | null;
  sending: boolean;
  simpleMode: boolean;
  onDecide: (approvalId: string, decision: ChatDecision, target?: string) => void;
  onRevise: (text: string) => void;
  onQuickReply: (text: string) => void;
  onNavigateDeepLink?: (link: DeepLinkSpec) => void;
  onOpenUpload: () => void;
  onReopen: () => void;
};

function safeReadLastCid(): string | null {
  try {
    return localStorage.getItem(LAST_CID_KEY);
  } catch {
    return null;
  }
}

function safeWriteLastCid(id: string): void {
  try {
    localStorage.setItem(LAST_CID_KEY, id);
  } catch {
    // 受限环境（隐私模式/配额耗尽）下忽略本地缓存写入异常
  }
}

function safeClearLastCid(): void {
  try {
    localStorage.removeItem(LAST_CID_KEY);
  } catch {
    // 受限环境下忽略本地缓存清理异常
  }
}

function isUnauthorizedError(cause: unknown): boolean {
  return cause instanceof ApiError && cause.status === 401;
}

function reportAuthError(cause: unknown, onAuthError?: (error: unknown) => void): void {
  if (isUnauthorizedError(cause)) onAuthError?.(cause);
}

function readApprovalDetail(
  details: Readonly<Record<string, ApprovalDetail>>,
  approvalId: string,
): ApprovalDetail | undefined {
  return Object.prototype.hasOwnProperty.call(details, approvalId)
    ? details[approvalId]
    : undefined;
}

function sortMessages(messages: ChatMessage[]): ChatMessage[] {
  return [...messages].sort((a, b) => a.seq - b.seq);
}

function normalizeDecision(status: string): CardDecision {
  if (status === "approved") return "approved";
  if (status === "rejected") return "rejected";
  if (status === "expired") return "expired";
  return "decided";
}

/** 已决策的卡片按服务端状态 seed；pending 不 seed（卡片保持可决策）。 */
function decisionsFromDetail(detail: ConversationDetail): Record<string, CardDecision> {
  const seeded: Record<string, CardDecision> = {};
  for (const [approvalId, status] of Object.entries(detail.approvals)) {
    if (status !== "pending") seeded[approvalId] = normalizeDecision(status);
  }
  return seeded;
}

function stateBadgeClass(state: string): string {
  if (state === "done") return "badge ok";
  if (state === "failed" || state === "cancelled") return "badge bad";
  return "badge";
}

function findingSeverityClass(severity: string): string {
  if (severity === "error" || severity === "critical") return "badge bad";
  if (severity === "warn" || severity === "warning") return "badge warn";
  return "badge";
}

function DecisionBadge({ decision }: { decision: CardDecision | null }) {
  if (decision === null) return <span className="badge">待决策</span>;
  switch (decision) {
    case "approved":
      return <span className="badge ok">已批准</span>;
    case "rejected":
      return <span className="badge bad">已驳回</span>;
    case "expired":
      return <span className="badge warn">已过期</span>;
    case "decided":
      return <span className="badge bad">已决策</span>;
    default: {
      const exhaustive: never = decision;
      return exhaustive;
    }
  }
}

function BriefCardActions({
  approvalId,
  context,
}: {
  approvalId: string;
  context: CardContext;
}) {
  const [reviseText, setReviseText] = useState("");
  return (
    <>
      <div className="chat-revise">
        <input
          placeholder="修改诉求：说要改哪里，提交后重新生成简报"
          value={reviseText}
          onChange={(event) => setReviseText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && reviseText.trim()) context.onRevise(reviseText);
          }}
        />
        <button
          type="button"
          onClick={() => context.onRevise(reviseText)}
          disabled={context.decisionBusy !== null || !reviseText.trim()}
        >
          提交修改
        </button>
      </div>
      <div className="chat-card-actions">
        <button
          type="button"
          onClick={() => context.onDecide(approvalId, "approve")}
          disabled={context.decisionBusy !== null}
        >
          {context.decisionBusy === approvalId ? "提交中…" : "批准"}
        </button>
        <button
          type="button"
          onClick={() => context.onDecide(approvalId, "reject")}
          disabled={context.decisionBusy !== null}
        >
          驳回
        </button>
      </div>
    </>
  );
}

/** 简报卡（approval kind=brief）：字段只读展示 + 修改诉求走 revise 流。 */
function BriefCard({
  approval,
  context,
}: {
  approval: ChatApprovalContent;
  context: CardContext;
}) {
  const pending = context.decisionOf(approval.approval_id) === null;
  const brief = context.brief;
  const acceptance = brief?.acceptance ?? [];
  return (
    <div className="chat-card">
      <div className="chat-card-head">
        <strong>简报确认</strong>
        <span className="mono">{approval.approval_id}</span>
        <DecisionBadge decision={context.decisionOf(approval.approval_id)} />
      </div>
      <dl className="kv">
        <dt>背景</dt>
        <dd>{brief?.background || "—"}</dd>
        <dt>目标</dt>
        <dd>{brief?.goal || "—"}</dd>
        <dt>非目标</dt>
        <dd>{(brief?.non_goals ?? []).join("；") || "—"}</dd>
        <dt>验收</dt>
        <dd>
          {acceptance.length === 0 ? (
            "—"
          ) : (
            <ul className="chat-acceptance">
              {acceptance.map((item) => (
                <li key={item.criterion}>
                  {item.criterion}
                  <span className="muted"> · {item.how_to_verify}</span>
                </li>
              ))}
            </ul>
          )}
        </dd>
      </dl>
      {pending ? <BriefCardActions approvalId={approval.approval_id} context={context} /> : null}
    </div>
  );
}

/** 通用审批卡（kind≠brief）：summary + diff_ref 文案 + 批准/驳回。 */
function GenericApprovalCard({
  approval,
  context,
}: {
  approval: ChatApprovalContent;
  context: CardContext;
}) {
  const pending = context.decisionOf(approval.approval_id) === null;
  return (
    <div className="chat-card">
      <div className="chat-card-head">
        <strong>审批 · {approval.kind}</strong>
        <span className="mono">{approval.approval_id}</span>
        <DecisionBadge decision={context.decisionOf(approval.approval_id)} />
      </div>
      <p className="chat-summary">{approval.summary}</p>
      {approval.diff_ref ? (
        <p className="muted">
          差异/产物：<code className="cli">{approval.diff_ref}</code>
        </p>
      ) : null}
      {pending ? (
        <div className="chat-card-actions">
          <button
            type="button"
            onClick={() => context.onDecide(approval.approval_id, "approve")}
            disabled={context.decisionBusy !== null}
          >
            {context.decisionBusy === approval.approval_id ? "提交中…" : "批准"}
          </button>
          <button
            type="button"
            onClick={() => context.onDecide(approval.approval_id, "reject")}
            disabled={context.decisionBusy !== null}
          >
            驳回
          </button>
        </div>
      ) : null}
    </div>
  );
}

function FindingItem({ finding }: { finding: ChatFinding }) {
  return (
    <li className="chat-finding-item">
      <div className="chat-finding-head">
        <span className={findingSeverityClass(finding.severity)}>{finding.severity}</span>
        {finding.signal ? <span className="mono muted">{finding.signal}</span> : null}
        <span>{finding.conclusion}</span>
      </div>
      {finding.suggestion ? (
        <p className="muted small chat-finding-note">建议：{finding.suggestion}</p>
      ) : null}
      {finding.evidence.length > 0 ? (
        <ul className="chat-finding-evidence">
          {finding.evidence.map((ev, index) => (
            <li key={`${ev.path}:${ev.line ?? index}`} className="mono small muted">
              {ev.path}
              {ev.line !== null ? `:${ev.line}` : ""}
              {ev.text ? ` — ${ev.text}` : ""}
            </li>
          ))}
        </ul>
      ) : null}
    </li>
  );
}

function TrainReportMetrics({ content }: { content: ChatTrainReportContent }) {
  return (
    <dl className="kv">
      <dt>耗时</dt>
      <dd className="mono">{content.elapsed_s !== null ? `${content.elapsed_s}s` : "—"}</dd>
      <dt>epoch</dt>
      <dd className="mono">{content.epochs ?? "—"}</dd>
      <dt>final loss</dt>
      <dd className="mono">{content.final_loss ?? "—"}</dd>
      <dt>eval loss</dt>
      <dd className="mono">{content.eval_loss ?? "—"}</dd>
      <dt>显存峰值</dt>
      <dd className="mono">
        {content.vram_peak_mib !== null ? `${content.vram_peak_mib} MiB` : "—"}
      </dd>
      <dt>吞吐</dt>
      <dd className="mono">
        {content.tokens_per_s !== null ? `${content.tokens_per_s} tok/s` : "—"}
      </dd>
    </dl>
  );
}

function TrainReportFindings({ findings }: { findings: ChatFinding[] }) {
  if (findings.length === 0) return null;
  return (
    <div className="chat-findings">
      <p className="muted chat-evidence-title">诊断结论：</p>
      <ul className="chat-findings-list">
        {findings.map((finding, index) => (
          <FindingItem key={finding.id || `${finding.signal}:${index}`} finding={finding} />
        ))}
      </ul>
    </div>
  );
}

function TrainReportEvidence({ evidence }: { evidence: string[] }) {
  if (evidence.length === 0) return null;
  return (
    <>
      <p className="muted chat-evidence-title">证据：</p>
      <ul className="chat-evidence">
        {evidence.map((path) => (
          <li key={path}>
            <span className="mono">{path}</span>
          </li>
        ))}
      </ul>
    </>
  );
}

function TrainReportQuickReplies({
  buttons,
  disabled,
  onQuickReply,
}: {
  buttons: string[];
  disabled: boolean;
  onQuickReply: (text: string) => void;
}) {
  if (buttons.length === 0) return null;
  return (
    <div className="chat-card-actions chat-quick-replies">
      {buttons.map((label) => (
        <button key={label} type="button" disabled={disabled} onClick={() => onQuickReply(label)}>
          {label}
        </button>
      ))}
    </div>
  );
}

/** 训练报告卡：关键数字 + findings 诊断结论 + evidence 路径 + 快捷回复按钮（EXT-11）。 */
function TrainReportCard({
  content,
  context,
}: {
  content: ChatTrainReportContent;
  context: CardContext;
}) {
  return (
    <div className="chat-card">
      <div className="chat-card-head">
        <strong>训练报告</strong>
        <span className={`badge ${content.status === "succeeded" ? "ok" : "bad"}`}>
          {content.status}
        </span>
        {content.findings.length > 0 ? (
          <span className="muted">诊断结论 {content.findings.length} 条</span>
        ) : null}
      </div>
      <TrainReportMetrics content={content} />
      <TrainReportFindings findings={content.findings} />
      <TrainReportEvidence evidence={content.evidence} />
      <TrainReportQuickReplies
        buttons={content.buttons}
        disabled={context.sending}
        onQuickReply={context.onQuickReply}
      />
      <ChatEmbeddedCards
        links={content.links}
        disabled={context.sending}
        onNavigateDeepLink={context.onNavigateDeepLink}
      />
    </div>
  );
}

function ApprovalRow({
  approval,
  context,
}: {
  approval: ChatApprovalContent;
  context: CardContext;
}) {
  if (approval.kind === "brief") return <BriefCard approval={approval} context={context} />;
  if (approval.kind === "deploy") {
    const status = context.decisionOf(approval.approval_id) ?? "pending";
    const busy = context.decisionBusy === approval.approval_id;
    const disabled = context.decisionBusy !== null && !busy;
    return (
      <DeployTargetApprovalCard
        approvalId={approval.approval_id}
        kind={approval.kind}
        summary={approval.summary}
        status={status}
        detail={readApprovalDetail(context.approvalDetails, approval.approval_id)}
        targets={context.targets}
        busy={busy}
        disabled={disabled}
        onDecide={context.onDecide}
        onNavigateDeepLink={context.onNavigateDeepLink}
      />
    );
  }
  return <GenericApprovalCard approval={approval} context={context} />;
}

function TextMessageRow({
  message,
  context,
}: {
  message: Extract<ChatMessage, { type: "text" }>;
  context: CardContext;
}) {
  const rowClass = `chat-row ${message.role === "user" ? "user" : "assistant"}`;
  const hasEmbedded =
    (message.content.cards?.length ?? 0) > 0 || (message.content.links?.length ?? 0) > 0;
  if (!hasEmbedded) {
    return (
      <div className={rowClass}>
        <div className="chat-bubble">{message.content.text}</div>
      </div>
    );
  }
  return (
    <div className="chat-m2c-message-stack">
      <div className={rowClass}>
        <div className="chat-bubble">{message.content.text}</div>
      </div>
      <ChatEmbeddedCards
        cards={message.content.cards}
        links={message.content.links}
        disabled={context.sending}
        onSendMessage={context.onQuickReply}
        onNavigateDeepLink={context.onNavigateDeepLink}
        onOpenUpload={context.onOpenUpload}
        onReopen={context.onReopen}
      />
    </div>
  );
}

function ToolResultRow({
  message,
  simpleMode,
}: {
  message: Extract<ChatMessage, { type: "tool_result" }>;
  simpleMode: boolean;
}) {
  const detailPayload: Record<string, unknown> = {
    call_id: message.content.call_id,
    ok: message.content.ok,
    summary: message.content.summary,
    ...(message.content.job_id ? { job_id: message.content.job_id } : {}),
    ...(message.content.exit_code !== null ? { exit_code: message.content.exit_code } : {}),
    ...(message.refs.length > 0 ? { refs: message.refs } : {}),
  };
  return (
    <details className="chat-tool-details">
      <summary className="chat-tool-summary">
        {simpleMode ? "步骤结果" : "tool_result"} ·{" "}
        {message.content.ok ? "成功" : "失败"} · {message.content.summary}
      </summary>
      <pre className="chat-tool-json">{JSON.stringify(detailPayload, null, 2)}</pre>
    </details>
  );
}

/** 单条消息：按 role/type 决定形态；tool_call/tool_result 原始 JSON 折叠进 <details>。 */
const MessageRow = memo(function MessageRow({
  message,
  context,
}: {
  message: ChatMessage;
  context: CardContext;
}) {
  switch (message.type) {
    case "approval":
      return <ApprovalRow approval={message.content} context={context} />;
    case "stage":
      return (
        <div className="chat-stage">
          阶段 · {message.content.stage}
          {message.content.note ? ` · ${message.content.note}` : ""}
        </div>
      );
    case "error":
      return (
        <div className="chat-error">
          {message.content.message}
          {message.content.hint ? `\n提示：${message.content.hint}` : ""}
        </div>
      );
    case "train_report":
      return <TrainReportCard content={message.content} context={context} />;
    case "tool_call":
      return (
        <details className="chat-tool-details">
          <summary className="chat-tool-summary">
            {context.simpleMode
              ? `执行步骤：${message.content.name}（点击展开参数）`
              : `tool_call · ${message.content.name} (${message.content.call_id})`}
          </summary>
          <pre className="chat-tool-json">{JSON.stringify(message.content.params, null, 2)}</pre>
        </details>
      );
    case "tool_result":
      return <ToolResultRow message={message} simpleMode={context.simpleMode} />;
    case "text":
      return <TextMessageRow message={message} context={context} />;
    default: {
      const exhaustive: never = message;
      return exhaustive;
    }
  }
});

/** 底部输入栏（PERF-12）：独立持有 input 状态，避免每次击键重渲染整棵历史消息树。 */
function ChatInputBar({
  sending,
  inputRef,
  onSend,
}: {
  sending: boolean;
  inputRef?: RefObject<HTMLInputElement | null>;
  onSend: (text: string) => Promise<boolean>;
}) {
  const [input, setInput] = useState("");

  async function submit(): Promise<void> {
    const trimmed = input.trim();
    if (!trimmed || sending) return;
    const ok = await onSend(trimmed);
    if (ok) setInput("");
  }

  return (
    <div className="chat-input">
      <input
        ref={inputRef}
        placeholder="输入消息，Enter 发送"
        value={input}
        disabled={sending}
        onChange={(event) => setInput(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.nativeEvent.isComposing) void submit();
        }}
      />
      <button type="button" onClick={() => void submit()} disabled={sending || !input.trim()}>
        {sending ? "发送中…" : "发送"}
      </button>
    </div>
  );
}

/** 新建会话输入表单：同样独立持有表单输入，与会话列表隔离。 */
function NewConversationBar({
  creating,
  onCreate,
}: {
  creating: boolean;
  onCreate: (input: string, title: string | null) => Promise<boolean>;
}) {
  const [input, setInput] = useState("");
  const [title, setTitle] = useState("");

  async function submit(): Promise<void> {
    const trimmed = input.trim();
    if (!trimmed || creating) return;
    const ok = await onCreate(trimmed, title.trim() || null);
    if (ok) {
      setInput("");
      setTitle("");
    }
  }

  return (
    <div className="target-form">
      <input
        placeholder="输入你的微调目标即可开始，如：我想做一个客服工单分类助手（数据与参数可后续补充）"
        value={input}
        onChange={(event) => setInput(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.nativeEvent.isComposing) void submit();
        }}
      />
      <input
        placeholder="标题（可选）"
        value={title}
        onChange={(event) => setTitle(event.target.value)}
      />
      <button type="button" onClick={() => void submit()} disabled={creating || !input.trim()}>
        {creating ? "创建中…" : "新建会话"}
      </button>
    </div>
  );
}

function ChatEmptyState({
  recent,
  restoring,
  error,
  creating,
  onOpen,
  onCreate,
}: {
  recent: ConversationSummary[];
  restoring: boolean;
  error: string | null;
  creating: boolean;
  onOpen: (id: string) => void;
  onCreate: (input: string, title: string | null) => Promise<boolean>;
}) {
  return (
    <section className="card">
      <h3>对话工作流</h3>
      <p className="muted">
        只需一句话说明你的微调目标（如“我想做一个客服工单分类助手”）。还没有数据或指标也可以先开始，
        助手会引导你上传数据、选择公开数据集或生成合成数据，并在关键步骤给出确认卡片。
      </p>
      {recent.length > 0 ? (
        <div className="recent-conversations">
          <p className="muted small">最近会话（含等待审批的）</p>
          {recent.map((item) => (
            <button
              key={item.id}
              type="button"
              disabled={creating}
              onClick={() => onOpen(item.id)}
            >
              {item.title || item.id} · {item.state} · {item.stage}
            </button>
          ))}
        </div>
      ) : restoring ? (
        <p className="muted small">读取会话列表…</p>
      ) : null}
      {error ? (
        <p className="banner" style={{ color: "var(--bad)" }}>
          {error}
        </p>
      ) : null}
      <NewConversationBar creating={creating} onCreate={onCreate} />
    </section>
  );
}

function ChatHeader({
  conversation,
  pendingCount,
  streamLost,
  onLeave,
  onReconnect,
}: {
  conversation: Conversation;
  pendingCount: number;
  streamLost: boolean;
  onLeave: () => void;
  onReconnect: () => void;
}) {
  return (
    <div className="chat-head">
      <h1>{conversation.title || conversation.id}</h1>
      <span className={stateBadgeClass(conversation.state)}>{conversation.state}</span>
      <span className="badge">{conversation.stage}</span>
      <span className="badge">待审批 {pendingCount}</span>
      {streamLost ? <span className="badge bad">事件流已断开</span> : null}
      <span className="spacer" />
      <button type="button" onClick={onLeave}>
        会话列表
      </button>
      {streamLost ? (
        <button type="button" onClick={onReconnect}>
          重新连接
        </button>
      ) : null}
    </div>
  );
}

async function loadCreatedConversationDetail(
  token: string,
  result: { conversation: Conversation; message: ChatMessage },
  onAuthError?: (error: unknown) => void,
): Promise<{ detail: ConversationDetail; detailError: string | null }> {
  let detail: ConversationDetail = {
    conversation: result.conversation,
    messages: [result.message],
    approvals: {},
    approval_details: {},
    targets: [],
    last_event_seq: 0,
  };
  let detailError: string | null = null;
  if (shouldReloadCreatedConversation(result.conversation.state, CHAT_TERMINAL_STATES)) {
    try {
      detail = await getConversation(token, result.conversation.id, 0);
    } catch (detailCause) {
      reportAuthError(detailCause, onAuthError);
      detailError = errorText(detailCause);
    }
  }
  return { detail, detailError };
}

function resolveCreateFailureMessage(
  detail: ConversationDetail,
  detailError: string | null,
): string | null {
  if (detailError !== null) return detailError;
  if (detail.conversation.state === "failed" && !detail.messages.some((m) => m.type === "error")) {
    return "会话首轮执行失败，请检查后端日志或补充输入重试。";
  }
  return null;
}

export default function ChatView({
  token,
  simpleMode = true,
  onNavigateDeepLink,
  onProjectsChanged,
  onAuthError,
}: ChatViewProps) {
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sending, setSending] = useState(false);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [decided, setDecided] = useState<Record<string, CardDecision>>({});
  const [approvalDetails, setApprovalDetails] = useState<Record<string, ApprovalDetail>>({});
  const [targets, setTargets] = useState<ChatTarget[]>([]);
  const [lastEventSeq, setLastEventSeq] = useState(0);
  const [showUploadCard, setShowUploadCard] = useState(false);
  const [decisionBusy, setDecisionBusy] = useState<string | null>(null);
  const [streamLost, setStreamLost] = useState(false);
  const [streamEpoch, setStreamEpoch] = useState(0);
  const [recent, setRecent] = useState<ConversationSummary[]>([]);
  const [restoring, setRestoring] = useState(true);
  const mountedRef = useRef(true);
  const switchSeqRef = useRef(0);
  const sendingRef = useRef(false);
  const creatingRef = useRef(false);
  const decisionBusyRef = useRef(false);
  const approvalKeys = useRef(new Map<string, string>());
  const lastEventSeqRef = useRef(0);
  const prevProjectRef = useRef<string | null>(null);
  const onProjectsChangedRef = useRef(onProjectsChanged);
  const onAuthErrorRef = useRef(onAuthError);
  const tokenRef = useRef(token);
  const chatInputRef = useRef<HTMLInputElement | null>(null);
  const cid = conversation?.id ?? null;
  const cidRef = useRef<string | null>(cid);
  cidRef.current = cid;
  tokenRef.current = token;
  onProjectsChangedRef.current = onProjectsChanged;
  onAuthErrorRef.current = onAuthError;
  // 最新会话状态给流 effect 判断「已终态不再订阅」用，避免把 state 放进依赖造成反复重连。
  const stateRef = useRef<string | null>(null);
  stateRef.current = conversation?.state ?? null;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      sendingRef.current = false;
      creatingRef.current = false;
      decisionBusyRef.current = false;
    };
  }, []);

  const notifyProjectIfChanged = useCallback((nextProject: string | null): void => {
    if (!nextProject) {
      prevProjectRef.current = null;
      return;
    }
    if (prevProjectRef.current !== nextProject) {
      prevProjectRef.current = nextProject;
      onProjectsChangedRef.current?.(nextProject);
    }
  }, []);

  const applyDetail = useCallback(
    (detail: ConversationDetail): void => {
      const nextSeq = detail.last_event_seq ?? 0;
      lastEventSeqRef.current = nextSeq;
      stateRef.current = detail.conversation.state;
      cidRef.current = detail.conversation.id;
      setConversation(detail.conversation);
      setMessages(sortMessages(detail.messages));
      setDecided(decisionsFromDetail(detail));
      setApprovalDetails(detail.approval_details ?? {});
      setTargets(detail.targets ?? []);
      setLastEventSeq(nextSeq);
      notifyProjectIfChanged(detail.conversation.project);
    },
    [notifyProjectIfChanged],
  );

  const refreshRecent = useCallback(async (): Promise<void> => {
    const reqToken = token;
    try {
      const rows = await listConversations(reqToken, 20);
      if (mountedRef.current && tokenRef.current === reqToken) setRecent(rows);
    } catch (cause) {
      reportAuthError(cause, onAuthErrorRef.current);
      // 列表不可用不挡新建会话
    }
  }, [token]);

  const openConversation = useCallback(
    async (id: string): Promise<void> => {
      const seq = (switchSeqRef.current += 1);
      sendingRef.current = false;
      creatingRef.current = false;
      decisionBusyRef.current = false;
      setSending(false);
      setCreating(false);
      setDecisionBusy(null);
      setRestoring(false);
      setError(null);
      setNotice(null);
      try {
        const detail = await getConversation(token, id, 0);
        if (!mountedRef.current || switchSeqRef.current !== seq) return;
        approvalKeys.current.clear();
        applyDetail(detail);
        setShowUploadCard(false);
        setStreamLost(false);
        safeWriteLastCid(id);
      } catch (cause) {
        reportAuthError(cause, onAuthErrorRef.current);
        if (!mountedRef.current || switchSeqRef.current !== seq) return;
        if (!isUnauthorizedError(cause)) safeClearLastCid();
        setError(errorText(cause));
      }
    },
    [token, applyDetail],
  );

  useEffect(() => {
    let cancelled = false;
    const startSeq = switchSeqRef.current;
    const isCurrent = (): boolean =>
      !cancelled && mountedRef.current && switchSeqRef.current === startSeq;
    void (async () => {
      await refreshRecent();
      if (!isCurrent()) return;
      const saved = safeReadLastCid();
      if (saved) {
        try {
          const detail = await getConversation(token, saved, 0);
          if (isCurrent()) applyDetail(detail);
        } catch (cause) {
          reportAuthError(cause, onAuthErrorRef.current);
          if (isCurrent() && !isUnauthorizedError(cause)) safeClearLastCid();
        }
      }
      if (isCurrent()) setRestoring(false);
    })();
    return () => {
      cancelled = true;
    };
  }, [refreshRecent, token, applyDetail]);

  function leaveConversation(): void {
    switchSeqRef.current += 1;
    approvalKeys.current.clear();
    sendingRef.current = false;
    creatingRef.current = false;
    decisionBusyRef.current = false;
    setSending(false);
    setCreating(false);
    setDecisionBusy(null);
    setRestoring(false);
    safeClearLastCid();
    lastEventSeqRef.current = 0;
    prevProjectRef.current = null;
    cidRef.current = null;
    stateRef.current = null;
    setConversation(null);
    setMessages([]);
    setDecided({});
    setApprovalDetails({});
    setTargets([]);
    setLastEventSeq(0);
    setShowUploadCard(false);
    setStreamLost(false);
    setError(null);
    setNotice(null);
    void refreshRecent();
  }

  const reload = useCallback(async (): Promise<boolean> => {
    if (!cid) return false;
    const requestedCid = cid;
    const reqSeq = switchSeqRef.current;
    try {
      const detail = await getConversation(token, requestedCid, 0);
      if (
        !mountedRef.current ||
        cidRef.current !== requestedCid ||
        switchSeqRef.current !== reqSeq
      ) {
        return false;
      }
      applyDetail(detail);
      return true;
    } catch (cause) {
      reportAuthError(cause, onAuthErrorRef.current);
      if (
        mountedRef.current &&
        cidRef.current === requestedCid &&
        switchSeqRef.current === reqSeq
      ) {
        setError(errorText(cause));
      }
      return false;
    }
  }, [cid, token, applyDetail]);

  useEffect(() => {
    if (!cid) return;
    if (stateRef.current !== null && CHAT_TERMINAL_STATES.has(stateRef.current)) return;
    const stream = openConversationEvents(
      cid,
      {
        onMessage: (message) =>
          setMessages((prev) =>
            sortMessages([...prev.filter((m) => m.seq !== message.seq), message]),
          ),
        onApproval: (message) => {
          setMessages((prev) =>
            sortMessages([...prev.filter((m) => m.seq !== message.seq), message]),
          );
          void reload();
        },
        onState: (event) =>
          setConversation((prev) =>
            prev && prev.id === event.conversationId
              ? { ...prev, state: event.toState, stage: event.stage }
              : prev,
          ),
        onStage: (event) =>
          setConversation((prev) =>
            prev && prev.id === event.conversationId ? { ...prev, stage: event.stage } : prev,
          ),
        onError: (message) => setError(message),
        onTerminal: (state) => {
          setNotice(`会话结束：${state}`);
          void reload();
        },
        onGiveup: () => setStreamLost(true),
      },
      {
        token,
        initialCursor: lastEventSeqRef.current,
        currentState: stateRef.current,
        onAuthError: (cause) => onAuthErrorRef.current?.(cause),
      },
    );
    return () => stream.close();
  }, [cid, token, reload, streamEpoch]);

  const handleCreate = useCallback(
    async (text: string, title: string | null): Promise<boolean> => {
      if (!text || creatingRef.current) return false;
      const seq = (switchSeqRef.current += 1);
      const isCurrent = (): boolean => mountedRef.current && switchSeqRef.current === seq;
      creatingRef.current = true;
      sendingRef.current = false;
      decisionBusyRef.current = false;
      setSending(false);
      setDecisionBusy(null);
      setCreating(true);
      setRestoring(false);
      setError(null);
      setNotice(null);
      try {
        const result = await createConversation(token, text, title, newIdempotencyKey());
        if (!isCurrent()) return false;
        const { detail: nextDetail, detailError } = await loadCreatedConversationDetail(
          token,
          result,
          onAuthErrorRef.current,
        );
        if (!isCurrent()) return false;
        approvalKeys.current.clear();
        applyDetail(nextDetail);
        setShowUploadCard(false);
        setStreamLost(false);
        setRestoring(false);
        safeWriteLastCid(result.conversation.id);
        const failure = resolveCreateFailureMessage(nextDetail, detailError);
        if (failure !== null) setError(failure);
        return true;
      } catch (cause) {
        reportAuthError(cause, onAuthErrorRef.current);
        if (isCurrent()) setError(errorText(cause));
        return false;
      } finally {
        if (switchSeqRef.current === seq) {
          creatingRef.current = false;
          if (mountedRef.current) setCreating(false);
        }
      }
    },
    [token, applyDetail],
  );

  const sendText = useCallback(
    async (text: string): Promise<boolean> => {
      const trimmed = text.trim();
      if (!cid || !trimmed || sendingRef.current) return false;
      const requestedCid = cid;
      const reqSeq = switchSeqRef.current;
      const isSameSession = (): boolean =>
        mountedRef.current && cidRef.current === requestedCid && switchSeqRef.current === reqSeq;
      sendingRef.current = true;
      setSending(true);
      setError(null);
      try {
        const wasClosed = shouldReopenStream(stateRef.current);
        await sendMessage(token, requestedCid, trimmed, newIdempotencyKey());
        if (!isSameSession()) return false;
        const ok = await reload(); // SSE 可能还没推到：拉一次全量兜底并同步审批状态
        if (!isSameSession()) return false;
        if (wasClosed) {
          if (ok) {
            setStreamLost(false);
            setStreamEpoch((value) => value + 1);
          } else {
            setStreamLost(true);
          }
        }
        return true;
      } catch (cause) {
        reportAuthError(cause, onAuthErrorRef.current);
        if (isSameSession()) setError(errorText(cause));
        return false;
      } finally {
        if (switchSeqRef.current === reqSeq) {
          sendingRef.current = false;
          if (mountedRef.current) setSending(false);
        }
      }
    },
    [cid, token, reload],
  );

  const handleDecide = useCallback(
    async (approvalId: string, decision: ChatDecision, target?: string): Promise<void> => {
      // ref 同步锁：双击时第二下在重渲染前就返回，不会发第二个不同幂等键的请求。
      if (!cid || decisionBusyRef.current) return;
      const requestedCid = cid;
      const reqSeq = switchSeqRef.current;
      const isSameSession = (): boolean =>
        mountedRef.current && cidRef.current === requestedCid && switchSeqRef.current === reqSeq;
      decisionBusyRef.current = true;
      setDecisionBusy(approvalId);
      setError(null);
      const trimmedTarget = target?.trim() ?? "";
      const decisionKey = `${approvalId}:${decision}:${trimmedTarget}`;
      const key = approvalKeys.current.get(decisionKey) ?? newIdempotencyKey();
      approvalKeys.current.set(decisionKey, key);
      try {
        const result = await decideApproval(
          token, requestedCid, approvalId, decision, null, key,
          trimmedTarget ? { target: trimmedTarget } : undefined,
        );
        if (!isSameSession()) return;
        approvalKeys.current.delete(decisionKey);
        setDecided((prev) => ({ ...prev, [approvalId]: normalizeDecision(result.status) }));
        setNotice(`审批 ${approvalId}：${decision === "approve" ? "已批准" : "已驳回"}`);
        void reload();
      } catch (cause) {
        // 已决卡再点：409 码 32。同步回读详情拿到真实状态（如 expired/approved/rejected）。
        if (cause instanceof ApiError && cause.type === "urn:ftflow:error:approval-decided") {
          if (!isSameSession()) return;
          approvalKeys.current.delete(decisionKey);
          setDecided((prev) => ({ ...prev, [approvalId]: "decided" }));
          setNotice("该审批已决策或已过期，未重复提交");
          void reload();
        } else {
          reportAuthError(cause, onAuthErrorRef.current);
          if (isSameSession()) setError(errorText(cause));
        }
      } finally {
        if (switchSeqRef.current === reqSeq) {
          decisionBusyRef.current = false;
          if (mountedRef.current) setDecisionBusy(null);
        }
      }
    },
    [cid, token, reload],
  );

  const handleOpenUpload = useCallback(() => setShowUploadCard((prev) => !prev), []);
  const handleReopen = useCallback(() => {
    if (stateRef.current === "done") {
      void sendText("开始新回合");
      return;
    }
    setNotice("请在下方输入补充需求，发送即可继续本会话。");
    void reload();
    chatInputRef.current?.focus();
  }, [reload, sendText]);
  const handleReconnect = useCallback(() => {
    const requestedCid = cidRef.current;
    const reqSeq = switchSeqRef.current;
    if (!requestedCid) return;
    void reload().then((ok) => {
      if (
        !ok ||
        !mountedRef.current ||
        cidRef.current !== requestedCid ||
        switchSeqRef.current !== reqSeq
      ) {
        return;
      }
      setStreamLost(false);
      setStreamEpoch((epoch) => epoch + 1);
    });
  }, [reload]);
  const handleNavigate = useCallback(
    (link: DeepLinkSpec) => onNavigateDeepLink?.(link),
    [onNavigateDeepLink],
  );
  const handleUseStagedPath = useCallback(
    (stagingPath: string) => {
      const requestedCid = cid;
      const reqSeq = switchSeqRef.current;
      void sendText(`我已上传数据文件，暂存路径为：${stagingPath}`).then((ok) => {
        if (
          ok &&
          mountedRef.current &&
          cidRef.current === requestedCid &&
          switchSeqRef.current === reqSeq
        ) {
          setShowUploadCard(false);
        }
      });
    },
    [cid, sendText],
  );

  const decisionOf = useCallback(
    (approvalId: string) => decided[approvalId] ?? null,
    [decided],
  );
  const pendingCount = messages.filter(
    (message) => message.type === "approval" && !(message.content.approval_id in decided),
  ).length;
  const brief = conversation?.brief ?? null;
  const cardContext = useMemo<CardContext>(
    () => ({
      brief,
      approvalDetails,
      targets,
      decisionOf,
      decisionBusy,
      sending,
      simpleMode,
      onDecide: (approvalId, decision, target) => void handleDecide(approvalId, decision, target),
      onRevise: (text) => void sendText(text),
      onQuickReply: (text) => void sendText(text),
      onNavigateDeepLink: onNavigateDeepLink ? handleNavigate : undefined,
      onOpenUpload: handleOpenUpload,
      onReopen: handleReopen,
    }),
    [
      brief,
      approvalDetails,
      targets,
      decisionOf,
      decisionBusy,
      sending,
      simpleMode,
      handleDecide,
      sendText,
      onNavigateDeepLink,
      handleNavigate,
      handleOpenUpload,
      handleReopen,
    ],
  );

  if (!conversation) {
    return (
      <ChatEmptyState
        recent={recent}
        restoring={restoring}
        error={error}
        creating={creating}
        onOpen={(id) => void openConversation(id)}
        onCreate={handleCreate}
      />
    );
  }

  return (
    <div className="chat-shell" data-last-event-seq={lastEventSeq}>
      <ChatHeader
        conversation={conversation}
        pendingCount={pendingCount}
        streamLost={streamLost}
        onLeave={leaveConversation}
        onReconnect={handleReconnect}
      />
      <ChatContextBar
        project={conversation.project}
        jobId={conversation.job_id}
        state={conversation.state}
        stage={conversation.stage}
        onNavigateDeepLink={handleNavigate}
        onOpenUpload={handleOpenUpload}
      />
      {showUploadCard ? (
        <ChatDataUploadCard
          key={conversation.id}
          conversationId={conversation.id}
          token={token}
          project={conversation.project}
          disabled={sending}
          onUseStagedPath={handleUseStagedPath}
          onNavigateDeepLink={onNavigateDeepLink ? handleNavigate : undefined}
          onAuthError={onAuthError}
          onClose={() => setShowUploadCard(false)}
        />
      ) : null}
      {error ? (
        <p className="banner" style={{ color: "var(--bad)" }}>
          {error}
        </p>
      ) : null}
      {notice ? (
        <p className="banner" style={{ color: "var(--ok)" }}>
          {notice}
        </p>
      ) : null}
      <div className="chat-messages">
        {messages.length === 0 ? <p className="muted">读取中…</p> : null}
        {messages.map((message) => (
          <MessageRow key={message.seq} message={message} context={cardContext} />
        ))}
      </div>
      <ChatInputBar sending={sending} inputRef={chatInputRef} onSend={sendText} />
      <p className="banner">
        决策与状态迁移由服务端裁决；简报卡「提交修改」会把诉求发回重新出简报。
      </p>
    </div>
  );
}
