import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  createConversation,
  decideApproval,
  errorText,
  getConversation,
  listConversations,
  newIdempotencyKey,
  sendMessage,
  type ChatApprovalContent,
  type ChatDecision,
  type ChatMessage,
  type ChatTrainReportContent,
  type Conversation,
  type ConversationBrief,
  type ConversationDetail,
  type ConversationSummary,
} from "../lib/api";
import { CHAT_TERMINAL_STATES, openConversationEvents } from "../lib/chat";

/** 卡片决策的本地视图：服务端在会话详情里给审批当前状态表（approvals），
 *  打开会话时 seed 进来；本次会话内的新决策与 409 approval-decided 兜底
 *  叠加在其上。 */
type CardDecision = "approved" | "rejected" | "decided";

/** 上次打开的会话：刷新/切视图后自动恢复，避免审批中的会话丢失入口。 */
const LAST_CID_KEY = "ftflow:last-conversation";

type CardContext = {
  brief: ConversationBrief | null;
  decisionOf: (approvalId: string) => CardDecision | null;
  decisionBusy: string | null;
  onDecide: (approvalId: string, decision: ChatDecision) => void;
  onRevise: (text: string) => void;
};

function sortMessages(messages: ChatMessage[]): ChatMessage[] {
  return [...messages].sort((a, b) => a.seq - b.seq);
}

function normalizeDecision(status: string): CardDecision {
  if (status === "approved") return "approved";
  if (status === "rejected") return "rejected";
  return "decided";
}

/** 已决策的卡片按服务端状态 seed；pending 不 seed（卡片保持可决策）。
 *  没有这张表时，刷新/恢复历史会话会把已批准的卡重新渲染成「待决策」
 *  并挂上可点的批准/驳回按钮（GUI 真机点验抓出）。 */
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

function DecisionBadge({ decision }: { decision: CardDecision | null }) {
  if (decision === null) return <span className="badge">待决策</span>;
  const label = decision === "approved" ? "已批准" : decision === "rejected" ? "已驳回" : "已决策";
  return <span className={`badge ${decision === "approved" ? "ok" : "bad"}`}>{label}</span>;
}

/** 简报卡（approval kind=brief）：D5 最小版——字段只读展示 + 修改诉求走 revise 流。
 *  字段取 conversations.brief（接口没有审批 payload 读取口，core 在出卡时同步写入）。 */
function BriefCard({
  approval,
  context,
}: {
  approval: ChatApprovalContent;
  context: CardContext;
}) {
  const [reviseText, setReviseText] = useState("");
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
      {pending ? (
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
              onClick={() => context.onRevise(reviseText)}
              disabled={context.decisionBusy !== null || !reviseText.trim()}
            >
              提交修改
            </button>
          </div>
          <div className="chat-card-actions">
            <button
              onClick={() => context.onDecide(approval.approval_id, "approve")}
              disabled={context.decisionBusy !== null}
            >
              {context.decisionBusy === approval.approval_id ? "提交中…" : "批准"}
            </button>
            <button
              onClick={() => context.onDecide(approval.approval_id, "reject")}
              disabled={context.decisionBusy !== null}
            >
              驳回
            </button>
          </div>
        </>
      ) : null}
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
            onClick={() => context.onDecide(approval.approval_id, "approve")}
            disabled={context.decisionBusy !== null}
          >
            {context.decisionBusy === approval.approval_id ? "提交中…" : "批准"}
          </button>
          <button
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

/** 训练报告卡：关键数字 + evidence 路径列表（05 §5）。findings 细节在证据文件里。 */
function TrainReportCard({ content }: { content: ChatTrainReportContent }) {
  return (
    <div className="chat-card">
      <div className="chat-card-head">
        <strong>训练报告</strong>
        <span className={`badge ${content.status === "succeeded" ? "ok" : "bad"}`}>
          {content.status}
        </span>
        {content.findings.length > 0 ? (
          <span className="muted">诊断结论 {content.findings.length} 条（见证据文件）</span>
        ) : null}
      </div>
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
      <p className="muted chat-evidence-title">证据：</p>
      <ul className="chat-evidence">
        {content.evidence.map((path) => (
          <li key={path}>
            <span className="mono">{path}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** 单条消息：按 role/type 决定形态（user 右侧、工具折叠、error 红框、阶段分隔条）。
 *  只做展示；状态迁移与审批语义都留在 api/core。 */
function MessageRow({ message, context }: { message: ChatMessage; context: CardContext }) {
  if (message.type === "approval") {
    return message.content.kind === "brief" ? (
      <BriefCard approval={message.content} context={context} />
    ) : (
      <GenericApprovalCard approval={message.content} context={context} />
    );
  }
  if (message.type === "stage") {
    return (
      <div className="chat-stage">
        阶段 · {message.content.stage}
        {message.content.note ? ` · ${message.content.note}` : ""}
      </div>
    );
  }
  if (message.type === "error") {
    return (
      <div className="chat-error">
        {message.content.message}
        {message.content.hint ? `\n提示：${message.content.hint}` : ""}
      </div>
    );
  }
  if (message.type === "train_report") {
    return <TrainReportCard content={message.content} />;
  }
  if (message.type === "tool_call") {
    return (
      <div className="chat-tool mono" title={JSON.stringify(message.content.params)}>
        tool_call {message.content.name} {JSON.stringify(message.content.params).slice(0, 120)}
      </div>
    );
  }
  if (message.type === "tool_result") {
    return (
      <div className="chat-tool mono">
        tool_result {message.content.ok ? "成功" : "失败"} · {message.content.summary}
      </div>
    );
  }
  return (
    <div className={`chat-row ${message.role === "user" ? "user" : "assistant"}`}>
      <div className="chat-bubble">{message.content.text}</div>
    </div>
  );
}

export default function ChatView({ token }: { token: string }) {
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [title, setTitle] = useState("");
  const [sending, setSending] = useState(false);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [decided, setDecided] = useState<Record<string, CardDecision>>({});
  const [decisionBusy, setDecisionBusy] = useState<string | null>(null);
  const [streamLost, setStreamLost] = useState(false);
  const [streamEpoch, setStreamEpoch] = useState(0);
  const [recent, setRecent] = useState<ConversationSummary[]>([]);
  const [restoring, setRestoring] = useState(true);
  const decisionBusyRef = useRef(false);
  const approvalKeys = useRef(new Map<string, string>());
  const cid = conversation?.id ?? null;
  // 最新会话状态给流 effect 判断「已终态不再订阅」用，避免把 state 放进依赖造成反复重连。
  const stateRef = useRef<string | null>(null);
  stateRef.current = conversation?.state ?? null;

  const refreshRecent = useCallback(async (): Promise<void> => {
    try {
      setRecent(await listConversations(token, 20));
    } catch {
      // 列表不可用不挡新建会话
    }
  }, [token]);

  const openConversation = useCallback(
    async (id: string): Promise<void> => {
      setError(null);
      try {
        const detail = await getConversation(token, id, 0);
        setConversation(detail.conversation);
        setMessages(sortMessages(detail.messages));
        setDecided(decisionsFromDetail(detail));
        setStreamLost(false);
        localStorage.setItem(LAST_CID_KEY, id);
      } catch (cause) {
        localStorage.removeItem(LAST_CID_KEY);
        setError(errorText(cause));
      }
    },
    [token],
  );

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      await refreshRecent();
      const saved = localStorage.getItem(LAST_CID_KEY);
      if (saved) {
        try {
          const detail = await getConversation(token, saved, 0);
          if (!cancelled) {
            setConversation(detail.conversation);
            setMessages(sortMessages(detail.messages));
            setDecided(decisionsFromDetail(detail));
          }
        } catch {
          localStorage.removeItem(LAST_CID_KEY);
        }
      }
      if (!cancelled) setRestoring(false);
    })();
    return () => {
      cancelled = true;
    };
  }, [refreshRecent, token]);

  function leaveConversation(): void {
    localStorage.removeItem(LAST_CID_KEY);
    setConversation(null);
    setMessages([]);
    setDecided({});
    setStreamLost(false);
    setError(null);
    void refreshRecent();
  }

  const reload = useCallback(async (): Promise<void> => {
    if (!cid) return;
    try {
      const detail = await getConversation(token, cid, 0);
      setConversation(detail.conversation);
      setMessages(sortMessages(detail.messages));
    } catch (cause) {
      setError(errorText(cause));
    }
  }, [cid, token]);

  useEffect(() => {
    if (!cid) return;
    if (stateRef.current !== null && CHAT_TERMINAL_STATES.has(stateRef.current)) return;
    const stream = openConversationEvents(
      cid,
      {
        onMessage: (message) =>
          setMessages((prev) => sortMessages([...prev.filter((m) => m.seq !== message.seq), message])),
        onApproval: (message) =>
          setMessages((prev) => sortMessages([...prev.filter((m) => m.seq !== message.seq), message])),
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
      { token },
    );
    return () => stream.close();
  }, [cid, token, reload, streamEpoch]);

  async function handleCreate(): Promise<void> {
    const text = input.trim();
    if (!text || creating) return;
    setCreating(true);
    setError(null);
    try {
      const result = await createConversation(token, text, title.trim() || null, newIdempotencyKey());
      setConversation(result.conversation);
      setMessages([result.message]);
      setDecided({});
      setStreamLost(false);
      localStorage.setItem(LAST_CID_KEY, result.conversation.id);
      setInput("");
      setTitle("");
    } catch (cause) {
      setError(errorText(cause));
    } finally {
      setCreating(false);
    }
  }

  async function sendText(text: string): Promise<void> {
    const trimmed = text.trim();
    if (!conversation || !trimmed || sending) return;
    setSending(true);
    setError(null);
    try {
      await sendMessage(token, conversation.id, trimmed, newIdempotencyKey());
      setInput("");
      void reload(); // SSE 可能还没推到：拉一次全量兜底
    } catch (cause) {
      setError(errorText(cause));
    } finally {
      setSending(false);
    }
  }

  async function handleDecide(approvalId: string, decision: ChatDecision): Promise<void> {
    // ref 同步锁：双击时第二下在重渲染前就返回，不会发第二个不同幂等键的请求。
    if (!conversation || decisionBusyRef.current) return;
    decisionBusyRef.current = true;
    setDecisionBusy(approvalId);
    setError(null);
    const stored = approvalKeys.current.get(approvalId);
    const key = stored ?? newIdempotencyKey();
    approvalKeys.current.set(approvalId, key);
    try {
      const result = await decideApproval(
        token,
        conversation.id,
        approvalId,
        decision,
        null,
        key,
      );
      approvalKeys.current.delete(approvalId);
      setDecided((prev) => ({ ...prev, [approvalId]: normalizeDecision(result.status) }));
      setNotice(`审批 ${approvalId}：${decision === "approve" ? "已批准" : "已驳回"}`);
      void reload();
    } catch (cause) {
      // 已决卡再点：409 码 32。标记为已决策，不再展示成批准失败的红色错误。
      if (cause instanceof ApiError && cause.type === "urn:ftflow:error:approval-decided") {
        setDecided((prev) => ({ ...prev, [approvalId]: "decided" }));
        setNotice("该审批已决策，未重复提交");
      } else {
        setError(errorText(cause));
      }
    } finally {
      decisionBusyRef.current = false;
      setDecisionBusy(null);
    }
  }

  const decisionOf = useCallback(
    (approvalId: string) => decided[approvalId] ?? null,
    [decided],
  );
  const pendingCount = messages.filter(
    (message) => message.type === "approval" && !(message.content.approval_id in decided),
  ).length;
  const cardContext: CardContext = {
    brief: conversation?.brief ?? null,
    decisionOf,
    decisionBusy,
    onDecide: (approvalId, decision) => void handleDecide(approvalId, decision),
    onRevise: (text) => void sendText(text),
  };

  if (!conversation) {
    return (
      <section className="card">
        <h3>对话工作流</h3>
        <p className="muted">
          用一段话描述训练诉求：数据在哪、什么形态，基座模型与验收判据。
          planner 会先澄清缺口，五项齐了给简报卡片确认，确认后生成工程并部署训练。
        </p>
        {recent.length > 0 ? (
          <div className="recent-conversations">
            <p className="muted small">最近会话（含等待审批的）</p>
            {recent.map((item) => (
              <button key={item.id} onClick={() => void openConversation(item.id)}>
                {item.title || item.id} · {item.state} · {item.stage}
              </button>
            ))}
          </div>
        ) : restoring ? (
          <p className="muted small">读取会话列表…</p>
        ) : null}
        {error ? <p className="banner" style={{ color: "var(--bad)" }}>{error}</p> : null}
        <div className="target-form">
          <input
            placeholder="你的诉求，如：把客服工单分类用 Qwen2.5-0.5B 微调到 exact-match 0.6 以上"
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.nativeEvent.isComposing) void handleCreate();
            }}
          />
          <input
            placeholder="标题（可选）"
            value={title}
            onChange={(event) => setTitle(event.target.value)}
          />
          <button onClick={() => void handleCreate()} disabled={creating || !input.trim()}>
            {creating ? "创建中…" : "新建会话"}
          </button>
        </div>
      </section>
    );
  }

  return (
    <div className="chat-shell">
      <div className="chat-head">
        <h1>{conversation.title || conversation.id}</h1>
        <span className={`badge ${stateBadgeClass(conversation.state)}`}>{conversation.state}</span>
        <span className="badge">{conversation.stage}</span>
        <span className="badge">待审批 {pendingCount}</span>
        {streamLost ? <span className="badge bad">事件流已断开</span> : null}
        <span className="spacer" />
        <button onClick={leaveConversation}>会话列表</button>
        {streamLost ? (
          <button
            onClick={() => {
              setStreamLost(false);
              setStreamEpoch((epoch) => epoch + 1);
              void reload();
            }}
          >
            重新连接
          </button>
        ) : null}
      </div>
      {error ? <p className="banner" style={{ color: "var(--bad)" }}>{error}</p> : null}
      {notice ? <p className="banner" style={{ color: "var(--ok)" }}>{notice}</p> : null}
      <div className="chat-messages">
        {messages.length === 0 ? <p className="muted">读取中…</p> : null}
        {messages.map((message) => (
          <MessageRow key={message.seq} message={message} context={cardContext} />
        ))}
      </div>
      <div className="chat-input">
        <input
          placeholder="输入消息，Enter 发送"
          value={input}
          disabled={sending}
          onChange={(event) => setInput(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.nativeEvent.isComposing) void sendText(input);
          }}
        />
        <button onClick={() => void sendText(input)} disabled={sending || !input.trim()}>
          {sending ? "发送中…" : "发送"}
        </button>
      </div>
      <p className="banner">
        决策与状态迁移由服务端裁决；简报卡「提交修改」会把诉求发回 planner 重新出简报。
      </p>
    </div>
  );
}
