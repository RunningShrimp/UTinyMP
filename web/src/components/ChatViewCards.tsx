import { memo, useState, type RefObject } from "react";
import type {
  ApprovalDetail,
  ChatApprovalContent,
  ChatDecision,
  ChatFinding,
  ChatMessage,
  ChatTarget,
  ChatTrainReportContent,
  Conversation,
  ConversationBrief,
  ConversationSummary,
} from "../lib/api";
import type { DeepLinkSpec } from "../lib/validation";
import { ChatEmbeddedCards, DeployTargetApprovalCard } from "./ChatActionCards";
import {
  findingSeverityClass,
  readApprovalDetail,
  stateBadgeClass,
  type CardDecision,
} from "./chatViewHelpers";

export type CardContext = {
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

export function DecisionBadge({ decision }: { decision: CardDecision | null }) {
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

export function BriefCardActions({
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
            if (
              event.key === "Enter" &&
              !event.nativeEvent.isComposing &&
              context.decisionBusy === null &&
              reviseText.trim()
            ) {
              context.onRevise(reviseText);
            }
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
export function BriefCard({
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
export function GenericApprovalCard({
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

export function FindingItem({ finding }: { finding: ChatFinding }) {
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

export function TrainReportMetrics({ content }: { content: ChatTrainReportContent }) {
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

export function TrainReportFindings({ findings }: { findings: ChatFinding[] }) {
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

export function TrainReportEvidence({ evidence }: { evidence: string[] }) {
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

export function TrainReportQuickReplies({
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
export function TrainReportCard({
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

export function ApprovalRow({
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

export function TextMessageRow({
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

export function ToolResultRow({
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
export const MessageRow = memo(function MessageRow({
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
export function ChatInputBar({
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
export function NewConversationBar({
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

export function ChatEmptyState({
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

export function ChatHeader({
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
