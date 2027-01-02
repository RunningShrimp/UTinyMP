import { useCallback, useEffect, useMemo, useRef, useState } from "react";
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
  type ChatDecision,
  type ChatMessage,
  type ChatTarget,
  type Conversation,
  type ConversationDetail,
  type ConversationSummary,
} from "../lib/api";
import { CHAT_TERMINAL_STATES, openConversationEvents } from "../lib/chat";
import { shouldReloadCreatedConversation, shouldReopenStream } from "../lib/domain_ui";
import type { DeepLinkSpec } from "../lib/validation";
import { ChatContextBar } from "./ChatActionCards";
import { ChatDataUploadCard } from "./ChatDataUploadCard";
import {
  ChatEmptyState,
  ChatHeader,
  ChatInputBar,
  MessageRow,
  type CardContext,
} from "./ChatViewCards";
import {
  decisionsFromDetail,
  isUnauthorizedError,
  normalizeDecision,
  reportAuthError,
  resolveCreateFailureMessage,
  safeClearLastCid,
  safeReadLastCid,
  safeWriteLastCid,
  sortMessages,
  type CardDecision,
} from "./chatViewHelpers";

export type ChatViewProps = {
  token: string;
  simpleMode?: boolean;
  initialConversationId?: string | null;
  onNavigateDeepLink?: (link: DeepLinkSpec) => void;
  onProjectsChanged?: (projectName?: string | null) => void;
  onAuthError?: (error: unknown) => void;
};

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

export default function ChatView({
  token,
  simpleMode = true,
  initialConversationId = null,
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
  const initialConsumedRef = useRef(false);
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
      const explicitCid =
        initialConversationId && !initialConsumedRef.current ? initialConversationId : null;
      const saved = explicitCid ?? safeReadLastCid();
      if (saved) {
        try {
          const detail = await getConversation(token, saved, 0);
          if (isCurrent()) {
            applyDetail(detail);
            if (explicitCid) {
              initialConsumedRef.current = true;
              safeWriteLastCid(explicitCid);
            }
          }
        } catch (cause) {
          reportAuthError(cause, onAuthErrorRef.current);
          if (isCurrent() && !isUnauthorizedError(cause)) {
            safeClearLastCid();
            if (explicitCid) {
              initialConsumedRef.current = true;
              setError(errorText(cause));
            }
          }
        }
      }
      if (isCurrent()) setRestoring(false);
    })();
    return () => {
      cancelled = true;
    };
  }, [refreshRecent, token, applyDetail, initialConversationId]);

  function leaveConversation(): void {
    initialConsumedRef.current = true;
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
