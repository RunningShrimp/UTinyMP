import {
  ApiError,
  authHeaders,
  BASE,
  parseChatMessage,
  readNumber,
  readString,
  type ChatMessage,
  type JsonObject,
} from "./api";
import { openSseStream, parseSseJson, type SseFrame } from "./sse";
import { asPlainObject } from "./validation";

// SSE 事件名与终态：契约源是 core/chat.py 的 EVENT_* 与 09-contracts §6，
// 前端无法 import Python 常量，这里按契约对齐（改动须两处同步）。
const EVENT_STATE_CHANGED = "chat.state.changed";
const EVENT_MESSAGE_APPENDED = "chat.message.appended";
const EVENT_APPROVAL_REQUESTED = "chat.approval.requested";
const EVENT_STAGE_ENTERED = "chat.stage.entered";

/** 会话终态：收到对应 chat.state.changed 帧即收流（09 §6）。 */
export const CHAT_TERMINAL_STATES: ReadonlySet<string> = new Set([
  "done",
  "failed",
  "cancelled",
]);

/** 断线退避：1s/2s/5s 各重连一次，第三次仍失败回调 onGiveup 提示手动刷新。 */
const RECONNECT_DELAYS_MS: readonly number[] = [1000, 2000, 5000];
const NON_RETRYABLE_STATUSES: ReadonlySet<number> = new Set([401, 403, 404]);

export type ChatStateEvent = {
  conversationId: string;
  seq: number;
  fromState: string;
  toState: string;
  stage: string;
  actor: string;
  at: string;
};

export type ChatStageEvent = {
  conversationId: string;
  seq: number;
  stage: string;
  fromState: string;
  toState: string;
  at: string;
};

export type ConversationEventHandlers = {
  /** chat.message.appended：完整消息协议对象。 */
  onMessage: (message: ChatMessage) => void;
  /** chat.approval.requested：type=approval 的消息对象（新审批卡片）。 */
  onApproval: (message: ChatMessage) => void;
  /** chat.state.changed：会话状态迁移；到终态时 close 后还会回调 onTerminal。 */
  onState: (event: ChatStateEvent) => void;
  /** chat.stage.entered：工作阶段切换。 */
  onStage: (event: ChatStageEvent) => void;
  /** 服务端流内异常帧（无名 data:{type:"error"}）：展示给用户，流会随之结束并重连。 */
  onError: (message: string) => void;
  /** 终态（done/failed/cancelled）：客户端已自动 close。 */
  onTerminal: (state: string) => void;
  /** 连续 3 次重连失败：提示手动刷新，本流不再自动重试。 */
  onGiveup: () => void;
};

export type ConversationStreamOptions = {
  /** 可选访问令牌；统一走 fetch SSE 流并在请求头携带 Authorization。 */
  token?: string;
  /** 外部中断信号：abort 即收流，不再重连。 */
  signal?: AbortSignal;
  /** 初始事件游标（例如刚重开会话的 last_event_seq），避免重放历史终态帧。 */
  initialCursor?: number;
  /** 调用方已知的当前会话状态；非终态时忽略 id <= initialCursor 的终态回放帧。 */
  currentState?: string | null;
  /** 401 鉴权失败回调：立即停流并停止重连。 */
  onAuthError?: (error: unknown) => void;
};

export type ConversationStream = {
  /** 手动收流：切换会话或卸载时调用，之后不再重连。 */
  close: () => void;
};

function parseStateEvent(payload: JsonObject): ChatStateEvent | null {
  const conversationId = readString(payload, "conversation_id");
  const seq = readNumber(payload, "seq");
  const toState = readString(payload, "to_state");
  if (conversationId === null || seq === null || toState === null) return null;
  return {
    conversationId,
    seq,
    toState,
    fromState: readString(payload, "from_state") ?? "",
    stage: readString(payload, "stage") ?? "",
    actor: readString(payload, "actor") ?? "",
    at: readString(payload, "at") ?? "",
  };
}

function parseStageEvent(payload: JsonObject): ChatStageEvent | null {
  const stage = readString(payload, "stage");
  const toState = readString(payload, "to_state");
  if (stage === null || toState === null) return null;
  return {
    conversationId: readString(payload, "conversation_id") ?? "",
    seq: readNumber(payload, "seq") ?? 0,
    stage,
    toState,
    fromState: readString(payload, "from_state") ?? "",
    at: readString(payload, "at") ?? "",
  };
}

/**
 * 订阅 /api/conversations/{cid}/events（统一走 fetch + ReadableStream SSE，禁用 EventSource）。
 * 只有确实收到至少一条有效 data 帧才重置退避预算，避免空 200 流 1Hz 无限重连。
 */
export function openConversationEvents(
  cid: string,
  handlers: ConversationEventHandlers,
  options: ConversationStreamOptions = {},
): ConversationStream {
  const rawInitial = options.initialCursor;
  const initialCursor =
    typeof rawInitial === "number" && Number.isFinite(rawInitial) && rawInitial > 0
      ? Math.floor(rawInitial)
      : 0;
  const isKnownNonTerminal =
    typeof options.currentState === "string" &&
    options.currentState.length > 0 &&
    !CHAT_TERMINAL_STATES.has(options.currentState);

  const handle = openSseStream({
    url: (cursor) => {
      const query = cursor ? `?last_event_id=${encodeURIComponent(cursor)}` : "";
      return `${BASE}/conversations/${encodeURIComponent(cid)}/events${query}`;
    },
    headers: authHeaders(options.token ?? ""),
    signal: options.signal,
    initialCursor: initialCursor > 0 ? String(initialCursor) : "",
    reconnectDelaysMs: RECONNECT_DELAYS_MS,
    nonRetryableStatuses: NON_RETRYABLE_STATUSES,
    onGiveup: handlers.onGiveup,
    onHttpError: (response) => {
      if (response.status === 401) {
        options.onAuthError?.(new ApiError(401, "未授权"));
        return true;
      }
      if (NON_RETRYABLE_STATUSES.has(response.status)) {
        handlers.onGiveup();
        return true;
      }
      return false;
    },
    onFrame: (frame: SseFrame) => {
      const payload = asPlainObject(parseSseJson(frame.data));
      if (!payload) return false;
      const id = Number.parseInt(frame.id, 10);
      if (frame.event === EVENT_MESSAGE_APPENDED || frame.event === EVENT_APPROVAL_REQUESTED) {
        const message = parseChatMessage(payload);
        if (message !== null) {
          if (frame.event === EVENT_MESSAGE_APPENDED) handlers.onMessage(message);
          else handlers.onApproval(message);
        }
        return true;
      }
      if (frame.event === EVENT_STATE_CHANGED) {
        const event = parseStateEvent(payload);
        if (event !== null) {
          const isTerminal = CHAT_TERMINAL_STATES.has(event.toState);
          if (isKnownNonTerminal && isTerminal && Number.isFinite(id) && id <= initialCursor) {
            return true;
          }
          handlers.onState(event);
          if (isTerminal) {
            handle.close();
            handlers.onTerminal(event.toState);
          }
        }
        return true;
      }
      if (frame.event === EVENT_STAGE_ENTERED) {
        const event = parseStageEvent(payload);
        if (event !== null) handlers.onStage(event);
        return true;
      }
      if (!frame.event && readString(payload, "type") === "error") {
        handlers.onError(readString(payload, "message") ?? "事件流异常");
      }
      return true;
    },
  });

  return { close: handle.close };
}
