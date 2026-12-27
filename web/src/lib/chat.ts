import {
  ApiError,
  asObject,
  authHeaders,
  BASE,
  parseChatMessage,
  readNumber,
  readString,
  type ChatMessage,
  type JsonObject,
} from "./api";

// SSE 事件名与终态：契约源是 core/chat.py 的 EVENT_* 与 09-contracts §6，
// 前端无法 import Python 常量，这里按契约对齐（改动须两处同步）。
const EVENT_STATE_CHANGED = "chat.state.changed";
const EVENT_MESSAGE_APPENDED = "chat.message.appended";
const EVENT_APPROVAL_REQUESTED = "chat.approval.requested";
const EVENT_STAGE_ENTERED = "chat.stage.entered";

const NAMED_EVENTS: readonly string[] = [
  EVENT_MESSAGE_APPENDED,
  EVENT_APPROVAL_REQUESTED,
  EVENT_STATE_CHANGED,
  EVENT_STAGE_ENTERED,
];

/** 会话终态：收到对应 chat.state.changed 帧即收流（09 §6）。 */
export const CHAT_TERMINAL_STATES: ReadonlySet<string> = new Set([
  "done",
  "failed",
  "cancelled",
]);

/** 断线退避：1s/2s/5s 各重连一次，第三次仍失败回调 onGiveup 提示手动刷新。 */
const RECONNECT_DELAYS_MS: readonly number[] = [1000, 2000, 5000];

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
  /** 非空时 EventSource 换成 fetch 流（EventSource 无法携带 Authorization 头，
   *  token 进 URL 会进浏览器历史与日志——与 streamJobLogs 同一取舍）。 */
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

function parseJsonObject(text: string): JsonObject | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return null;
  }
  return asObject(parsed);
}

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

function drainSseBuffer(
  rawBuffer: string,
  flushTail: boolean,
  onFrame: (frame: string) => boolean,
  isClosed: () => boolean,
): { remaining: string; sawData: boolean } {
  let buffer = rawBuffer.replace(/\r\n/g, "\n");
  let sawData = false;
  let boundary = buffer.indexOf("\n\n");
  while (boundary >= 0) {
    if (onFrame(buffer.slice(0, boundary))) sawData = true;
    if (isClosed()) return { remaining: "", sawData };
    buffer = buffer.slice(boundary + 2);
    boundary = buffer.indexOf("\n\n");
  }
  if (flushTail && !isClosed() && buffer.trim().length > 0) {
    if (onFrame(buffer)) sawData = true;
    return { remaining: "", sawData };
  }
  return { remaining: buffer, sawData };
}

/**
 * 会话事件流（T-M1-17）：EventSource 订阅 /api/conversations/{cid}/events。
 *
 * 帧带 event:/id:/data: 三行（09 §6 修订 #3），id = chat_events.seq，与消息
 * data.seq 是两个计数器——这里只维护事件游标。断线后显式重连时把游标放进
 * ?last_event_id= 查询（服务端与 Last-Event-ID 头两个口都认）；EventSource
 * 原生自动重连若先行发生，浏览器自带 Last-Event-ID 头，语义一致，事件按
 * seq 去重后不会重复。
 */
export function openConversationEvents(
  cid: string,
  handlers: ConversationEventHandlers,
  options: ConversationStreamOptions = {},
): ConversationStream {
  let closed = false;
  let failures = 0;
  const rawInitial = options.initialCursor;
  const initialCursor =
    typeof rawInitial === "number" && Number.isFinite(rawInitial) && rawInitial > 0
      ? Math.floor(rawInitial)
      : 0;
  let cursor = initialCursor;
  let source: EventSource | null = null;
  let activeController: AbortController | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;

  const close = (): void => {
    closed = true;
    options.signal?.removeEventListener("abort", close);
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
    if (activeController !== null) {
      activeController.abort();
      activeController = null;
    }
    if (source !== null) {
      source.close();
      source = null;
    }
  };

  if (options.signal?.aborted) {
    closed = true;
    return { close };
  }
  options.signal?.addEventListener("abort", close, { once: true });

  /** 四类命名事件 + 无名 data 帧（服务端流内异常）统一分发；id 转数值维护游标。 */
  function handleEvent(eventName: string, idText: string, dataText: string): void {
    const id = Number.parseInt(idText, 10);
    if (Number.isFinite(id) && id > cursor) cursor = id;
    const payload = parseJsonObject(dataText);
    if (!payload) return;
    if (eventName === EVENT_MESSAGE_APPENDED || eventName === EVENT_APPROVAL_REQUESTED) {
      const message = parseChatMessage(payload);
      if (message !== null) {
        if (eventName === EVENT_MESSAGE_APPENDED) handlers.onMessage(message);
        else handlers.onApproval(message);
      }
      return;
    }
    if (eventName === EVENT_STATE_CHANGED) {
      const event = parseStateEvent(payload);
      if (event !== null) {
        const isTerminal = CHAT_TERMINAL_STATES.has(event.toState);
        const isKnownNonTerminal =
          typeof options.currentState === "string" &&
          options.currentState.length > 0 &&
          !CHAT_TERMINAL_STATES.has(options.currentState);
        if (isKnownNonTerminal && isTerminal && Number.isFinite(id) && id <= initialCursor) {
          return;
        }
        handlers.onState(event);
        if (isTerminal) {
          close();
          handlers.onTerminal(event.toState);
        }
      }
      return;
    }
    if (eventName === EVENT_STAGE_ENTERED) {
      const event = parseStageEvent(payload);
      if (event !== null) handlers.onStage(event);
      return;
    }
    if (!eventName && readString(payload, "type") === "error") {
      handlers.onError(readString(payload, "message") ?? "事件流异常");
    }
  }

  /** fetch 流路径的裸帧解析：event:/id:/data: 行，: 开头的 ping 注释跳过。
   *  返回是否收到 data 帧——只有真收到内容的连接才重置重连预算。 */
  function handleRawFrame(frame: string): boolean {
    let eventName = "";
    let idText = "";
    const dataLines: string[] = [];
    for (const line of frame.split("\n")) {
      if (line.startsWith(":")) continue;
      if (line.startsWith("event:")) eventName = line.slice(6).trim();
      else if (line.startsWith("id:")) idText = line.slice(3).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (dataLines.length === 0) return false;
    handleEvent(eventName, idText, dataLines.join("\n"));
    return true;
  }

  function scheduleReconnect(): void {
    if (closed) return;
    if (failures >= RECONNECT_DELAYS_MS.length) {
      close();
      handlers.onGiveup();
      return;
    }
    const delay = RECONNECT_DELAYS_MS[failures];
    failures += 1;
    timer = setTimeout(() => {
      timer = null;
      if (!closed) connect();
    }, delay);
  }

  async function streamWithFetch(url: string): Promise<void> {
    activeController?.abort();
    const controller = new AbortController();
    activeController = controller;
    const headers: Record<string, string> = authHeaders(options.token ?? "");
    if (cursor > 0) headers["Last-Event-ID"] = String(cursor);
    try {
      const response = await fetch(url, { headers, signal: controller.signal });
      if (closed) return;
      if (response.status === 401) {
        close();
        options.onAuthError?.(new ApiError(401, "未授权"));
        return;
      }
      if (!response.ok || !response.body) {
        scheduleReconnect();
        return;
      }
      // 200 只说明连上了；空收流（会话不存在等）仍要计入失败预算，否则会 1Hz 无限重连。
      let sawData = false;
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      try {
        for (;;) {
          const { done, value } = await reader.read();
          if (closed) return;
          if (done) {
            buffer += decoder.decode();
            const flushed = drainSseBuffer(buffer, true, handleRawFrame, () => closed);
            if (flushed.sawData) sawData = true;
            if (closed) return;
            break;
          }
          buffer += decoder.decode(value, { stream: true });
          const drained = drainSseBuffer(buffer, false, handleRawFrame, () => closed);
          buffer = drained.remaining;
          if (drained.sawData) sawData = true;
          if (closed) return;
        }
      } finally {
        if (closed) void reader.cancel().catch(() => {});
      }
      if (sawData) failures = 0;
    } catch {
      // 网络失败走统一退避；close() 或外部 signal 中断时已置位 closed，不会再排重连。
    } finally {
      if (activeController === controller) activeController = null;
    }
    scheduleReconnect();
  }

  function connect(): void {
    if (closed) return;
    const query = cursor > 0 ? `?last_event_id=${cursor}` : "";
    const url = `${BASE}/conversations/${encodeURIComponent(cid)}/events${query}`;
    if (options.token) {
      void streamWithFetch(url);
      return;
    }
    source = new EventSource(url);
    source.onopen = () => {
      failures = 0;
    };
    // 无名 data 帧（服务端异常兜底）走 onmessage；四类命名事件按名监听。
    source.onmessage = (event) => {
      handleEvent("", event.lastEventId, typeof event.data === "string" ? event.data : "");
    };
    for (const name of NAMED_EVENTS) {
      source.addEventListener(name, (event) => {
        const message = event as MessageEvent;
        handleEvent(
          name,
          message.lastEventId,
          typeof message.data === "string" ? message.data : "",
        );
      });
    }
    source.onerror = () => {
      if (closed) return;
      // 关掉原生自动重连：节奏由这里的退避控制，游标经查询参数显式带上。
      source?.close();
      source = null;
      scheduleReconnect();
    };
  }

  connect();
  return { close };
}
