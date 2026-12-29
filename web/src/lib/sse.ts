/** 统一 fetch + ReadableStream SSE 客户端：严禁 EventSource，支持 Authorization、规范帧解析与有界退避。 */
import { resolveApiUrl } from "./api/client";

export type SseFrame = {
  event: string;
  id: string;
  data: string;
};

export type SseStreamHandle = {
  close: () => void;
  readonly done: Promise<void>;
};

export type SseStreamOptions = {
  url: string | ((cursor: string) => string);
  method?: "GET" | "POST";
  headers?: Record<string, string>;
  body?: string;
  signal?: AbortSignal;
  initialCursor?: string;
  /** 非空时启用有界退避重连；空或省略表示单次读取。 */
  reconnectDelaysMs?: readonly number[];
  nonRetryableStatuses?: ReadonlySet<number>;
  /** 每个有效 data 帧回调；返回 false 表示不计入实质数据（不重置重连预算）。 */
  onFrame: (frame: SseFrame) => boolean | void;
  /** 非 2xx 或缺失 body 时回调；返回 true 表示立即停止重连。 */
  onHttpError?: (response: Response) => boolean | void | Promise<boolean | void>;
  onNetworkError?: (error: unknown) => void;
  onGiveup?: () => void;
  /** 可选自定义游标推进函数（例如单调递增数字 seq）。 */
  advanceCursor?: (current: string, incoming: string) => string;
};

function stripSingleLeadingSpace(value: string): string {
  return value.startsWith(" ") ? value.slice(1) : value;
}

/** 按 SSE 规范解析单帧：忽略注释行、剥离单个前导空格、拼接多行 data:。 */
export function parseSseFrame(rawFrame: string): SseFrame | null {
  let event = "";
  let id = "";
  const dataLines: string[] = [];
  for (const line of rawFrame.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    const colonIdx = line.indexOf(":");
    const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
    const value = colonIdx === -1 ? "" : stripSingleLeadingSpace(line.slice(colonIdx + 1));
    if (field === "event") event = value.trim();
    else if (field === "id") {
      if (!value.includes("\0")) id = value.trim();
    } else if (field === "data") {
      dataLines.push(value);
    }
  }
  if (dataLines.length === 0) return null;
  return { event, id, data: dataLines.join("\n") };
}

/** 安全解析 SSE JSON 载荷，避免单帧损坏导致整个流崩溃。 */
export function parseSseJson(
  rawData: string,
  onJsonError?: (error: unknown, rawData: string) => void,
): unknown | null {
  try {
    return JSON.parse(rawData) as unknown;
  } catch (error) {
    onJsonError?.(error, rawData);
    return null;
  }
}

/** 数字游标单调推进（非数字或更小的回放 id 不回退游标）。 */
export function advanceNumericCursor(current: string, incoming: string): string {
  if (!/^\d+$/.test(incoming)) return current;
  const nextNum = Number.parseInt(incoming, 10);
  if (!Number.isSafeInteger(nextNum)) return current;
  const curNum = /^\d+$/.test(current) ? Number.parseInt(current, 10) : 0;
  return nextNum > curNum ? String(nextNum) : current;
}

type DrainBufferResult = {
  remaining: string;
  pendingCr: boolean;
  sawData: boolean;
};

function drainBuffer(
  rawBuffer: string,
  flushTail: boolean,
  isClosed: () => boolean,
  dispatch: (frame: SseFrame) => boolean,
): DrainBufferResult {
  const pendingCr = !flushTail && rawBuffer.endsWith("\r");
  const slice = pendingCr ? rawBuffer.slice(0, -1) : rawBuffer;
  let buffer = slice.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  let sawData = false;
  let boundary = buffer.indexOf("\n\n");
  while (boundary >= 0) {
    const parsed = parseSseFrame(buffer.slice(0, boundary));
    buffer = buffer.slice(boundary + 2);
    if (parsed && dispatch(parsed)) sawData = true;
    if (isClosed()) return { remaining: "", pendingCr: false, sawData };
    boundary = buffer.indexOf("\n\n");
  }
  if (flushTail && !isClosed() && buffer.trim().length > 0) {
    const parsed = parseSseFrame(buffer);
    if (parsed && dispatch(parsed)) sawData = true;
    return { remaining: "", pendingCr: false, sawData };
  }
  return { remaining: buffer, pendingCr, sawData };
}

async function readResponseStream(
  response: Response,
  isClosed: () => boolean,
  dispatch: (frame: SseFrame) => boolean,
): Promise<boolean> {
  if (!response.body) return false;
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let pendingCr = false;
  let sawData = false;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (isClosed()) return sawData;
      if (done) {
        const prefix = pendingCr ? "\r" : "";
        const flushed = drainBuffer(buffer + prefix + decoder.decode(), true, isClosed, dispatch);
        return sawData || flushed.sawData;
      }
      const prefix = pendingCr ? "\r" : "";
      const chunk = decoder.decode(value, { stream: true });
      const drained = drainBuffer(buffer + prefix + chunk, false, isClosed, dispatch);
      buffer = drained.remaining;
      pendingCr = drained.pendingCr;
      if (drained.sawData) sawData = true;
      if (isClosed()) return sawData;
    }
  } finally {
    void reader.cancel().catch(() => {});
  }
}

/** 打开统一 SSE 流：仅在确实收到有效 data 帧后才重置重连预算，防止空 200 流 1Hz 无限重连。 */
export function openSseStream(options: SseStreamOptions): SseStreamHandle {
  const delays = options.reconnectDelaysMs ?? [];
  const advance = options.advanceCursor ?? advanceNumericCursor;
  let closed = false;
  let failures = 0;
  let cursor = options.initialCursor ?? "";
  let activeController: AbortController | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let resolveDone: (() => void) | null = null;
  const done = new Promise<void>((resolve) => {
    resolveDone = resolve;
  });

  const finish = (): void => {
    if (resolveDone) {
      const cb = resolveDone;
      resolveDone = null;
      cb();
    }
  };

  const close = (): void => {
    if (closed) return;
    closed = true;
    options.signal?.removeEventListener("abort", close);
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
    activeController?.abort();
    activeController = null;
    finish();
  };

  if (options.signal?.aborted) {
    close();
    return { close, done };
  }
  options.signal?.addEventListener("abort", close, { once: true });

  const dispatch = (frame: SseFrame): boolean => {
    if (frame.id) cursor = advance(cursor, frame.id);
    const result = options.onFrame(frame);
    return result !== false;
  };

  const scheduleReconnect = (): void => {
    if (closed) return;
    if (delays.length === 0) {
      close();
      return;
    }
    if (failures >= delays.length) {
      close();
      options.onGiveup?.();
      return;
    }
    const delay = delays[failures];
    failures += 1;
    timer = setTimeout(() => {
      timer = null;
      if (!closed) void connect();
    }, delay);
  };

  const connect = async (): Promise<void> => {
    if (closed) return;
    const controller = new AbortController();
    activeController = controller;
    const rawUrl = typeof options.url === "function" ? options.url(cursor) : options.url;
    const url = rawUrl.startsWith("/api/") || rawUrl === "/api" ? resolveApiUrl(rawUrl) : rawUrl;
    const headers: Record<string, string> = { ...(options.headers ?? {}) };
    if (cursor) headers["Last-Event-ID"] = cursor;
    try {
      const response = await fetch(url, {
        method: options.method ?? "GET",
        headers,
        body: options.body,
        signal: controller.signal,
      });
      if (closed) return;
      if (!response.ok) {
        const isNonRetryable = Boolean(options.nonRetryableStatuses?.has(response.status));
        if (delays.length === 0 || isNonRetryable) {
          await options.onHttpError?.(response);
          close();
          return;
        }
        const stop = (await options.onHttpError?.(response)) === true;
        if (stop) {
          close();
          return;
        }
        scheduleReconnect();
        return;
      }
      if (!response.body) {
        if (delays.length === 0) {
          await options.onHttpError?.(response);
          close();
          return;
        }
        scheduleReconnect();
        return;
      }
      const sawData = await readResponseStream(response, () => closed, dispatch);
      if (closed) return;
      if (sawData) failures = 0;
      scheduleReconnect();
    } catch (error) {
      if (closed) return;
      options.onNetworkError?.(error);
      scheduleReconnect();
    } finally {
      if (activeController === controller) activeController = null;
    }
  };

  void connect();
  return { close, done };
}
