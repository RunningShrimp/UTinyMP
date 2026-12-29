import { afterEach, describe, expect, it, vi } from "vitest";
import { openConversationEvents } from "./chat";
import { advanceNumericCursor, openSseStream, parseSseFrame, parseSseJson } from "./sse";

function chunkedStream(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("sse frame parsing", () => {
  it("strips only a single leading space and concatenates multi-line data", () => {
    const frame = parseSseFrame(
      ": heartbeat\nevent: delta \nid: 42\ndata: line1\ndata:  indented\n",
    );
    expect(frame).toEqual({
      event: "delta",
      id: "42",
      data: "line1\n indented",
    });
  });

  it("ignores comment-only frames and NUL ids", () => {
    expect(parseSseFrame(": ping")).toBeNull();
    expect(parseSseFrame("id: 1\0bad\ndata: ok")).toEqual({
      event: "",
      id: "",
      data: "ok",
    });
  });

  it("handles malformed JSON via onJsonError callback without throwing", () => {
    const onJsonError = vi.fn();
    expect(parseSseJson("{broken", onJsonError)).toBeNull();
    expect(onJsonError).toHaveBeenCalledTimes(1);
    expect(onJsonError.mock.calls[0]?.[1]).toBe("{broken");
  });

  it("keeps numeric cursors monotonic", () => {
    expect(advanceNumericCursor("5", "3")).toBe("5");
    expect(advanceNumericCursor("5", "9")).toBe("9");
    expect(advanceNumericCursor("5", "abc")).toBe("5");
  });
});

describe("openSseStream", () => {
  it("normalizes CRLF/CR split across chunk boundaries", async () => {
    const frames: Array<{ event: string; id: string; data: string }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(chunkedStream(["event: msg\r", "\ndata: first\r\r", "data: second\r\n\r\n"]), {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        }),
      ),
    );

    const handle = openSseStream({
      url: "/api/test",
      onFrame: (frame) => {
        frames.push(frame);
        return true;
      },
    });
    await handle.done;

    expect(frames).toEqual([
      { event: "msg", id: "", data: "first" },
      { event: "", id: "", data: "second" },
    ]);
  });

  it("cancels reader in finally and respects AbortSignal", async () => {
    const cancelSpy = vi.fn(async () => undefined);
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode("data: hello\n\n"));
      },
      cancel: cancelSpy,
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(body, { status: 200 })),
    );

    const controller = new AbortController();
    const seen: string[] = [];
    const handle = openSseStream({
      url: "/api/stream",
      signal: controller.signal,
      onFrame: (frame) => {
        seen.push(frame.data);
        controller.abort();
      },
    });
    await handle.done;
    await Promise.resolve();

    expect(seen).toEqual(["hello"]);
    expect(cancelSpy).toHaveBeenCalled();
  });

  it("bounds reconnects on empty 200 streams instead of looping forever", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(
      async () => new Response(chunkedStream([]), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const onGiveup = vi.fn();

    openSseStream({
      url: "/api/empty",
      reconnectDelaysMs: [10, 20],
      onFrame: () => true,
      onGiveup,
    });

    await vi.runAllTimersAsync();
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(onGiveup).toHaveBeenCalledTimes(1);
  });
});

describe("openConversationEvents", () => {
  it("uses fetch SSE, stops on 401, and avoids empty-stream 1Hz loops", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(
      async () => new Response(JSON.stringify({ detail: "unauthorized" }), { status: 401 }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const onAuthError = vi.fn();
    const onGiveup = vi.fn();

    openConversationEvents(
      "cid-1",
      {
        onMessage: vi.fn(),
        onApproval: vi.fn(),
        onState: vi.fn(),
        onStage: vi.fn(),
        onError: vi.fn(),
        onTerminal: vi.fn(),
        onGiveup,
      },
      { onAuthError },
    );

    await vi.runAllTimersAsync();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(onAuthError).toHaveBeenCalledTimes(1);
    expect(onGiveup).not.toHaveBeenCalled();

    fetchMock.mockImplementation(async () => new Response(chunkedStream([]), { status: 200 }));
    fetchMock.mockClear();
    const onEmptyGiveup = vi.fn();
    openConversationEvents(
      "cid-2",
      {
        onMessage: vi.fn(),
        onApproval: vi.fn(),
        onState: vi.fn(),
        onStage: vi.fn(),
        onError: vi.fn(),
        onTerminal: vi.fn(),
        onGiveup: onEmptyGiveup,
      },
      { initialCursor: 10, currentState: "running" },
    );

    await vi.runAllTimersAsync();
    expect(fetchMock).toHaveBeenCalledTimes(4);
    expect(onEmptyGiveup).toHaveBeenCalledTimes(1);
  });

  it("ignores replayed terminal state <= initialCursor and closes on new terminal state", async () => {
    const payload = [
      'event: chat.state.changed\nid: 5\ndata: {"conversation_id":"c1","seq":5,"to_state":"done","from_state":"running","stage":"s","actor":"sys","at":"t"}',
      'event: chat.state.changed\nid: 6\ndata: {"conversation_id":"c1","seq":6,"to_state":"failed","from_state":"running","stage":"s","actor":"sys","at":"t"}',
    ].join("\n\n") + "\n\n";
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(chunkedStream([payload]), { status: 200 })),
    );

    const onState = vi.fn();
    const onTerminal = vi.fn();
    openConversationEvents(
      "c1",
      {
        onMessage: vi.fn(),
        onApproval: vi.fn(),
        onState,
        onStage: vi.fn(),
        onError: vi.fn(),
        onTerminal,
        onGiveup: vi.fn(),
      },
      { initialCursor: 5, currentState: "running" },
    );

    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(onState).toHaveBeenCalledTimes(1);
    expect(onState.mock.calls[0]?.[0].toState).toBe("failed");
    expect(onTerminal).toHaveBeenCalledWith("failed");
  });
});
