import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  deployProject,
  downloadBlob,
  errorText,
  parseContentDispositionFilename,
  streamJobEvents,
  streamJobLogs,
} from "./api";

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("ApiError and errorText", () => {
  it("formats ApiError with and without hint and handles plain errors", () => {
    const withHint = new ApiError(409, "conflict", "urn:ftflow:error:conflict", "change key");
    expect(errorText(withHint)).toBe("409 conflict\n提示：change key");
    expect(errorText(new ApiError(404, "missing"))).toBe("404 missing");
    expect(errorText(new Error("boom"))).toBe("boom");
    expect(errorText("raw")).toBe("raw");
  });
});

describe("RFC 9457 Problem Details parsing", () => {
  it("surfaces problem+json fields through deployProject via sendJson and ApiError.extra", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            type: "urn:ftflow:error:preflight-failed",
            title: "Preflight Failed",
            status: 422,
            detail: "missing cuda",
            hint: "check driver",
            code: 10,
            checks: [{ code: "gpu", ok: false, message: "no gpu" }],
          }),
          {
            status: 422,
            headers: { "content-type": "application/problem+json" },
          },
        ),
      ),
    );

    const result = await deployProject("demo", "local", "tok");
    expect(result).toEqual({
      accepted: false,
      status: 422,
      detail: "missing cuda",
      hint: "check driver",
      code: 10,
      checks: [{ code: "gpu", ok: false, message: "no gpu" }],
    });
  });
});

describe("downloadBlob and filename parsing", () => {
  it("parses Content-Disposition filenames safely and passes AbortSignal", async () => {
    expect(
      parseContentDispositionFilename("attachment; filename*=UTF-8''demo%20file.zip", "fallback.zip"),
    ).toBe("demo file.zip");
    expect(
      parseContentDispositionFilename('attachment; filename="../escape.zip"', "fallback.zip"),
    ).toBe("fallback.zip");

    const createObjectURL = vi.fn(() => "blob:mock-url");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", { ...URL, createObjectURL, revokeObjectURL });
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

    const fetchMock = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) =>
        new Response("ok", {
          status: 200,
          headers: { "content-disposition": 'attachment; filename="report.csv"' },
        }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const controller = new AbortController();
    const filename = await downloadBlob("/data/templates/csv", "tok", "fallback.csv", controller.signal);
    expect(filename).toBe("report.csv");
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0]?.[1]?.signal).toBe(controller.signal);
  });
});

describe("SSE API wrappers", () => {
  it("dispatches log, note, error, done frames and skips ping and malformed JSON", async () => {
    const stream = [
      'data: {"type":"log","text":"hello\\n"}',
      ": ping",
      "data: {not-json",
      'data: {"type":"note","message":"truncated"}',
      'data: {"type":"error","message":"disk gone"}',
      'data: {"type":"done","status":"succeeded"}',
    ].join("\n\n") + "\n\n";

    let auth = "";
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
        auth = (init?.headers as Record<string, string>)?.Authorization ?? "";
        return new Response(stream, { status: 200 });
      }),
    );

    const seen = { text: [] as string[], note: [] as string[], error: [] as string[], done: [] as string[] };
    await streamJobLogs("demo", "job-1", "tok", {
      onText: (text) => seen.text.push(text),
      onNote: (msg) => seen.note.push(msg),
      onError: (msg) => seen.error.push(msg),
      onDone: (status) => seen.done.push(status),
    });

    expect(auth).toBe("Bearer tok");
    expect(seen).toEqual({
      text: ["hello\n"],
      note: ["truncated"],
      error: ["disk gone"],
      done: ["succeeded"],
    });
  });

  it("stops streamJobEvents on 404 problem+json without retrying", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({ detail: "job not found", hint: "refresh list" }),
        { status: 404, headers: { "content-type": "application/problem+json" } },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);
    const onError = vi.fn();
    const onGiveup = vi.fn();

    streamJobEvents("demo", "missing", "tok", {
      onEvent: vi.fn(),
      onError,
      onGiveup,
    });

    await vi.runAllTimersAsync();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(onError).toHaveBeenCalledTimes(1);
    expect(onError.mock.calls[0]?.[0]).toContain("refresh list");
    expect(onGiveup).toHaveBeenCalledTimes(1);
  });
});
