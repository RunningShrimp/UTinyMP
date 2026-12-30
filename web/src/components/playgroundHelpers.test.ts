import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, EXIT_CODE_CONCURRENT } from "../lib/api";
import type { PlaygroundTurnRecord } from "./PlaygroundTurnView";
import {
  BLOB_REVOKE_DELAY_MS,
  buildAdoptMessages,
  canAdoptTurn,
  DEFAULT_MAX_TOKENS,
  DEFAULT_TEMPERATURE,
  downloadJsonBlob,
  formatCountdown,
  formatPlaygroundError,
  isAbortError,
  makeSessionSeed,
  parseCompareParams,
  phaseBadge,
  reduceTurnStreamEvent,
} from "./playgroundHelpers";

const makeTurn = (overrides: Partial<PlaygroundTurnRecord> = {}): PlaygroundTurnRecord => ({
  id: "t1",
  index: 1,
  createdAt: "12:00:00",
  prompt: "你好",
  system: null,
  device: "cpu",
  hasAdapter: true,
  baseText: "基座回答",
  finetunedText: "微调回答",
  baseDone: true,
  finetunedDone: true,
  baseLatencyMs: 100,
  finetunedLatencyMs: 120,
  baseError: null,
  finetunedError: null,
  order: ["base", "finetuned"],
  revealed: true,
  vote: null,
  streaming: false,
  ...overrides,
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("playgroundHelpers", () => {
  it("canAdoptTurn enforces blind reveal, completion, no error, and non-empty text", () => {
    expect(canAdoptTurn(makeTurn(), false)).toBe(true);
    expect(canAdoptTurn(makeTurn({ revealed: false }), true)).toBe(false);
    expect(canAdoptTurn(makeTurn({ revealed: false, hasAdapter: false }), true)).toBe(true);
    expect(canAdoptTurn(makeTurn({ streaming: true }), false)).toBe(false);
    expect(canAdoptTurn(makeTurn({ finetunedDone: false }), false)).toBe(false);
    expect(canAdoptTurn(makeTurn({ finetunedError: "boom" }), false)).toBe(false);
    expect(canAdoptTurn(makeTurn({ prompt: "   " }), false)).toBe(false);
    expect(canAdoptTurn(makeTurn({ finetunedText: "" }), false)).toBe(false);
  });

  it("buildAdoptMessages includes trimmed optional system message", () => {
    expect(buildAdoptMessages(makeTurn())).toEqual([
      { role: "user", content: "你好" },
      { role: "assistant", content: "微调回答" },
    ]);
    expect(buildAdoptMessages(makeTurn({ system: "  你是客服  " }))).toEqual([
      { role: "system", content: "你是客服" },
      { role: "user", content: "你好" },
      { role: "assistant", content: "微调回答" },
    ]);
  });

  it("phaseBadge maps all phases cleanly", () => {
    expect(phaseBadge("loading")).toEqual({ label: "查询状态中…", cls: "queued" });
    expect(phaseBadge("stopped")).toEqual({ label: "未启动", cls: "cancelled" });
    expect(phaseBadge("starting")).toEqual({ label: "模型加载中…", cls: "running" });
    expect(phaseBadge("running")).toEqual({ label: "运行中", cls: "succeeded" });
  });

  it("formatCountdown clamps negatives and formats seconds and minutes", () => {
    expect(formatCountdown(-5)).toBe("0s");
    expect(formatCountdown(42.9)).toBe("42s");
    expect(formatCountdown(65)).toBe("1m05s");
    expect(formatCountdown(900)).toBe("15m00s");
  });

  it("formatPlaygroundError formats concurrent lock, 409 conflict, generic ApiError, and plain errors", () => {
    const lockErr = new ApiError(409, "busy", null, "wait", EXIT_CODE_CONCURRENT);
    expect(formatPlaygroundError(lockErr, "start")).toContain("码 17");
    expect(formatPlaygroundError(lockErr, "start")).toContain("提示：wait");

    const conflictErr = new ApiError(409, "adapter mismatch", null, "switch", 9);
    expect(formatPlaygroundError(conflictErr, "start")).toContain("当前存在冲突（码 9）");

    const genericErr = new ApiError(502, "bad gateway", null, "retry");
    expect(formatPlaygroundError(genericErr, "compare")).toBe("502 bad gateway\n提示：retry");

    expect(formatPlaygroundError(new Error("network down"), "status")).toBe("network down");
  });

  it("makeSessionSeed includes project prefix and isAbortError matches AbortError only", () => {
    const seed = makeSessionSeed("demo");
    expect(seed.startsWith("demo-")).toBe(true);
    expect(seed.length).toBeGreaterThan("demo-".length + 6);

    const abortErr = new Error("aborted");
    abortErr.name = "AbortError";
    expect(isAbortError(abortErr)).toBe(true);
    expect(isAbortError(new Error("other"))).toBe(false);
    expect(isAbortError("AbortError")).toBe(false);
  });

  it("downloadJsonBlob triggers anchor download, removes node, and revokes blob URL after delay", () => {
    vi.useFakeTimers();
    const createObjectURL = vi.fn(() => "blob:mock-url");
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { value: createObjectURL, configurable: true });
    Object.defineProperty(URL, "revokeObjectURL", { value: revokeObjectURL, configurable: true });
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

    downloadJsonBlob("votes.json", { ok: true });

    expect(createObjectURL).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(document.querySelectorAll("a[download='votes.json']")).toHaveLength(0);
    expect(revokeObjectURL).not.toHaveBeenCalled();

    vi.advanceTimersByTime(BLOB_REVOKE_DELAY_MS);
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:mock-url");
  });

  it("reduceTurnStreamEvent handles meta, delta, lane_done, lane_error, and done events", () => {
    const initial = makeTurn({
      hasAdapter: false,
      device: "unknown",
      baseText: "",
      finetunedText: "",
      baseDone: false,
      finetunedDone: false,
      baseLatencyMs: null,
      finetunedLatencyMs: null,
      baseError: null,
      finetunedError: null,
      streaming: true,
    });

    const afterMeta = reduceTurnStreamEvent(initial, {
      type: "meta",
      prompt: "你好",
      has_adapter: true,
      device: "cuda",
    });
    expect(afterMeta.hasAdapter).toBe(true);
    expect(afterMeta.device).toBe("cuda");

    const afterBaseDelta = reduceTurnStreamEvent(afterMeta, {
      type: "delta",
      lane: "base",
      text: "你",
    });
    const afterFtDelta = reduceTurnStreamEvent(afterBaseDelta, {
      type: "delta",
      lane: "finetuned",
      text: "您",
    });
    expect(afterFtDelta.baseText).toBe("你");
    expect(afterFtDelta.finetunedText).toBe("您");

    const afterBaseDone = reduceTurnStreamEvent(afterFtDelta, {
      type: "lane_done",
      lane: "base",
      mode: "local",
      latency_ms: 88,
    });
    const afterFtDone = reduceTurnStreamEvent(afterBaseDone, {
      type: "lane_done",
      lane: "finetuned",
      mode: "local",
      latency_ms: 95,
    });
    expect(afterFtDone.baseDone).toBe(true);
    expect(afterFtDone.baseLatencyMs).toBe(88);
    expect(afterFtDone.finetunedDone).toBe(true);
    expect(afterFtDone.finetunedLatencyMs).toBe(95);

    const afterBaseErr = reduceTurnStreamEvent(afterMeta, {
      type: "lane_error",
      lane: "base",
      message: "base boom",
    });
    const afterFtErr = reduceTurnStreamEvent(afterBaseErr, {
      type: "lane_error",
      lane: "finetuned",
      message: "ft boom",
    });
    expect(afterFtErr.baseDone).toBe(true);
    expect(afterFtErr.baseError).toBe("base boom");
    expect(afterFtErr.finetunedDone).toBe(true);
    expect(afterFtErr.finetunedError).toBe("ft boom");

    const afterDone = reduceTurnStreamEvent(afterMeta, {
      type: "done",
    });
    expect(afterDone.streaming).toBe(false);
    expect(afterDone.baseDone).toBe(true);
    expect(afterDone.finetunedDone).toBe(true);
  });

  it("parseCompareParams parses valid values and falls back on blank, non-integer, or out-of-range inputs", () => {
    expect(parseCompareParams("512", "0.7")).toEqual({ maxTokens: 512, temperature: 0.7 });
    expect(parseCompareParams("1", "0")).toEqual({ maxTokens: 1, temperature: 0 });
    expect(parseCompareParams("4096", "2")).toEqual({ maxTokens: 4096, temperature: 2 });

    expect(parseCompareParams("", "")).toEqual({
      maxTokens: DEFAULT_MAX_TOKENS,
      temperature: DEFAULT_TEMPERATURE,
    });
    expect(parseCompareParams("   ", "   ")).toEqual({
      maxTokens: DEFAULT_MAX_TOKENS,
      temperature: DEFAULT_TEMPERATURE,
    });
    expect(parseCompareParams("0", "-0.1")).toEqual({
      maxTokens: DEFAULT_MAX_TOKENS,
      temperature: DEFAULT_TEMPERATURE,
    });
    expect(parseCompareParams("5000", "2.5")).toEqual({
      maxTokens: DEFAULT_MAX_TOKENS,
      temperature: DEFAULT_TEMPERATURE,
    });
    expect(parseCompareParams("12.5", "abc")).toEqual({
      maxTokens: DEFAULT_MAX_TOKENS,
      temperature: DEFAULT_TEMPERATURE,
    });
  });
});
