import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  type ApprovalDetail,
  type ChatMessage,
  type Conversation,
  type ConversationDetail,
} from "../lib/api";
import {
  decisionsFromDetail,
  findingSeverityClass,
  isUnauthorizedError,
  LAST_CID_KEY,
  normalizeDecision,
  readApprovalDetail,
  reportAuthError,
  resolveCreateFailureMessage,
  safeClearLastCid,
  safeReadLastCid,
  safeWriteLastCid,
  sortMessages,
  stateBadgeClass,
} from "./chatViewHelpers";

function makeTextMessage(seq: number, text: string): ChatMessage {
  return {
    seq,
    role: "user",
    type: "text",
    content: { text },
    refs: [],
    ts: "2026-12-29T00:00:00Z",
  };
}

function makeConversation(state: string): Conversation {
  return {
    id: "cid-1",
    title: "测试会话",
    state,
    stage: "init",
    project: null,
    job_id: null,
    brief: null,
    created_at: "2026-12-29T00:00:00Z",
    updated_at: "2026-12-29T00:00:00Z",
  };
}

function makeDetail(overrides?: Partial<ConversationDetail>): ConversationDetail {
  return {
    conversation: makeConversation("clarifying"),
    messages: [],
    approvals: {},
    approval_details: {},
    targets: [],
    last_event_seq: 0,
    ...overrides,
  };
}

function makeApprovalDetail(id: string): ApprovalDetail {
  return {
    approval_id: id,
    kind: "deploy",
    payload: { action: "train" },
    status: "pending",
    expires_at: "2026-12-30T00:00:00Z",
    created_at: "2026-12-29T00:00:00Z",
    decided_at: null,
    decided_by: null,
  };
}

afterEach(() => {
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("chatViewHelpers", () => {
  it("sortMessages sorts ascending by seq without mutating input", () => {
    const input: ChatMessage[] = [
      makeTextMessage(3, "third"),
      makeTextMessage(1, "first"),
      makeTextMessage(2, "second"),
    ];
    const sorted = sortMessages(input);
    expect(sorted.map((m) => m.seq)).toEqual([1, 2, 3]);
    expect(input.map((m) => m.seq)).toEqual([3, 1, 2]);
  });

  it("normalizeDecision and decisionsFromDetail map statuses and omit pending", () => {
    expect(normalizeDecision("approved")).toBe("approved");
    expect(normalizeDecision("rejected")).toBe("rejected");
    expect(normalizeDecision("expired")).toBe("expired");
    expect(normalizeDecision("something-else")).toBe("decided");

    const seeded = decisionsFromDetail(
      makeDetail({
        approvals: {
          "ap-1": "approved",
          "ap-2": "rejected",
          "ap-3": "expired",
          "ap-4": "pending",
          "ap-5": "unknown",
        },
      }),
    );
    expect(seeded).toEqual({
      "ap-1": "approved",
      "ap-2": "rejected",
      "ap-3": "expired",
      "ap-5": "decided",
    });
  });

  it("readApprovalDetail returns own properties only and ignores prototype keys", () => {
    const detail = makeApprovalDetail("ap-1");
    const map: Record<string, ApprovalDetail> = { "ap-1": detail };
    expect(readApprovalDetail(map, "ap-1")).toBe(detail);
    expect(readApprovalDetail(map, "missing")).toBeUndefined();
    expect(readApprovalDetail(map, "toString")).toBeUndefined();
    expect(readApprovalDetail(map, "constructor")).toBeUndefined();
  });

  it("stateBadgeClass and findingSeverityClass map known states and fallbacks", () => {
    expect(stateBadgeClass("done")).toBe("badge ok");
    expect(stateBadgeClass("failed")).toBe("badge bad");
    expect(stateBadgeClass("cancelled")).toBe("badge bad");
    expect(stateBadgeClass("clarifying")).toBe("badge");

    expect(findingSeverityClass("error")).toBe("badge bad");
    expect(findingSeverityClass("critical")).toBe("badge bad");
    expect(findingSeverityClass("warn")).toBe("badge warn");
    expect(findingSeverityClass("warning")).toBe("badge warn");
    expect(findingSeverityClass("info")).toBe("badge");
  });

  it("resolveCreateFailureMessage prefers detailError, flags silent failed state, else null", () => {
    expect(resolveCreateFailureMessage(makeDetail(), "network boom")).toBe("network boom");
    expect(
      resolveCreateFailureMessage(makeDetail({ conversation: makeConversation("failed") }), null),
    ).toBe("会话首轮执行失败，请检查后端日志或补充输入重试。");
    expect(
      resolveCreateFailureMessage(
        makeDetail({
          conversation: makeConversation("failed"),
          messages: [
            {
              seq: 1,
              role: "assistant",
              type: "error",
              content: { code: 2, message: "bad input", retryable: false, hint: null },
              refs: [],
              ts: "2026-12-29T00:00:00Z",
            },
          ],
        }),
        null,
      ),
    ).toBeNull();
    expect(resolveCreateFailureMessage(makeDetail(), null)).toBeNull();
  });

  it("isUnauthorizedError and reportAuthError forward only ApiError 401", () => {
    const err401 = new ApiError(401, "unauth");
    const err403 = new ApiError(403, "forbidden");
    const plain = new Error("other");
    const onAuthError = vi.fn();

    expect(isUnauthorizedError(err401)).toBe(true);
    expect(isUnauthorizedError(err403)).toBe(false);
    expect(isUnauthorizedError(plain)).toBe(false);

    reportAuthError(err403, onAuthError);
    reportAuthError(plain, onAuthError);
    expect(onAuthError).not.toHaveBeenCalled();

    reportAuthError(err401, onAuthError);
    expect(onAuthError).toHaveBeenCalledTimes(1);
    expect(onAuthError).toHaveBeenCalledWith(err401);
  });

  it("safeReadLastCid, safeWriteLastCid, and safeClearLastCid persist and tolerate storage failures", () => {
    expect(safeReadLastCid()).toBeNull();
    safeWriteLastCid("cid-42");
    expect(window.localStorage.getItem(LAST_CID_KEY)).toBe("cid-42");
    expect(safeReadLastCid()).toBe("cid-42");
    safeClearLastCid();
    expect(safeReadLastCid()).toBeNull();

    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("denied");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("quota");
    });
    vi.spyOn(Storage.prototype, "removeItem").mockImplementation(() => {
      throw new Error("denied");
    });
    expect(safeReadLastCid()).toBeNull();
    expect(() => safeWriteLastCid("cid-99")).not.toThrow();
    expect(() => safeClearLastCid()).not.toThrow();
  });
});
