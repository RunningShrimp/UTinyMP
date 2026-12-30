import {
  ApiError,
  type ApprovalDetail,
  type ChatMessage,
  type ConversationDetail,
} from "../lib/api";

/** 卡片决策的本地视图：服务端在会话详情里给审批当前状态表（approvals），
 *  打开会话时 seed 进来；本次会话内的新决策与 409 approval-decided 兜底
 *  叠加在其上。 */
export type CardDecision = "approved" | "rejected" | "expired" | "decided";

/** 上次打开的会话：刷新/切视图后自动恢复，避免审批中的会话丢失入口。 */
export const LAST_CID_KEY = "ftflow:last-conversation";

export function safeReadLastCid(): string | null {
  try {
    return localStorage.getItem(LAST_CID_KEY);
  } catch {
    return null;
  }
}

export function safeWriteLastCid(id: string): void {
  try {
    localStorage.setItem(LAST_CID_KEY, id);
  } catch {
    // 受限环境（隐私模式/配额耗尽）下忽略本地缓存写入异常
  }
}

export function safeClearLastCid(): void {
  try {
    localStorage.removeItem(LAST_CID_KEY);
  } catch {
    // 受限环境下忽略本地缓存清理异常
  }
}

export function isUnauthorizedError(cause: unknown): boolean {
  return cause instanceof ApiError && cause.status === 401;
}

export function reportAuthError(cause: unknown, onAuthError?: (error: unknown) => void): void {
  if (isUnauthorizedError(cause)) onAuthError?.(cause);
}

export function readApprovalDetail(
  details: Readonly<Record<string, ApprovalDetail>>,
  approvalId: string,
): ApprovalDetail | undefined {
  return Object.prototype.hasOwnProperty.call(details, approvalId)
    ? details[approvalId]
    : undefined;
}

export function sortMessages(messages: ChatMessage[]): ChatMessage[] {
  return [...messages].sort((a, b) => a.seq - b.seq);
}

export function normalizeDecision(status: string): CardDecision {
  if (status === "approved") return "approved";
  if (status === "rejected") return "rejected";
  if (status === "expired") return "expired";
  return "decided";
}

/** 已决策的卡片按服务端状态 seed；pending 不 seed（卡片保持可决策）。 */
export function decisionsFromDetail(detail: ConversationDetail): Record<string, CardDecision> {
  const seeded: Record<string, CardDecision> = {};
  for (const [approvalId, status] of Object.entries(detail.approvals)) {
    if (status !== "pending") seeded[approvalId] = normalizeDecision(status);
  }
  return seeded;
}

export function stateBadgeClass(state: string): string {
  if (state === "done") return "badge ok";
  if (state === "failed" || state === "cancelled") return "badge bad";
  return "badge";
}

export function findingSeverityClass(severity: string): string {
  if (severity === "error" || severity === "critical") return "badge bad";
  if (severity === "warn" || severity === "warning") return "badge warn";
  return "badge";
}

export function resolveCreateFailureMessage(
  detail: ConversationDetail,
  detailError: string | null,
): string | null {
  if (detailError !== null) return detailError;
  if (detail.conversation.state === "failed" && !detail.messages.some((m) => m.type === "error")) {
    return "会话首轮执行失败，请检查后端日志或补充输入重试。";
  }
  return null;
}
