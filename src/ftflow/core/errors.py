"""带退出码的领域错误。退出码定义见 docs/spec/prd-v0.2.md §10.4。"""

from __future__ import annotations

# 退出码表是 PRD §10.4 钉死的公共契约：各模块从这里 import，不在本地重定义。
EXIT_CONFIG = 2
EXIT_PARSE = 3
EXIT_SOURCE = 4
EXIT_APPROVAL = 6
EXIT_INTERNAL = 9
EXIT_PREFLIGHT = 10
EXIT_LEAK = 11
EXIT_VERIFY = 12
EXIT_REMOTE_UNREACHABLE = 13
EXIT_BUDGET = 14
EXIT_TEACHER = 15
EXIT_NO_RUNTIME = 16
EXIT_CONCURRENT = 17
EXIT_REMOTE_VERIFY = 18

# 会话域退出码（ADR-0014，定义见 docs/design/agent-workflow/09-contracts.md §7）：
# 只用于会话资源（conversations/messages/approvals）；job 不存在仍沿既有码 → 404，不占用 30。
EXIT_CONVERSATION_NOT_FOUND = 30
EXIT_INVALID_STATE = 31
EXIT_APPROVAL_DECIDED = 32

# 主机指纹错误的 Problem type（RFC 9457）：前端按 type 区分「待确认」与「已变更」，
# 前者可带 --accept-new-host-key 重试，后者绝不自动重试。
ERROR_HOST_KEY_UNCONFIRMED = "urn:ftflow:error:host-key-unconfirmed"
ERROR_HOST_KEY_MISMATCH = "urn:ftflow:error:host-key-mismatch"

# 会话域与审批门 Problem type（RFC 9457，仿 host-key 专用 URN 先例）：前端按 type
# 区分「会话不存在 / 状态不允许 / 审批已决 / 需确认审批」，据此渲染重试或人工介入入口。
ERROR_CONVERSATION_NOT_FOUND = "urn:ftflow:error:conversation-not-found"
ERROR_INVALID_STATE = "urn:ftflow:error:invalid-state"
ERROR_APPROVAL_DECIDED = "urn:ftflow:error:approval-decided"
ERROR_APPROVAL_REQUIRED = "urn:ftflow:error:approval-required"


class FtwError(Exception):
    """可预期失败：带退出码、给用户的提示与修复建议。"""

    def __init__(self, message: str, code: int = 2, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.hint = hint


class IdempotencyConflictError(FtwError):
    """同键异体（含 NULL 老行无法证明同体）：领域层专用类型。

    退出码仍走 EXIT_CONFIG，公共退出码契约不变；HTTP 边界用 isinstance 翻 409，
    不再靠中文消息子串猜（串一改就静默退化成 500）。FtwError 的既有调用方照常兼容。
    """
