"""带退出码的领域错误。退出码定义见 ADR-0021 与 docs/spec/prd-v0.2.md §10.4。"""

from __future__ import annotations

# 退出码表是 ADR-0021 / PRD §10.4 钉死的公共契约：各模块从这里 import，不在本地重定义。
EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_PARSE = 3
EXIT_SOURCE = 4
EXIT_QUALITY_GATE = 5
EXIT_APPROVAL = 6
EXIT_RECOVERY = 7
EXIT_EXPORT = 8
EXIT_RUNTIME = 9
EXIT_PREFLIGHT = 10
EXIT_LEAK = 11
EXIT_VERIFY = 12
EXIT_REMOTE_UNREACHABLE = 13
EXIT_BUDGET = 14
EXIT_TEACHER = 15
EXIT_CONTAINER = 16
EXIT_CONCURRENT = 17
EXIT_FINGERPRINT = 18

# 向后兼容别名（既有调用方与测试仍按旧名导入，不得删除）。
EXIT_INTERNAL = EXIT_RUNTIME
EXIT_NO_RUNTIME = EXIT_CONTAINER
EXIT_REMOTE_VERIFY = EXIT_FINGERPRINT

# 会话域退出码（ADR-0014，定义见 docs/design/agent-workflow/09-contracts.md §7）：
# 只用于会话资源（conversations/messages/approvals）；job 不存在仍沿既有码 → 404，不占用 30。
EXIT_CONVERSATION_NOT_FOUND = 30
EXIT_INVALID_STATE = 31
EXIT_APPROVAL_DECIDED = 32

# 全部 21 个公共退出码的权威枚举（供全局契约测试遍历校验，ADR-0021 §1）。
ALL_EXIT_CODES: tuple[int, ...] = (
    EXIT_OK,
    EXIT_CONFIG,
    EXIT_PARSE,
    EXIT_SOURCE,
    EXIT_QUALITY_GATE,
    EXIT_APPROVAL,
    EXIT_RECOVERY,
    EXIT_EXPORT,
    EXIT_RUNTIME,
    EXIT_PREFLIGHT,
    EXIT_LEAK,
    EXIT_VERIFY,
    EXIT_REMOTE_UNREACHABLE,
    EXIT_BUDGET,
    EXIT_TEACHER,
    EXIT_CONTAINER,
    EXIT_CONCURRENT,
    EXIT_FINGERPRINT,
    EXIT_CONVERSATION_NOT_FOUND,
    EXIT_INVALID_STATE,
    EXIT_APPROVAL_DECIDED,
)

# 主机指纹错误的 Problem type（RFC 9457）：前端按 type 区分「待确认」与「已变更」，
# 前者可带 --accept-new-host-key 重试，后者绝不自动重试。
ERROR_HOST_KEY_UNCONFIRMED = "urn:ftflow:error:host-key-unconfirmed"
ERROR_HOST_KEY_MISMATCH = "urn:ftflow:error:host-key-mismatch"

# 会话域、审批门与基础设施 Problem type（RFC 9457，仿 host-key 专用 URN 先例）：
# 前端按 type 区分「会话不存在 / 状态不允许 / 审批已决 / 需确认审批 / 运行时不可用」。
ERROR_CONVERSATION_NOT_FOUND = "urn:ftflow:error:conversation-not-found"
ERROR_INVALID_STATE = "urn:ftflow:error:invalid-state"
ERROR_APPROVAL_DECIDED = "urn:ftflow:error:approval-decided"
ERROR_APPROVAL_REQUIRED = "urn:ftflow:error:approval-required"
ERROR_SERVICE_UNAVAILABLE = "urn:ftflow:error:service-unavailable"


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
