"""带退出码的领域错误。退出码定义见 docs/spec/prd-v0.2.md §10.4。"""

from __future__ import annotations


class FtwError(Exception):
    """可预期失败：带退出码、给用户的提示与修复建议。"""

    def __init__(self, message: str, code: int = 2, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.hint = hint
