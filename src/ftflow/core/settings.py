"""工作区设置中心与 0600 本地机密库（REQ-ONB-003，严格叶模块）。

仅依赖标准库、Pydantic、`core/errors.py`、`core/locks.py` 与 `core/paths.py`，供
`models` / `doctor` / `runner` / `distill` / `planner` / `api` 共用，避免循环依赖。
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import stat
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ftflow.core import locks
from ftflow.core.errors import EXIT_CONFIG, FtwError
from ftflow.core.paths import WORKSPACE_CACHE_DIR

STATE_DIR = "state"
SETTINGS_FILE = "settings.json"
SECRETS_FILE = "secrets.json"
SECRETS_MODE = 0o600
MASK_MIN_LEN = 8
MASK_PREFIX_MIN_LEN = 12
MASK_TAIL_LEN = 4
MASK_STARS = "****"
SCRUB_MIN_LEN = 4
SCRUB_PLACEHOLDER = "***"
PROBE_TIMEOUT_S = 10.0
PROBE_MAX_DETAIL_CHARS = 200
PROBE_MAX_TOKENS = 1
ANTHROPIC_PROVIDER = "anthropic"
ANTHROPIC_VERSION = "2023-06-01"
ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
SLOT_NAMES: tuple[str, ...] = ("chat_llm", "distill_teacher", "eval_judge")

HF_TOKEN_ENV = "HF_TOKEN"
MODELSCOPE_TOKEN_ENV = "MODELSCOPE_API_TOKEN"
HF_ENDPOINT_ENV = "HF_ENDPOINT"
MODELSCOPE_ENDPOINT_ENV = "MODELSCOPE_ENDPOINT"

BEARER_RE = re.compile(r"(Bearer\s+)\S+", re.IGNORECASE)
SK_TOKEN_RE = re.compile(r"sk-[A-Za-z0-9_-]{8,}")
HF_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{8,}")
X_API_KEY_RE = re.compile(
    r"""((?:["']?)x-api-key(?:["']?)\s*[:=]\s*["']?)([^\s"',;}\]]+)""",
    re.IGNORECASE,
)
MODELSCOPE_TOKEN_RE = re.compile(
    r"""((?:["']?)MODELSCOPE_API_TOKEN(?:["']?)\s*[:=]\s*["']?)([^\s"',;}\]]+)""",
    re.IGNORECASE,
)
LOCAL_PROBE_PROVIDERS = frozenset({"ollama", "vllm"})
HOSTNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]*(?::(\d{1,5}))?$")
MAX_PORT = 65535


class LlmSlotSettings(BaseModel):
    """单个 LLM 槽位的非敏感偏好（对话 / 蒸馏教师 / 评委）。"""

    model_config = ConfigDict(extra="forbid")

    provider: str = ""
    base_url: str = ""
    model: str = ""


class HubSettings(BaseModel):
    """模型源非敏感偏好（镜像地址与域）。"""

    model_config = ConfigDict(extra="forbid")

    hf_mirror: str = ""
    modelscope_domain: str = ""


class WorkspaceSettings(BaseModel):
    """工作区非敏感设置（`<workspace>/state/settings.json`）。"""

    model_config = ConfigDict(extra="forbid")

    chat_llm: LlmSlotSettings = Field(default_factory=LlmSlotSettings)
    distill_teacher: LlmSlotSettings = Field(default_factory=LlmSlotSettings)
    eval_judge: LlmSlotSettings = Field(default_factory=LlmSlotSettings)
    hub: HubSettings = Field(default_factory=HubSettings)
    cache_root: str = ""


class WorkspaceSecrets(BaseModel):
    """工作区受限权限机密库（`<workspace>/state/secrets.json`，mode 0600）。"""

    model_config = ConfigDict(extra="forbid")

    chat_llm_api_key: str = Field(default="", repr=False)
    distill_teacher_api_key: str = Field(default="", repr=False)
    eval_judge_api_key: str = Field(default="", repr=False)
    hf_token: str = Field(default="", repr=False)
    modelscope_token: str = Field(default="", repr=False)

    def non_empty_values(self) -> tuple[str, ...]:
        """返回全部非空密钥原文（仅用于内存脱敏匹配，绝不外泄或写日志）。"""
        return tuple(
            value
            for value in (
                self.chat_llm_api_key,
                self.distill_teacher_api_key,
                self.eval_judge_api_key,
                self.hf_token,
                self.modelscope_token,
            )
            if value
        )


class LlmSlotPatch(BaseModel):
    """单个 LLM 槽位的三态补丁：None 保持、""/clear 清空、非空校验更新。"""

    model_config = ConfigDict(extra="forbid")

    provider: str | None = None
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    clear_api_key: bool = False


class HubPatch(BaseModel):
    """模型源配置的三态补丁。"""

    model_config = ConfigDict(extra="forbid")

    hf_mirror: str | None = None
    modelscope_domain: str | None = None
    hf_token: str | None = Field(default=None, repr=False)
    modelscope_token: str | None = Field(default=None, repr=False)
    clear_hf_token: bool = False
    clear_modelscope_token: bool = False


class SettingsPatch(BaseModel):
    """工作区设置三态更新请求体（PUT /api/settings 与 core 共用）。"""

    model_config = ConfigDict(extra="forbid")

    chat_llm: LlmSlotPatch | None = None
    distill_teacher: LlmSlotPatch | None = None
    eval_judge: LlmSlotPatch | None = None
    hub: HubPatch | None = None
    cache_root: str | None = None
    clear_chat_llm_api_key: bool = False
    clear_distill_teacher_api_key: bool = False
    clear_eval_judge_api_key: bool = False
    clear_hf_token: bool = False
    clear_modelscope_token: bool = False
    clear_cache_root: bool = False


@dataclass(frozen=True)
class EndpointProbe:
    """连通性探测参数对象（`repr` 隐藏 api_key 与 extra_scrub，避免意外打印泄漏）。"""

    slot: str
    provider: str
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    timeout_s: float = PROBE_TIMEOUT_S
    extra_scrub: tuple[str, ...] = field(default=(), repr=False)


def _settings_path(root: Path) -> Path:
    return root / STATE_DIR / SETTINGS_FILE


def _secrets_path(root: Path) -> Path:
    return root / STATE_DIR / SECRETS_FILE


def _has_ctrl_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _validate_text(value: str, label: str) -> str:
    if _has_ctrl_chars(value):
        raise FtwError(f"{label} 不能包含控制字符或换行", code=EXIT_CONFIG)
    return value.strip()


def normalize_base_url(value: str) -> str:
    """归一化 base_url（小写 scheme/netloc、去尾斜杠），供跨主机比较使用。"""
    text = value.strip()
    if not text:
        return ""
    parsed = urlparse(text)
    if not parsed.scheme or not parsed.netloc:
        return text.rstrip("/")
    path = parsed.path.rstrip("/")
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}"


def validate_url(value: str, label: str) -> str:
    """校验 http/https URL（空串表示清空，拒绝控制字符、userinfo 与 query/fragment）。"""
    text = _validate_text(value, label)
    if not text:
        return ""
    if any(ch.isspace() for ch in text):
        raise FtwError(f"{label} 不能包含空白字符", code=EXIT_CONFIG)
    parsed = urlparse(text)
    if parsed.scheme.lower() not in ALLOWED_URL_SCHEMES or not parsed.netloc:
        raise FtwError(f"{label} 必须是合法的 http/https URL", code=EXIT_CONFIG)
    if parsed.username is not None or parsed.password is not None:
        raise FtwError(f"{label} 不能包含 userinfo 凭据", code=EXIT_CONFIG)
    if parsed.query or parsed.fragment or "?" in text or "#" in text:
        raise FtwError(f"{label} 不能包含 query 或 fragment", code=EXIT_CONFIG)
    return text


def _validate_domain_or_url(value: str, label: str) -> str:
    text = _validate_text(value, label)
    if not text:
        return ""
    if any(ch.isspace() for ch in text):
        raise FtwError(f"{label} 不能包含空白字符", code=EXIT_CONFIG)
    if "://" in text:
        return validate_url(text, label)
    match = HOSTNAME_RE.fullmatch(text)
    if not match or ".." in text:
        raise FtwError(f"{label} 必须是合法域名或 http/https URL", code=EXIT_CONFIG)
    port = match.group(1)
    if port is not None and not (1 <= int(port) <= MAX_PORT):
        raise FtwError(f"{label} 端口号超出合法范围", code=EXIT_CONFIG)
    return text


def _validate_cache_root(value: str) -> str:
    text = _validate_text(value, "cache_root")
    if not text:
        return ""
    candidate = Path(text)
    if not candidate.is_absolute() and not text.startswith("~") and ".." in candidate.parts:
        raise FtwError("相对 cache_root 不能包含 .. 路径穿越", code=EXIT_CONFIG)
    return text


def mask_secret(value: str) -> str:
    """密钥脱敏预览：短于 8 字符只返 `****`，其余不回显完整原文。"""
    if not value:
        return ""
    if len(value) < MASK_MIN_LEN:
        return MASK_STARS
    if len(value) < MASK_PREFIX_MIN_LEN:
        return f"{MASK_STARS}{value[-MASK_TAIL_LEN:]}"
    return f"{value[:3]}{MASK_STARS}{value[-MASK_TAIL_LEN:]}"


def scrub_secrets(text: str, extra_values: Iterable[str] = ()) -> str:
    """擦除已知密钥原文（长度 >= 4）与常见 Bearer/sk-/hf_/x-api-key/MODELSCOPE_API_TOKEN 模式。"""
    if not text:
        return text
    cleaned = text
    literals = sorted(
        {value for value in extra_values if value and len(value) >= SCRUB_MIN_LEN},
        key=len,
        reverse=True,
    )
    for secret in literals:
        cleaned = cleaned.replace(secret, SCRUB_PLACEHOLDER)
    cleaned = BEARER_RE.sub(rf"\1{SCRUB_PLACEHOLDER}", cleaned)
    cleaned = SK_TOKEN_RE.sub(f"sk-{SCRUB_PLACEHOLDER}", cleaned)
    cleaned = HF_TOKEN_RE.sub(f"hf_{SCRUB_PLACEHOLDER}", cleaned)
    cleaned = X_API_KEY_RE.sub(rf"\1{SCRUB_PLACEHOLDER}", cleaned)
    cleaned = MODELSCOPE_TOKEN_RE.sub(rf"\1{SCRUB_PLACEHOLDER}", cleaned)
    return cleaned


def _read_json_file(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink():
        raise FtwError(f"{label} 不能是符号链接", code=EXIT_CONFIG)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FtwError(f"读取 {label} 失败：{exc}", code=EXIT_CONFIG) from exc
    if not isinstance(raw, dict):
        raise FtwError(f"{label} 顶层必须是 JSON 对象", code=EXIT_CONFIG)
    return raw


def _write_json_atomic(path: Path, payload: dict[str, Any], *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise FtwError(f"{path.name} 不能是符号链接", code=EXIT_CONFIG)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _check_and_fix_secrets_mode(path: Path) -> str | None:
    """检查 secrets.json 权限；非 0600 时收敛回 0600 并返回告警文本。"""
    if path.is_symlink() or not path.exists():
        return None
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        return None
    if mode == SECRETS_MODE:
        return None
    try:
        os.chmod(path, SECRETS_MODE)
    except OSError as exc:
        return f"secrets.json 权限过宽（{oct(mode)}），且自动修复失败：{exc}"
    return f"检测到 secrets.json 权限为 {oct(mode)}，已自动收敛为 0o600"


def load_settings(root: Path) -> WorkspaceSettings:
    """读取非敏感工作区设置；文件不存在时返回默认值且零副作用。"""
    path = _settings_path(root)
    if not path.exists() and not path.is_symlink():
        return WorkspaceSettings()
    raw = _read_json_file(path, SETTINGS_FILE)
    try:
        return WorkspaceSettings.model_validate(raw)
    except ValidationError as exc:
        raise FtwError(f"{SETTINGS_FILE} 校验失败：{exc}", code=EXIT_CONFIG) from exc


def _load_secrets_with_warning(root: Path) -> tuple[WorkspaceSecrets, str | None]:
    path = _secrets_path(root)
    if not path.exists() and not path.is_symlink():
        return WorkspaceSecrets(), None
    if path.is_symlink():
        raise FtwError(f"{SECRETS_FILE} 不能是符号链接", code=EXIT_CONFIG)
    warning = _check_and_fix_secrets_mode(path)
    raw = _read_json_file(path, SECRETS_FILE)
    try:
        return WorkspaceSecrets.model_validate(raw), warning
    except ValidationError as exc:
        raise FtwError(f"{SECRETS_FILE} 校验失败：{exc}", code=EXIT_CONFIG) from exc


def load_secrets(root: Path) -> WorkspaceSecrets:
    """读取受限权限机密库；文件不存在时返回空对象且零副作用。"""
    secrets, _ = _load_secrets_with_warning(root)
    return secrets


def secret_values_for_scrub(root: Path) -> tuple[str, ...]:
    """安全获取待脱敏密钥值：损坏或缺失时返回空元组，绝不遮蔽原错误。"""
    try:
        return load_secrets(root).non_empty_values()
    except (FtwError, OSError):
        return ()


def effective_cache_root(root: Path) -> Path:
    """解析有效模型缓存根目录（零文件系统副作用，不建目录）。"""
    configured = load_settings(root).cache_root.strip()
    if not configured:
        return root / WORKSPACE_CACHE_DIR
    candidate = Path(configured).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate.resolve()


def hub_env_values(root: Path) -> tuple[dict[str, str], tuple[tuple[str, str], ...]]:
    """返回 `(机密变量字典, 非机密键值对)`：机密名进容器 `-e VAR`，值仅进子进程 env。"""
    ws_settings = load_settings(root)
    ws_secrets = load_secrets(root)
    secret_env: dict[str, str] = {}
    if ws_secrets.hf_token:
        secret_env[HF_TOKEN_ENV] = ws_secrets.hf_token
    if ws_secrets.modelscope_token:
        secret_env[MODELSCOPE_TOKEN_ENV] = ws_secrets.modelscope_token
    non_secret: list[tuple[str, str]] = []
    if ws_settings.hub.hf_mirror:
        non_secret.append((HF_ENDPOINT_ENV, ws_settings.hub.hf_mirror))
    if ws_settings.hub.modelscope_domain:
        non_secret.append((MODELSCOPE_ENDPOINT_ENV, ws_settings.hub.modelscope_domain))
    return secret_env, tuple(non_secret)


def merged_hub_env(root: Path | None) -> tuple[dict[str, str], tuple[str, ...]]:
    """合并工作区 hub 凭据/镜像到 os.environ 副本，并返回待脱敏密钥元组。"""
    env = os.environ.copy()
    if root is None:
        return env, ()
    secret_env, non_secret = hub_env_values(root)
    for key, value in non_secret:
        env[key] = value
    for key, value in secret_env.items():
        env[key] = value
    return env, secret_values_for_scrub(root)


def resolve_slot(root: Path, slot: str) -> tuple[LlmSlotSettings, str]:
    """读取指定槽位的非敏感设置与密钥原文（仅内部运行时使用）。"""
    if slot not in SLOT_NAMES:
        raise FtwError(f"未知设置槽位：{slot}", code=EXIT_CONFIG)
    ws_settings = load_settings(root)
    ws_secrets = load_secrets(root)
    slot_cfg: LlmSlotSettings = getattr(ws_settings, slot)
    secret_val: str = getattr(ws_secrets, f"{slot}_api_key")
    return slot_cfg, secret_val


def secret_getter_for_slot(root: Path, slot: str) -> Callable[[], str]:
    """返回按需从 secrets.json 读取槽位密钥的闭包（禁止写入 os.environ）。"""
    if slot not in SLOT_NAMES:
        raise FtwError(f"未知设置槽位：{slot}", code=EXIT_CONFIG)
    field_name = f"{slot}_api_key"

    def _read() -> str:
        return str(getattr(load_secrets(root), field_name))

    return _read


def _slot_public_view(slot_cfg: LlmSlotSettings, secret_value: str) -> dict[str, Any]:
    return {
        "provider": slot_cfg.provider,
        "base_url": slot_cfg.base_url,
        "model": slot_cfg.model,
        "has_api_key": bool(secret_value),
        "api_key_preview": mask_secret(secret_value),
    }


def public_settings_view(root: Path) -> dict[str, Any]:
    """脱敏设置视图：绝不返回明文密钥，仅返回 has_*、掩码预览与告警。"""
    ws_settings = load_settings(root)
    ws_secrets, warning = _load_secrets_with_warning(root)
    return {
        "chat_llm": _slot_public_view(ws_settings.chat_llm, ws_secrets.chat_llm_api_key),
        "distill_teacher": _slot_public_view(
            ws_settings.distill_teacher, ws_secrets.distill_teacher_api_key
        ),
        "eval_judge": _slot_public_view(ws_settings.eval_judge, ws_secrets.eval_judge_api_key),
        "hub": {
            "hf_mirror": ws_settings.hub.hf_mirror,
            "modelscope_domain": ws_settings.hub.modelscope_domain,
            "has_hf_token": bool(ws_secrets.hf_token),
            "hf_token_preview": mask_secret(ws_secrets.hf_token),
            "has_modelscope_token": bool(ws_secrets.modelscope_token),
            "modelscope_token_preview": mask_secret(ws_secrets.modelscope_token),
        },
        "cache_root": ws_settings.cache_root,
        "effective_cache_root": str(effective_cache_root(root)),
        "secrets_mode_warning": warning,
    }


def apply_slot_patch(
    current: LlmSlotSettings,
    current_key: str,
    patch: LlmSlotPatch | None,
    *,
    clear_flag: bool = False,
) -> tuple[LlmSlotSettings, str]:
    """对单个 LLM 槽位应用三态补丁（供 update_settings 与测试探针复用）。"""
    provider, base_url, model = current.provider, current.base_url, current.model
    api_key = current_key
    if clear_flag:
        api_key = ""
    if patch is not None:
        if patch.provider is not None:
            provider = _validate_text(patch.provider, "provider")
        if patch.base_url is not None:
            base_url = validate_url(patch.base_url, "base_url")
        if patch.model is not None:
            model = _validate_text(patch.model, "model")
        if patch.clear_api_key:
            api_key = ""
        elif patch.api_key is not None:
            api_key = _validate_text(patch.api_key, "api_key")
    updated = LlmSlotSettings(provider=provider, base_url=base_url, model=model)
    return updated, api_key


def _apply_hub_patch(
    current: HubSettings, secrets_data: dict[str, str], patch: SettingsPatch
) -> tuple[HubSettings, bool]:
    hf_mirror, ms_domain = current.hf_mirror, current.modelscope_domain
    secrets_dirty = False
    if patch.clear_hf_token:
        secrets_data["hf_token"] = ""
        secrets_dirty = True
    if patch.clear_modelscope_token:
        secrets_data["modelscope_token"] = ""
        secrets_dirty = True
    hub = patch.hub
    if hub is not None:
        if hub.hf_mirror is not None:
            hf_mirror = validate_url(hub.hf_mirror, "hf_mirror")
        if hub.modelscope_domain is not None:
            ms_domain = _validate_domain_or_url(hub.modelscope_domain, "modelscope_domain")
        if hub.clear_hf_token:
            secrets_data["hf_token"] = ""
            secrets_dirty = True
        elif hub.hf_token is not None:
            secrets_data["hf_token"] = _validate_text(hub.hf_token, "hf_token")
            secrets_dirty = True
        if hub.clear_modelscope_token:
            secrets_data["modelscope_token"] = ""
            secrets_dirty = True
        elif hub.modelscope_token is not None:
            secrets_data["modelscope_token"] = _validate_text(
                hub.modelscope_token, "modelscope_token"
            )
            secrets_dirty = True
    return HubSettings(hf_mirror=hf_mirror, modelscope_domain=ms_domain), secrets_dirty


def _update_settings_locked(root: Path, patch: SettingsPatch) -> dict[str, Any]:
    current = load_settings(root)
    current_secrets = load_secrets(root)
    settings_data = current.model_dump()
    secrets_data: dict[str, str] = current_secrets.model_dump()
    secrets_dirty = False
    for slot in SLOT_NAMES:
        slot_patch: LlmSlotPatch | None = getattr(patch, slot)
        clear_flag: bool = getattr(patch, f"clear_{slot}_api_key")
        key_field = f"{slot}_api_key"
        old_slot: LlmSlotSettings = getattr(current, slot)
        updated_slot, updated_key = apply_slot_patch(
            old_slot, secrets_data[key_field], slot_patch, clear_flag=clear_flag
        )
        settings_data[slot] = updated_slot.model_dump()
        if clear_flag or (
            slot_patch is not None
            and (slot_patch.clear_api_key or slot_patch.api_key is not None)
        ):
            secrets_data[key_field] = updated_key
            secrets_dirty = True
    updated_hub, hub_dirty = _apply_hub_patch(current.hub, secrets_data, patch)
    settings_data["hub"] = updated_hub.model_dump()
    secrets_dirty = secrets_dirty or hub_dirty
    if patch.clear_cache_root:
        settings_data["cache_root"] = ""
    elif patch.cache_root is not None:
        settings_data["cache_root"] = _validate_cache_root(patch.cache_root)
    validated_settings = WorkspaceSettings.model_validate(settings_data).model_dump()
    if secrets_dirty:
        _write_json_atomic(
            _secrets_path(root),
            WorkspaceSecrets.model_validate(secrets_data).model_dump(),
            mode=SECRETS_MODE,
        )
    _write_json_atomic(_settings_path(root), validated_settings)
    return public_settings_view(root)


def update_settings(root: Path, patch: SettingsPatch) -> dict[str, Any]:
    """按三态语义在 settings 锁下更新设置与机密库，机密库原子写入且强制权限 0600。"""
    with locks.acquire(root, ("settings",)):
        return _update_settings_locked(root, patch)


def _probe_request_args(req: EndpointProbe) -> tuple[str, dict[str, str], dict[str, Any]]:
    base = req.base_url.rstrip("/")
    if req.provider.strip().lower() == ANTHROPIC_PROVIDER:
        headers = {"anthropic-version": ANTHROPIC_VERSION, "Content-Type": "application/json"}
        if req.api_key:
            headers["x-api-key"] = req.api_key
        body: dict[str, Any] = {
            "model": req.model,
            "max_tokens": PROBE_MAX_TOKENS,
            "system": "ping",
            "messages": [{"role": "user", "content": "ping"}],
        }
        return f"{base}/v1/messages", headers, body
    headers = {"Content-Type": "application/json"}
    if req.api_key:
        headers["Authorization"] = f"Bearer {req.api_key}"
    body = {
        "model": req.model,
        "max_tokens": PROBE_MAX_TOKENS,
        "messages": [{"role": "user", "content": "ping"}],
    }
    return f"{base}/chat/completions", headers, body


def _check_probe_ip(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address, *, allow_loopback: bool
) -> None:
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if addr.is_loopback:
        if allow_loopback:
            return
        raise FtwError(
            "禁止探测本地回环地址（仅 ollama / vllm 允许）",
            code=EXIT_CONFIG,
        )
    if (
        addr.is_link_local
        or addr.is_multicast
        or addr.is_unspecified
        or addr.is_private
        or addr.is_reserved
    ):
        raise FtwError(f"禁止探测内网或受限地址：{addr}", code=EXIT_CONFIG)


def _validate_probe_target(base_url: str, provider: str) -> None:
    """SSRF 防护：拒绝链路本地/私网/组播/未指定地址，仅本地推理 provider 放行回环。"""
    parsed = urlparse(base_url)
    raw_host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not raw_host:
        raise FtwError("base_url 缺少主机名", code=EXIT_CONFIG)
    allow_loopback = provider.strip().lower() in LOCAL_PROBE_PROVIDERS
    if raw_host == "localhost" or raw_host.endswith(".localhost"):
        if allow_loopback:
            return
        raise FtwError(
            "禁止探测本地回环地址（仅 ollama / vllm 允许）",
            code=EXIT_CONFIG,
        )
    host_no_zone = raw_host.split("%", 1)[0]
    try:
        literal = ipaddress.ip_address(host_no_zone)
    except ValueError:
        literal = None
    if literal is not None:
        _check_probe_ip(literal, allow_loopback=allow_loopback)
        return
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        infos = socket.getaddrinfo(raw_host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise FtwError(f"无法解析探测目标域名：{raw_host}", code=EXIT_CONFIG) from exc
    if not infos:
        raise FtwError(f"无法解析探测目标域名：{raw_host}", code=EXIT_CONFIG)
    for info in infos:
        sockaddr = info[4]
        ip_str = str(sockaddr[0]).split("%", 1)[0]
        try:
            resolved = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise FtwError(f"探测目标解析结果非法：{ip_str}", code=EXIT_CONFIG) from exc
        _check_probe_ip(resolved, allow_loopback=allow_loopback)


def probe_endpoint(req: EndpointProbe) -> dict[str, Any]:
    """探测 LLM 端点连通性（OpenAI / Anthropic）；错误细节先全量脱敏再截断。"""
    import httpx

    validated_url = validate_url(req.base_url, "base_url")
    provider = _validate_text(req.provider, "provider")
    model = _validate_text(req.model, "model")
    if not provider or not validated_url or not model:
        return {"ok": False, "latency_ms": 0, "detail": "请先填写 provider、base_url 与 model"}
    _validate_probe_target(validated_url, provider)
    url, headers, body = _probe_request_args(
        EndpointProbe(
            slot=req.slot,
            provider=provider,
            base_url=validated_url,
            model=model,
            api_key=req.api_key,
            timeout_s=req.timeout_s,
            extra_scrub=req.extra_scrub,
        )
    )
    extra = tuple(value for value in (req.api_key, *req.extra_scrub) if value)
    started = time.monotonic()
    try:
        response = httpx.post(
            url, headers=headers, json=body, timeout=req.timeout_s, follow_redirects=False
        )
    except Exception as exc:
        latency_ms = int((time.monotonic() - started) * 1000)
        detail = scrub_secrets(str(exc) or type(exc).__name__, extra)[:PROBE_MAX_DETAIL_CHARS]
        return {"ok": False, "latency_ms": latency_ms, "detail": detail}
    latency_ms = int((time.monotonic() - started) * 1000)
    if response.status_code < 400:
        return {"ok": True, "latency_ms": latency_ms, "detail": f"HTTP {response.status_code}"}
    tail = scrub_secrets(response.text or "", extra)[:PROBE_MAX_DETAIL_CHARS]
    return {"ok": False, "latency_ms": latency_ms, "detail": f"HTTP {response.status_code}: {tail}"}
