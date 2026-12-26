import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  getSettings,
  newIdempotencyKey,
  putSettings,
  testSettings,
  type HubSettingsPatch,
  type HubSettingsView,
  type LlmSlotPatch,
  type LlmSlotView,
  type SettingsSlotName,
  type SettingsTestResult,
  type SettingsUpdatePayload,
  type WorkspaceSettingsView,
} from "../lib/api";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  LockIcon,
  RefreshIcon,
  SettingsIcon,
  XCircleIcon,
} from "./Icons";

export type SettingsPanelProps = {
  token: string;
  authRequired?: boolean;
  onTokenChange?: (nextToken: string) => void;
  onSaved?: (settings: WorkspaceSettingsView) => void;
  onClose?: () => void;
};

type SlotDraft = {
  provider: string;
  base_url: string;
  model: string;
  api_key: string;
  show_key: boolean;
  clear_api_key: boolean;
};

type HubDraft = {
  hf_mirror: string;
  modelscope_domain: string;
  hf_token: string;
  show_hf_token: boolean;
  clear_hf_token: boolean;
  modelscope_token: string;
  show_ms_token: boolean;
  clear_ms_token: boolean;
};

type SlotProbeState = {
  busy: boolean;
  result: SettingsTestResult | null;
  error: unknown;
};

type SlotMeta = {
  key: SettingsSlotName;
  title: string;
  desc: string;
  urlPlaceholder: string;
  modelPlaceholder: string;
};

const SLOT_METAS: readonly SlotMeta[] = [
  {
    key: "chat_llm",
    title: "对话规划模型（chat_llm）",
    desc: "用于需求澄清、方案推荐与对话式诊断，保存后下一轮对话立即生效。",
    urlPlaceholder: "例如：https://api.openai.com/v1",
    modelPlaceholder: "例如：gpt-4o-mini",
  },
  {
    key: "distill_teacher",
    title: "蒸馏教师模型（distill_teacher）",
    desc: "用于合成训练样本与教师蒸馏任务，与评委密钥独立存放。",
    urlPlaceholder: "例如：https://api.openai.com/v1",
    modelPlaceholder: "例如：gpt-4o",
  },
  {
    key: "eval_judge",
    title: "评测评委模型（eval_judge）",
    desc: "用于自动化打分与质量评估，不会复用蒸馏教师密钥。",
    urlPlaceholder: "例如：https://api.openai.com/v1",
    modelPlaceholder: "例如：gpt-4o-mini",
  },
];

const PROVIDER_OPTIONS: readonly { value: string; label: string }[] = [
  { value: "", label: "默认（OpenAI 兼容 / 跟随环境变量）" },
  { value: "openai", label: "OpenAI 兼容（/chat/completions）" },
  { value: "anthropic", label: "Anthropic Messages（/v1/messages）" },
];

function emptySlotDraft(view?: LlmSlotView): SlotDraft {
  return {
    provider: view?.provider ?? "",
    base_url: view?.base_url ?? "",
    model: view?.model ?? "",
    api_key: "",
    show_key: false,
    clear_api_key: false,
  };
}

function emptyHubDraft(view?: HubSettingsView): HubDraft {
  return {
    hf_mirror: view?.hf_mirror ?? "",
    modelscope_domain: view?.modelscope_domain ?? "",
    hf_token: "",
    show_hf_token: false,
    clear_hf_token: false,
    modelscope_token: "",
    show_ms_token: false,
    clear_ms_token: false,
  };
}

function normalizeUrlForCompare(value: string): string {
  const trimmed = value.trim();
  if (!trimmed) return "";
  try {
    const parsed = new URL(trimmed);
    const path = parsed.pathname.replace(/\/+$/, "");
    return `${parsed.protocol.toLowerCase()}//${parsed.host.toLowerCase()}${path}`;
  } catch {
    return trimmed.replace(/\/+$/, "");
  }
}

function isEndpointChanged(saved: LlmSlotView, draft: SlotDraft): boolean {
  const baseChanged =
    normalizeUrlForCompare(draft.base_url) !== normalizeUrlForCompare(saved.base_url);
  const provChanged =
    draft.provider.trim().toLowerCase() !== saved.provider.trim().toLowerCase();
  return baseChanged || provChanged;
}

function buildSlotPatch(saved: LlmSlotView, draft: SlotDraft): LlmSlotPatch | null {
  const patch: LlmSlotPatch = {};
  if (draft.provider.trim() !== saved.provider.trim()) patch.provider = draft.provider.trim();
  if (draft.base_url.trim() !== saved.base_url.trim()) patch.base_url = draft.base_url.trim();
  if (draft.model.trim() !== saved.model.trim()) patch.model = draft.model.trim();
  if (draft.clear_api_key) {
    patch.clear_api_key = true;
  } else if (draft.api_key.trim() !== "") {
    patch.api_key = draft.api_key.trim();
  }
  return Object.keys(patch).length > 0 ? patch : null;
}

function buildHubPatch(saved: HubSettingsView, draft: HubDraft): HubSettingsPatch | null {
  const patch: HubSettingsPatch = {};
  if (draft.hf_mirror.trim() !== saved.hf_mirror.trim()) patch.hf_mirror = draft.hf_mirror.trim();
  if (draft.modelscope_domain.trim() !== saved.modelscope_domain.trim()) {
    patch.modelscope_domain = draft.modelscope_domain.trim();
  }
  if (draft.clear_hf_token) {
    patch.clear_hf_token = true;
  } else if (draft.hf_token.trim() !== "") {
    patch.hf_token = draft.hf_token.trim();
  }
  if (draft.clear_ms_token) {
    patch.clear_modelscope_token = true;
  } else if (draft.modelscope_token.trim() !== "") {
    patch.modelscope_token = draft.modelscope_token.trim();
  }
  return Object.keys(patch).length > 0 ? patch : null;
}

function buildSettingsPayload(
  saved: WorkspaceSettingsView,
  slots: Record<SettingsSlotName, SlotDraft>,
  hub: HubDraft,
  cacheRoot: string,
  clearCacheRoot: boolean,
): SettingsUpdatePayload {
  const payload: SettingsUpdatePayload = {};
  for (const meta of SLOT_METAS) {
    const patch = buildSlotPatch(saved[meta.key], slots[meta.key]);
    if (patch) payload[meta.key] = patch;
  }
  const hubPatch = buildHubPatch(saved.hub, hub);
  if (hubPatch) payload.hub = hubPatch;
  if (clearCacheRoot) {
    payload.clear_cache_root = true;
  } else if (cacheRoot.trim() !== saved.cache_root.trim()) {
    payload.cache_root = cacheRoot.trim();
  }
  return payload;
}

type SecretFieldProps = {
  id: string;
  label: string;
  hasKey: boolean;
  preview: string;
  value: string;
  show: boolean;
  clearFlag: boolean;
  placeholder: string;
  disabled: boolean;
  onValueChange: (val: string) => void;
  onToggleShow: () => void;
  onToggleClear: (checked: boolean) => void;
};

function SecretField({
  id,
  label,
  hasKey,
  preview,
  value,
  show,
  clearFlag,
  placeholder,
  disabled,
  onValueChange,
  onToggleShow,
  onToggleClear,
}: SecretFieldProps) {
  return (
    <div className="form-field compact">
      <div className="slug-label-row">
        <label htmlFor={id}>{label}</label>
        <span className="settings-status-row">
          {hasKey ? (
            <span className="badge ok">已配置 {preview || "****"}</span>
          ) : (
            <span className="badge">未配置</span>
          )}
          {clearFlag ? (
            <span className="badge warn">保存后清除</span>
          ) : value.trim() !== "" ? (
            <span className="badge warn">保存后更新</span>
          ) : null}
        </span>
      </div>
      <div className="settings-key-row">
        <input
          id={id}
          type={show ? "text" : "password"}
          autoComplete="new-password"
          placeholder={placeholder}
          value={value}
          onChange={(event) => onValueChange(event.target.value)}
          disabled={disabled || clearFlag}
        />
        <button type="button" onClick={onToggleShow} disabled={disabled || clearFlag}>
          {show ? "隐藏" : "显示"}
        </button>
      </div>
      {hasKey ? (
        <label className="settings-checkbox-row">
          <input
            type="checkbox"
            checked={clearFlag}
            onChange={(event) => onToggleClear(event.target.checked)}
            disabled={disabled}
          />
          <span>清除已保存密钥</span>
        </label>
      ) : (
        <span className="field-hint">留空表示保持不变；输入新值将以 0600 权限原子写入。</span>
      )}
    </div>
  );
}

type SlotCardProps = {
  meta: SlotMeta;
  saved: LlmSlotView;
  draft: SlotDraft;
  probe: SlotProbeState;
  disabled: boolean;
  onChange: (next: SlotDraft) => void;
  onTest: () => void;
};

function SlotCard({ meta, saved, draft, probe, disabled, onChange, onTest }: SlotCardProps) {
  const endpointChanged = isEndpointChanged(saved, draft);
  const showUrlKeyHint =
    endpointChanged && saved.has_api_key && draft.api_key.trim() === "" && !draft.clear_api_key;
  const knownProviders = PROVIDER_OPTIONS.map((item) => item.value);
  const hasCustomProvider = saved.provider !== "" && !knownProviders.includes(saved.provider);

  return (
    <div className="settings-card">
      <div className="settings-card-head">
        <h2>{meta.title}</h2>
        <span className={saved.has_api_key ? "badge ok" : "badge"}>
          {saved.has_api_key ? "密钥已就绪" : "无已存密钥"}
        </span>
      </div>
      <p className="muted small">{meta.desc}</p>

      <div className="form-field compact">
        <label htmlFor={`settings-${meta.key}-provider`}>接口协议</label>
        <select
          id={`settings-${meta.key}-provider`}
          value={draft.provider}
          onChange={(event) => onChange({ ...draft, provider: event.target.value })}
          disabled={disabled}
        >
          {PROVIDER_OPTIONS.map((option) => (
            <option key={option.value || "default"} value={option.value}>
              {option.label}
            </option>
          ))}
          {hasCustomProvider ? <option value={saved.provider}>{saved.provider}</option> : null}
        </select>
      </div>

      <div className="form-field compact">
        <label htmlFor={`settings-${meta.key}-url`}>接口地址（base_url）</label>
        <input
          id={`settings-${meta.key}-url`}
          type="text"
          placeholder={meta.urlPlaceholder}
          value={draft.base_url}
          onChange={(event) => onChange({ ...draft, base_url: event.target.value })}
          disabled={disabled}
        />
      </div>

      <div className="form-field compact">
        <label htmlFor={`settings-${meta.key}-model`}>模型名称</label>
        <input
          id={`settings-${meta.key}-model`}
          type="text"
          placeholder={meta.modelPlaceholder}
          value={draft.model}
          onChange={(event) => onChange({ ...draft, model: event.target.value })}
          disabled={disabled}
        />
      </div>

      <SecretField
        id={`settings-${meta.key}-key`}
        label="API 密钥（留空不变）"
        hasKey={saved.has_api_key}
        preview={saved.api_key_preview}
        value={draft.api_key}
        show={draft.show_key}
        clearFlag={draft.clear_api_key}
        placeholder={saved.has_api_key ? "留空保持原密钥不变" : "请输入 API Key"}
        disabled={disabled}
        onValueChange={(val) => onChange({ ...draft, api_key: val })}
        onToggleShow={() => onChange({ ...draft, show_key: !draft.show_key })}
        onToggleClear={(checked) =>
          onChange({
            ...draft,
            clear_api_key: checked,
            api_key: checked ? "" : draft.api_key,
            show_key: checked ? false : draft.show_key,
          })
        }
      />

      {showUrlKeyHint ? (
        <div className="notice small">
          检测到接口地址或协议已变更：点击「测试连通性」时后端不会复用旧密钥，避免向新地址误传凭据；但点击「保存设置」会保留旧密钥用于新地址，除非你勾选「清除已保存密钥」或填写新密钥。
        </div>
      ) : null}

      <div className="settings-actions">
        <button type="button" onClick={onTest} disabled={disabled || probe.busy}>
          {probe.busy ? "正在探测…" : "测试连通性"}
        </button>
      </div>

      {probe.result ? (
        <div className={`settings-probe-result ${probe.result.ok ? "ok" : "bad"}`}>
          {probe.result.ok ? <CheckCircleIcon size={14} /> : <XCircleIcon size={14} />}{" "}
          <strong>{probe.result.ok ? "连通正常" : "探测失败"}</strong>（{probe.result.latency_ms} ms）
          {probe.result.detail ? `：${probe.result.detail}` : ""}
        </div>
      ) : null}
      {probe.error !== null ? <FriendlyErrorBanner error={probe.error} /> : null}
    </div>
  );
}

type HubCacheCardProps = {
  saved: WorkspaceSettingsView;
  hub: HubDraft;
  cacheRoot: string;
  clearCacheRoot: boolean;
  disabled: boolean;
  onHubChange: (next: HubDraft) => void;
  onCacheRootChange: (val: string) => void;
  onClearCacheRootChange: (checked: boolean) => void;
};

function HubCacheCard({
  saved,
  hub,
  cacheRoot,
  clearCacheRoot,
  disabled,
  onHubChange,
  onCacheRootChange,
  onClearCacheRootChange,
}: HubCacheCardProps) {
  return (
    <div className="settings-card">
      <div className="settings-card-head">
        <h2>模型源镜像、令牌与缓存目录</h2>
      </div>
      <div className="form-grid-2">
        <div className="form-field compact">
          <label htmlFor="settings-hf-mirror">HuggingFace 镜像地址</label>
          <input
            id="settings-hf-mirror"
            type="text"
            placeholder="例如：https://hf-mirror.com"
            value={hub.hf_mirror}
            onChange={(event) => onHubChange({ ...hub, hf_mirror: event.target.value })}
            disabled={disabled}
          />
        </div>
        <div className="form-field compact">
          <label htmlFor="settings-ms-domain">ModelScope 域名 / 地址</label>
          <input
            id="settings-ms-domain"
            type="text"
            placeholder="例如：www.modelscope.cn"
            value={hub.modelscope_domain}
            onChange={(event) => onHubChange({ ...hub, modelscope_domain: event.target.value })}
            disabled={disabled}
          />
        </div>
      </div>

      <div className="form-grid-2">
        <SecretField
          id="settings-hf-token"
          label="HuggingFace Token（HF_TOKEN）"
          hasKey={saved.hub.has_hf_token}
          preview={saved.hub.hf_token_preview}
          value={hub.hf_token}
          show={hub.show_hf_token}
          clearFlag={hub.clear_hf_token}
          placeholder={saved.hub.has_hf_token ? "留空保持原 Token 不变" : "可选：私有模型拉取令牌"}
          disabled={disabled}
          onValueChange={(val) => onHubChange({ ...hub, hf_token: val })}
          onToggleShow={() => onHubChange({ ...hub, show_hf_token: !hub.show_hf_token })}
          onToggleClear={(checked) =>
            onHubChange({
              ...hub,
              clear_hf_token: checked,
              hf_token: checked ? "" : hub.hf_token,
              show_hf_token: checked ? false : hub.show_hf_token,
            })
          }
        />
        <SecretField
          id="settings-ms-token"
          label="ModelScope Token"
          hasKey={saved.hub.has_modelscope_token}
          preview={saved.hub.modelscope_token_preview}
          value={hub.modelscope_token}
          show={hub.show_ms_token}
          clearFlag={hub.clear_ms_token}
          placeholder={
            saved.hub.has_modelscope_token ? "留空保持原 Token 不变" : "可选：ModelScope 访问令牌"
          }
          disabled={disabled}
          onValueChange={(val) => onHubChange({ ...hub, modelscope_token: val })}
          onToggleShow={() => onHubChange({ ...hub, show_ms_token: !hub.show_ms_token })}
          onToggleClear={(checked) =>
            onHubChange({
              ...hub,
              clear_ms_token: checked,
              modelscope_token: checked ? "" : hub.modelscope_token,
              show_ms_token: checked ? false : hub.show_ms_token,
            })
          }
        />
      </div>

      <div className="form-field compact">
        <label htmlFor="settings-cache-root">模型缓存目录（cache_root）</label>
        <input
          id="settings-cache-root"
          type="text"
          placeholder={
            clearCacheRoot ? "保存后将恢复默认工作区 cache/" : "留空默认使用工作区 cache/"
          }
          value={clearCacheRoot ? "" : cacheRoot}
          onChange={(event) => onCacheRootChange(event.target.value)}
          disabled={disabled || clearCacheRoot}
        />
        {saved.cache_root ? (
          <label className="settings-checkbox-row">
            <input
              type="checkbox"
              checked={clearCacheRoot}
              onChange={(event) => onClearCacheRootChange(event.target.checked)}
              disabled={disabled}
            />
            <span>恢复默认缓存目录</span>
          </label>
        ) : null}
        <div className="settings-readonly-box">
          <span className="field-hint">当前生效缓存路径（已脱敏）：</span>
          <code className="cli">{saved.effective_cache_root || "cache/"}</code>
        </div>
      </div>
    </div>
  );
}

type ControlPlaneTokenCardProps = {
  token: string;
  authRequired: boolean;
  onTokenChange?: (nextToken: string) => void;
};

function ControlPlaneTokenCard({ token, authRequired, onTokenChange }: ControlPlaneTokenCardProps) {
  const [draft, setDraft] = useState(token);
  const [show, setShow] = useState(false);
  const [note, setNote] = useState<string | null>(null);

  useEffect(() => {
    setDraft(token);
  }, [token]);

  return (
    <div className="settings-card settings-card-security">
      <div className="settings-card-head">
        <h2>
          <LockIcon size={15} /> 控制台访问令牌（高级）
        </h2>
        <span className={authRequired ? "badge warn" : "badge"}>
          {authRequired ? "服务已启用鉴权" : "本地默认免鉴权"}
        </span>
      </div>
      <p className="muted small">
        此令牌仅用于验证浏览器与 <code className="mono">ftflow web</code>{" "}
        控制面接口的访问权限，与上方大模型 API Key、HuggingFace / ModelScope Token
        完全独立，也不会写入工作区 <code className="mono">secrets.json</code>。
      </p>
      <div className="form-field compact">
        <label htmlFor="settings-control-token">当前会话访问令牌</label>
        <div className="settings-key-row">
          <input
            id="settings-control-token"
            type={show ? "text" : "password"}
            autoComplete="off"
            placeholder="仅在启动服务时配置了鉴权令牌的情况下填写"
            value={draft}
            onChange={(event) => {
              setDraft(event.target.value);
              setNote(null);
            }}
          />
          <button type="button" onClick={() => setShow((prev) => !prev)}>
            {show ? "隐藏" : "显示"}
          </button>
        </div>
      </div>
      <div className="settings-actions">
        <button
          type="button"
          onClick={() => {
            onTokenChange?.(draft.trim());
            setNote("已更新当前会话的控制面访问令牌。");
          }}
        >
          应用令牌
        </button>
        <button
          type="button"
          onClick={() => {
            setDraft("");
            setShow(false);
            onTokenChange?.("");
            setNote("已清空当前会话的控制面访问令牌。");
          }}
        >
          清空
        </button>
        {note ? <span className="field-hint">{note}</span> : null}
      </div>
    </div>
  );
}

/** 工作区设置中心：脱敏读取、三态密钥编辑、连通性探测与独立控制面令牌卡片。 */
export function SettingsPanel({
  token,
  authRequired = false,
  onTokenChange,
  onSaved,
  onClose,
}: SettingsPanelProps) {
  const [saved, setSaved] = useState<WorkspaceSettingsView | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [loadError, setLoadError] = useState<unknown>(null);
  const [saveError, setSaveError] = useState<unknown>(null);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);

  const [slots, setSlots] = useState<Record<SettingsSlotName, SlotDraft>>({
    chat_llm: emptySlotDraft(),
    distill_teacher: emptySlotDraft(),
    eval_judge: emptySlotDraft(),
  });
  const [hub, setHub] = useState<HubDraft>(emptyHubDraft());
  const [cacheRoot, setCacheRoot] = useState("");
  const [clearCacheRoot, setClearCacheRoot] = useState(false);
  const [probes, setProbes] = useState<Record<SettingsSlotName, SlotProbeState>>({
    chat_llm: { busy: false, result: null, error: null },
    distill_teacher: { busy: false, result: null, error: null },
    eval_judge: { busy: false, result: null, error: null },
  });
  const saveKeyRef = useRef<{ signature: string; key: string } | null>(null);
  const mountedRef = useRef(true);
  const loadEpochRef = useRef(0);
  const probeEpochRef = useRef<Record<SettingsSlotName, number>>({
    chat_llm: 0,
    distill_teacher: 0,
    eval_judge: 0,
  });

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      loadEpochRef.current += 1;
      probeEpochRef.current.chat_llm += 1;
      probeEpochRef.current.distill_teacher += 1;
      probeEpochRef.current.eval_judge += 1;
    };
  }, []);

  const hydrateFromView = useCallback((view: WorkspaceSettingsView) => {
    setSaved(view);
    setSlots({
      chat_llm: emptySlotDraft(view.chat_llm),
      distill_teacher: emptySlotDraft(view.distill_teacher),
      eval_judge: emptySlotDraft(view.eval_judge),
    });
    setHub(emptyHubDraft(view.hub));
    setCacheRoot(view.cache_root);
    setClearCacheRoot(false);
  }, []);

  const loadSettings = useCallback(async () => {
    const epoch = loadEpochRef.current + 1;
    loadEpochRef.current = epoch;
    setLoading(true);
    setLoadError(null);
    try {
      const view = await getSettings(token);
      if (!mountedRef.current || loadEpochRef.current !== epoch) return;
      hydrateFromView(view);
    } catch (caught) {
      if (!mountedRef.current || loadEpochRef.current !== epoch) return;
      setLoadError(caught);
    } finally {
      if (mountedRef.current && loadEpochRef.current === epoch) {
        setLoading(false);
      }
    }
  }, [token, hydrateFromView]);

  useEffect(() => {
    void loadSettings();
  }, [loadSettings]);

  async function handleSave(event: FormEvent): Promise<void> {
    event.preventDefault();
    if (!saved) return;
    const payload = buildSettingsPayload(saved, slots, hub, cacheRoot, clearCacheRoot);
    if (Object.keys(payload).length === 0) {
      setSaveMessage("当前没有需要保存的更改。");
      return;
    }
    const signature = JSON.stringify(payload);
    if (!saveKeyRef.current || saveKeyRef.current.signature !== signature) {
      saveKeyRef.current = { signature, key: newIdempotencyKey() };
    }
    setSaving(true);
    setSaveError(null);
    setSaveMessage(null);
    try {
      const updated = await putSettings(token, payload, saveKeyRef.current.key);
      if (!mountedRef.current) return;
      saveKeyRef.current = null;
      hydrateFromView(updated);
      setSaveMessage("设置已保存，密钥已按 0600 权限原子更新，界面已清空明文输入。");
      onSaved?.(updated);
    } catch (caught) {
      if (!mountedRef.current) return;
      setSaveError(caught);
    } finally {
      if (mountedRef.current) {
        setSaving(false);
      }
    }
  }

  async function handleTestSlot(slotName: SettingsSlotName): Promise<void> {
    if (!saved) return;
    const overrides = buildSlotPatch(saved[slotName], slots[slotName]);
    const epoch = probeEpochRef.current[slotName] + 1;
    probeEpochRef.current[slotName] = epoch;
    setProbes((prev) => ({ ...prev, [slotName]: { busy: true, result: null, error: null } }));
    try {
      const result = await testSettings(token, {
        slot: slotName,
        ...(overrides ? { overrides } : {}),
      });
      if (!mountedRef.current || probeEpochRef.current[slotName] !== epoch) return;
      setProbes((prev) => ({ ...prev, [slotName]: { busy: false, result, error: null } }));
    } catch (caught) {
      if (!mountedRef.current || probeEpochRef.current[slotName] !== epoch) return;
      setProbes((prev) => ({ ...prev, [slotName]: { busy: false, result: null, error: caught } }));
    }
  }

  const pendingPayload = saved
    ? buildSettingsPayload(saved, slots, hub, cacheRoot, clearCacheRoot)
    : {};
  const hasChanges = Object.keys(pendingPayload).length > 0;

  return (
    <div className="settings-view">
      <div className="view-head">
        <div>
          <h1>
            <SettingsIcon size={18} /> 设置中心
          </h1>
          <p>
            管理对话、蒸馏与评测模型槽位、镜像源及缓存目录；所有密钥默认掩码隐藏，永不回显原文。
          </p>
        </div>
        <div className="row-actions">
          <button
            type="button"
            className="icon-btn"
            onClick={() => void loadSettings()}
            disabled={loading || saving}
          >
            <RefreshIcon size={14} /> 刷新
          </button>
          {onClose ? (
            <button type="button" onClick={onClose} disabled={saving}>
              返回
            </button>
          ) : null}
        </div>
      </div>

      {saved?.secrets_mode_warning ? (
        <div className="notice">
          <AlertTriangleIcon size={15} /> {saved.secrets_mode_warning}
        </div>
      ) : null}
      {loadError !== null ? <FriendlyErrorBanner error={loadError} /> : null}
      {saveError !== null ? <FriendlyErrorBanner error={saveError} /> : null}
      {saveMessage ? <div className="doctor-ok-banner small">{saveMessage}</div> : null}

      {loading && !saved ? (
        <div className="empty">正在读取脱敏设置视图…</div>
      ) : saved ? (
        <form className="settings-view" onSubmit={(event) => void handleSave(event)}>
          <div className="settings-grid">
            {SLOT_METAS.map((meta) => (
              <SlotCard
                key={meta.key}
                meta={meta}
                saved={saved[meta.key]}
                draft={slots[meta.key]}
                probe={probes[meta.key]}
                disabled={saving}
                onChange={(next) => {
                  setSaveMessage(null);
                  setSlots((prev) => ({ ...prev, [meta.key]: next }));
                }}
                onTest={() => void handleTestSlot(meta.key)}
              />
            ))}
          </div>

          <HubCacheCard
            saved={saved}
            hub={hub}
            cacheRoot={cacheRoot}
            clearCacheRoot={clearCacheRoot}
            disabled={saving}
            onHubChange={(next) => {
              setSaveMessage(null);
              setHub(next);
            }}
            onCacheRootChange={(val) => {
              setSaveMessage(null);
              setCacheRoot(val);
            }}
            onClearCacheRootChange={(checked) => {
              setSaveMessage(null);
              setClearCacheRoot(checked);
            }}
          />

          <div className="settings-save-bar">
            <span className="muted small">
              {hasChanges
                ? "有未保存更改：留空的密钥字段将保持不变，勾选清除的字段会在保存后删除。"
                : "当前与工作区配置一致。"}
            </span>
            <button type="submit" className="primary-btn" disabled={saving || !hasChanges}>
              {saving ? "正在安全保存…" : "保存设置"}
            </button>
          </div>
        </form>
      ) : null}

      <ControlPlaneTokenCard
        token={token}
        authRequired={authRequired}
        onTokenChange={onTokenChange}
      />
    </div>
  );
}
