import { useEffect, useRef, useState } from "react";
import type { Dispatch, FormEvent, MutableRefObject, SetStateAction } from "react";
import {
  ApiError,
  addTarget,
  bootstrapTargetKey,
  deployTarget,
  fetchTargetRuntimePlan,
  fetchTargetStatus,
  fetchTargetsOverview,
  parseTargetSshCommand,
  removeTarget,
  testTarget,
  type DeployResult,
  type RuntimePlanResponse,
  type Target,
  type TargetProbe,
  type TargetStatus,
  type TargetsOverview,
} from "../lib/api";
import {
  classifyTargetFailure,
  isPasswordBootstrapAllowed,
  planBadgeTone,
  shouldShowBootstrapNotice,
  shouldShowDriftBanner,
} from "../lib/domain_ui";
import {
  formatCudaWheelSummary,
  formatExecutionModeBadge,
  formatPlanReasons,
  formatTargetHardwareSummary,
} from "../lib/format";
import { looksLikeSshCommand, validateAlias, validatePort } from "../lib/validation";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  InfoIcon,
  LockIcon,
  RefreshIcon,
  ServerIcon,
  TrashIcon,
  XCircleIcon,
} from "./Icons";

export type TargetsPanelProps = {
  token: string;
  onTargetsChanged: () => void | Promise<void>;
  onAuthError?: (error: unknown) => void;
};

type TargetFormState = {
  alias: string;
  host: string;
  user: string;
  port: string;
  key: string;
};

type FailureSource = "test" | "bootstrap" | "status" | "deploy" | "runtime-plan";

type HostKeyAlertState = {
  alias: string;
  kind: "host_key_unconfirmed" | "host_key_mismatch";
  detail: string;
  hint: string | null;
  source: FailureSource;
};

type DeployConfirmState = {
  alias: string;
  runningJobs: number | null;
  detail: string;
  hint: string | null;
};

type BannerState = {
  kind: "ok" | "error" | "info";
  text: string;
};

type AuthMode = "password" | "key";

type BootstrapState = {
  alias: string | null;
  authMode: AuthMode;
  password: string;
  showPassword: boolean;
  acceptNewChecked: boolean;
};

type CoreState = {
  overview: TargetsOverview;
  loading: boolean;
  busy: string | null;
  banner: BannerState | null;
  probe: TargetProbe | null;
  statusByAlias: Record<string, TargetStatus>;
  selectedStatusAlias: string | null;
  setOverview: Dispatch<SetStateAction<TargetsOverview>>;
  setLoading: Dispatch<SetStateAction<boolean>>;
  setBusy: Dispatch<SetStateAction<string | null>>;
  setBanner: Dispatch<SetStateAction<BannerState | null>>;
  setProbe: Dispatch<SetStateAction<TargetProbe | null>>;
  setStatusByAlias: Dispatch<SetStateAction<Record<string, TargetStatus>>>;
  setSelectedStatusAlias: Dispatch<SetStateAction<string | null>>;
};

type WizardState = {
  sshInput: string;
  form: TargetFormState;
  showAdvancedKey: boolean;
  hostKeyAlert: HostKeyAlertState | null;
  deployConfirm: DeployConfirmState | null;
  confirmRemoveAlias: string | null;
  confirmedAliases: Record<string, boolean>;
  bootstrap: BootstrapState;
  setSshInput: Dispatch<SetStateAction<string>>;
  setForm: Dispatch<SetStateAction<TargetFormState>>;
  setShowAdvancedKey: Dispatch<SetStateAction<boolean>>;
  setHostKeyAlert: Dispatch<SetStateAction<HostKeyAlertState | null>>;
  setDeployConfirm: Dispatch<SetStateAction<DeployConfirmState | null>>;
  setConfirmRemoveAlias: Dispatch<SetStateAction<string | null>>;
  setConfirmedAliases: Dispatch<SetStateAction<Record<string, boolean>>>;
  setBootstrap: Dispatch<SetStateAction<BootstrapState>>;
};

type RuntimePlanState = {
  runtimePlanByAlias: Record<string, RuntimePlanResponse>;
  runtimePlanErrorByAlias: Record<string, string>;
  runtimePlanBusyByAlias: Record<string, boolean>;
  selectedRuntimeAlias: string | null;
  tokenGenRef: MutableRefObject<number>;
  nextReqIdRef: { current: number };
  activeReqRef: { current: Record<string, number> };
  setRuntimePlanByAlias: Dispatch<SetStateAction<Record<string, RuntimePlanResponse>>>;
  setRuntimePlanErrorByAlias: Dispatch<SetStateAction<Record<string, string>>>;
  setRuntimePlanBusyByAlias: Dispatch<SetStateAction<Record<string, boolean>>>;
  setSelectedRuntimeAlias: Dispatch<SetStateAction<string | null>>;
};

type ActionCtx = {
  token: string;
  onTargetsChanged: () => void | Promise<void>;
  onAuthError?: (error: unknown) => void;
  core: CoreState;
  wizard: WizardState;
  runtimePlan: RuntimePlanState;
};

const EMPTY_OVERVIEW: TargetsOverview = { targets: [], count: 0, localBuild: null };

function emptyTargetForm(): TargetFormState {
  return { alias: "", host: "", user: "root", port: "22", key: "" };
}

function emptyBootstrap(alias: string | null = null): BootstrapState {
  return {
    alias,
    authMode: "password",
    password: "",
    showPassword: false,
    acceptNewChecked: false,
  };
}

function suggestAliasFromHost(host: string): string {
  const firstLabel = host.trim().split(".")[0] ?? "";
  const cleaned = firstLabel.replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[._-]+/, "");
  const candidate = cleaned.slice(0, 32);
  return validateAlias(candidate) ?? "gpu-node";
}

function omitAliasKey<T>(map: Record<string, T>, alias: string): Record<string, T> {
  if (!Object.prototype.hasOwnProperty.call(map, alias)) return map;
  const next = { ...map };
  delete next[alias];
  return next;
}

function buildAddPayload(
  form: TargetFormState,
): { alias: string; host: string; user: string; port: number; key?: string } | { error: string } {
  const alias = validateAlias(form.alias);
  if (!alias) return { error: "别名仅支持字母或数字开头，长度 1-32，可含 ._-。" };
  const host = form.host.trim();
  if (!host) return { error: "请填写主机地址或 IP。" };
  const user = form.user.trim();
  if (!user) return { error: "请填写 SSH 用户名。" };
  const port = validatePort(form.port);
  if (port === null) return { error: "端口必须是 1 到 65535 之间的整数。" };
  const trimmedKey = form.key.trim();
  return trimmedKey ? { alias, host, user, port, key: trimmedKey } : { alias, host, user, port };
}

function formatDeployMessage(alias: string, result: DeployResult): string {
  const extras = [
    result.pid ? `pid=${result.pid}` : "",
    result.port ? `port=${result.port}` : "",
    result.unit ? `unit=${result.unit}` : "",
  ].filter(Boolean);
  const suffix = extras.length > 0 ? ` · ${extras.join(" · ")}` : "";
  return `${alias}：${result.status}（${result.action}）${suffix}`;
}

function formatStatusLine(status: TargetStatus): string {
  if (status.running) {
    return `运行中 · pid=${status.pid} · port=${status.port} · v${status.version ?? "?"}`;
  }
  return status.installed ? "已安装但未运行" : "尚未安装 agent";
}

function handleTargetError(
  ctx: ActionCtx,
  caught: unknown,
  alias: string | null,
  source: FailureSource | null,
): void {
  if (caught instanceof ApiError && caught.status === 401) {
    ctx.onAuthError?.(caught);
  }
  const classified = classifyTargetFailure(caught);
  if (alias && source && classified.kind === "host_key_unconfirmed") {
    ctx.wizard.setHostKeyAlert({
      alias,
      kind: "host_key_unconfirmed",
      detail: classified.detail,
      hint: classified.hint,
      source,
    });
    ctx.core.setBanner(null);
    return;
  }
  if (alias && source && classified.kind === "host_key_mismatch") {
    ctx.wizard.setHostKeyAlert({
      alias,
      kind: "host_key_mismatch",
      detail: classified.detail,
      hint: classified.hint,
      source,
    });
    ctx.core.setBanner(null);
    return;
  }
  if (alias && source === "deploy" && classified.kind === "running_jobs_confirm") {
    const knownJobs = ctx.core.statusByAlias[alias]?.runningJobs ?? null;
    ctx.wizard.setDeployConfirm({
      alias,
      runningJobs: classified.runningJobs ?? (knownJobs && knownJobs > 0 ? knownJobs : null),
      detail: classified.detail,
      hint: classified.hint,
    });
    ctx.core.setBanner(null);
    return;
  }
  const text = classified.hint ? `${classified.detail}（${classified.hint}）` : classified.detail;
  ctx.core.setBanner({ kind: "error", text });
}

async function runLoadOverview(ctx: ActionCtx, silent = false): Promise<boolean> {
  if (!silent) ctx.core.setLoading(true);
  try {
    const overview = await fetchTargetsOverview(ctx.token);
    ctx.core.setOverview(overview);
    return true;
  } catch (caught) {
    handleTargetError(ctx, caught, null, null);
    return false;
  } finally {
    if (!silent) ctx.core.setLoading(false);
  }
}

async function runParseSsh(ctx: ActionCtx, rawOverride?: string): Promise<void> {
  const command = (rawOverride ?? ctx.wizard.sshInput).trim();
  if (!command) {
    ctx.core.setBanner({ kind: "error", text: "请先粘贴完整的 SSH 连接命令。" });
    return;
  }
  ctx.core.setBusy("parse");
  ctx.core.setBanner(null);
  try {
    const parsed = await parseTargetSshCommand(ctx.token, command);
    ctx.wizard.setForm((prev) => ({
      alias: prev.alias.trim() ? prev.alias : suggestAliasFromHost(parsed.host),
      host: parsed.host,
      user: parsed.user || prev.user || "root",
      port: String(parsed.port),
      key: parsed.key ?? prev.key,
    }));
    if (parsed.key) ctx.wizard.setShowAdvancedKey(true);
    ctx.core.setBanner({ kind: "ok", text: "已解析 SSH 参数，请核对别名后点击登记云卡。" });
  } catch (caught) {
    handleTargetError(ctx, caught, null, null);
  } finally {
    ctx.core.setBusy(null);
  }
}

async function runAddTarget(ctx: ActionCtx): Promise<void> {
  const payload = buildAddPayload(ctx.wizard.form);
  if ("error" in payload) {
    ctx.core.setBanner({ kind: "error", text: payload.error });
    return;
  }
  ctx.core.setBusy("add");
  ctx.core.setBanner(null);
  ctx.wizard.setHostKeyAlert(null);
  try {
    const added = await addTarget(ctx.token, payload);
    ctx.wizard.setForm(emptyTargetForm());
    ctx.wizard.setSshInput("");
    if (!added.hasKey) {
      ctx.wizard.setBootstrap(emptyBootstrap(added.alias));
    }
    const refreshed = await runLoadOverview(ctx, true);
    await ctx.onTargetsChanged();
    if (refreshed) {
      ctx.core.setBanner({
        kind: "ok",
        text: added.hasKey
          ? `已登记 ${added.alias}，可点击测试确认连通与硬件。`
          : `已登记 ${added.alias}，下一步可填写一次性密码完成免密引导。`,
      });
    }
  } catch (caught) {
    handleTargetError(ctx, caught, payload.alias, null);
  } finally {
    ctx.core.setBusy(null);
  }
}

async function runProbeRuntimePlan(ctx: ActionCtx, alias: string): Promise<void> {
  const reqId = ctx.runtimePlan.nextReqIdRef.current + 1;
  ctx.runtimePlan.nextReqIdRef.current = reqId;
  ctx.runtimePlan.activeReqRef.current[alias] = reqId;
  ctx.runtimePlan.setRuntimePlanBusyByAlias((prev) => ({ ...prev, [alias]: true }));
  ctx.runtimePlan.setRuntimePlanErrorByAlias((prev) => omitAliasKey(prev, alias));
  try {
    const response = await fetchTargetRuntimePlan(ctx.token, alias);
    if (ctx.runtimePlan.activeReqRef.current[alias] !== reqId) return;
    ctx.runtimePlan.setRuntimePlanByAlias((prev) => ({ ...prev, [alias]: response }));
  } catch (caught) {
    if (ctx.runtimePlan.activeReqRef.current[alias] !== reqId) return;
    if (caught instanceof ApiError && caught.status === 401) {
      ctx.onAuthError?.(caught);
      return;
    }
    const classified = classifyTargetFailure(caught);
    if (classified.kind === "host_key_mismatch") {
      ctx.runtimePlan.setRuntimePlanByAlias((prev) => omitAliasKey(prev, alias));
      ctx.runtimePlan.setRuntimePlanErrorByAlias((prev) => omitAliasKey(prev, alias));
      handleTargetError(ctx, caught, alias, "runtime-plan");
      return;
    }
    if (classified.kind === "host_key_unconfirmed") {
      handleTargetError(ctx, caught, alias, "runtime-plan");
      return;
    }
    const text = classified.hint ? `${classified.detail}（${classified.hint}）` : classified.detail;
    ctx.runtimePlan.setRuntimePlanErrorByAlias((prev) => ({ ...prev, [alias]: text }));
  } finally {
    if (ctx.runtimePlan.activeReqRef.current[alias] === reqId) {
      delete ctx.runtimePlan.activeReqRef.current[alias];
      ctx.runtimePlan.setRuntimePlanBusyByAlias((prev) => omitAliasKey(prev, alias));
    }
  }
}

async function runTestTarget(ctx: ActionCtx, alias: string, acceptNew: boolean): Promise<void> {
  const tokenGen = ctx.runtimePlan.tokenGenRef.current;
  ctx.core.setBusy(`test:${alias}`);
  ctx.core.setBanner(null);
  ctx.wizard.setHostKeyAlert(null);
  try {
    const probe = await testTarget(ctx.token, alias, acceptNew);
    if (ctx.runtimePlan.tokenGenRef.current !== tokenGen) return;
    ctx.core.setProbe(probe);
    ctx.runtimePlan.setSelectedRuntimeAlias(alias);
    if (acceptNew) {
      ctx.wizard.setConfirmedAliases((prev) => ({ ...prev, [alias]: true }));
    }
    const refreshed = await runLoadOverview(ctx, true);
    await ctx.onTargetsChanged();
    if (ctx.runtimePlan.tokenGenRef.current !== tokenGen) return;
    if (refreshed) {
      ctx.core.setBanner({ kind: "ok", text: `${alias} 探测完成，硬件与容器状态已刷新。` });
    }
    void runProbeRuntimePlan(ctx, alias);
  } catch (caught) {
    if (ctx.runtimePlan.tokenGenRef.current !== tokenGen) return;
    handleTargetError(ctx, caught, alias, "test");
  } finally {
    if (ctx.runtimePlan.tokenGenRef.current === tokenGen) {
      ctx.core.setBusy(null);
    }
  }
}

async function runCheckStatus(ctx: ActionCtx, alias: string): Promise<void> {
  ctx.core.setBusy(`status:${alias}`);
  ctx.core.setBanner(null);
  ctx.wizard.setHostKeyAlert(null);
  try {
    const status = await fetchTargetStatus(ctx.token, alias);
    ctx.core.setStatusByAlias((prev) => ({ ...prev, [alias]: status }));
    ctx.core.setSelectedStatusAlias(alias);
    ctx.core.setBanner({ kind: "info", text: `${alias}：${formatStatusLine(status)}` });
  } catch (caught) {
    handleTargetError(ctx, caught, alias, "status");
  } finally {
    ctx.core.setBusy(null);
  }
}

async function runDeployTarget(
  ctx: ActionCtx,
  alias: string,
  confirmRunning: boolean,
): Promise<void> {
  const cachedRunning = ctx.core.statusByAlias[alias]?.runningJobs ?? 0;
  if (!confirmRunning && cachedRunning > 0) {
    ctx.wizard.setDeployConfirm({
      alias,
      runningJobs: cachedRunning,
      detail: `当前检测到 ${cachedRunning} 个运行中任务，升级前请确认。`,
      hint: "升级仅重启 agent 控制进程，已启动的训练子进程会继续运行。",
    });
    return;
  }
  ctx.core.setBusy(`deploy:${alias}`);
  ctx.core.setBanner(null);
  ctx.wizard.setHostKeyAlert(null);
  ctx.wizard.setDeployConfirm(null);
  try {
    const result = await deployTarget(ctx.token, alias, {
      python: null,
      unit: "auto",
      force: false,
      confirmWithRunningJobs: confirmRunning,
    });
    const refreshed = await runLoadOverview(ctx, true);
    await ctx.onTargetsChanged();
    if (refreshed) {
      ctx.core.setBanner({ kind: "ok", text: formatDeployMessage(alias, result) });
    }
  } catch (caught) {
    handleTargetError(ctx, caught, alias, "deploy");
  } finally {
    ctx.core.setBusy(null);
  }
}

async function runRemoveTarget(ctx: ActionCtx, alias: string): Promise<void> {
  ctx.core.setBusy(`remove:${alias}`);
  ctx.core.setBanner(null);
  try {
    await removeTarget(ctx.token, alias);
    delete ctx.runtimePlan.activeReqRef.current[alias];
    ctx.wizard.setConfirmRemoveAlias(null);
    ctx.wizard.setConfirmedAliases((prev) => omitAliasKey(prev, alias));
    ctx.core.setStatusByAlias((prev) => omitAliasKey(prev, alias));
    ctx.runtimePlan.setRuntimePlanByAlias((prev) => omitAliasKey(prev, alias));
    ctx.runtimePlan.setRuntimePlanErrorByAlias((prev) => omitAliasKey(prev, alias));
    ctx.runtimePlan.setRuntimePlanBusyByAlias((prev) => omitAliasKey(prev, alias));
    ctx.wizard.setHostKeyAlert((prev) => (prev?.alias === alias ? null : prev));
    ctx.wizard.setDeployConfirm((prev) => (prev?.alias === alias ? null : prev));
    if (ctx.wizard.bootstrap.alias === alias) {
      ctx.wizard.setBootstrap(emptyBootstrap(null));
    }
    if (ctx.core.selectedStatusAlias === alias) ctx.core.setSelectedStatusAlias(null);
    if (ctx.core.probe?.alias === alias) ctx.core.setProbe(null);
    ctx.runtimePlan.setSelectedRuntimeAlias((prev) => (prev === alias ? null : prev));
    const refreshed = await runLoadOverview(ctx, true);
    await ctx.onTargetsChanged();
    if (refreshed) {
      ctx.core.setBanner({ kind: "info", text: `已移除 ${alias}（远端 agent 不会被自动停止）。` });
    }
  } catch (caught) {
    handleTargetError(ctx, caught, alias, null);
  } finally {
    ctx.core.setBusy(null);
  }
}

async function runBootstrapKey(ctx: ActionCtx, target: Target): Promise<void> {
  const { password, acceptNewChecked } = ctx.wizard.bootstrap;
  const fingerprintConfirmed = Boolean(ctx.wizard.confirmedAliases[target.alias]);
  const allowed = isPasswordBootstrapAllowed({
    hasKey: Boolean(target.hasKey),
    fingerprintConfirmed,
    acceptNewChecked,
  });
  if (!allowed || !password) {
    ctx.wizard.setBootstrap((prev) => ({ ...prev, password: "", showPassword: false }));
    ctx.core.setBanner({ kind: "error", text: "请先确认主机指纹并输入一次性 SSH 密码。" });
    return;
  }
  ctx.core.setBusy(`bootstrap:${target.alias}`);
  ctx.core.setBanner(null);
  ctx.wizard.setHostKeyAlert(null);
  try {
    const result = await bootstrapTargetKey(ctx.token, target.alias, {
      password,
      accept_new_host_key: fingerprintConfirmed || acceptNewChecked,
    });
    ctx.wizard.setConfirmedAliases((prev) => ({ ...prev, [target.alias]: true }));
    ctx.wizard.setBootstrap(emptyBootstrap(null));
    const refreshed = await runLoadOverview(ctx, true);
    await ctx.onTargetsChanged();
    if (refreshed) {
      const fpText = result.fingerprint ? `（指纹已钉住：${result.fingerprint}）` : "";
      ctx.core.setBanner({ kind: "ok", text: `${target.alias} 已完成免密公钥引导${fpText}。` });
    }
  } catch (caught) {
    handleTargetError(ctx, caught, target.alias, "bootstrap");
  } finally {
    ctx.wizard.setBootstrap((prev) => ({ ...prev, password: "", showPassword: false }));
    ctx.core.setBusy(null);
  }
}

function runConfirmHostKey(ctx: ActionCtx, alert: HostKeyAlertState): void {
  if (alert.source === "bootstrap") {
    ctx.wizard.setConfirmedAliases((prev) => ({ ...prev, [alert.alias]: true }));
    ctx.wizard.setHostKeyAlert(null);
    ctx.wizard.setBootstrap((prev) => ({
      ...prev,
      alias: alert.alias,
      acceptNewChecked: true,
      password: "",
      showPassword: false,
    }));
    ctx.core.setBanner({
      kind: "info",
      text: `已标记信任 ${alert.alias} 的首次指纹，请重新输入一次性密码并提交引导。`,
    });
    return;
  }
  // alert.source === "runtime-plan" 也走此处：runTestTarget(acceptNew=true) 钉住主机指纹后会无条件重探 runProbeRuntimePlan。
  void runTestTarget(ctx, alert.alias, true);
}

function useTargetsCoreState(): CoreState {
  const [overview, setOverview] = useState<TargetsOverview>(EMPTY_OVERVIEW);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [banner, setBanner] = useState<BannerState | null>(null);
  const [probe, setProbe] = useState<TargetProbe | null>(null);
  const [statusByAlias, setStatusByAlias] = useState<Record<string, TargetStatus>>({});
  const [selectedStatusAlias, setSelectedStatusAlias] = useState<string | null>(null);
  return {
    overview,
    loading,
    busy,
    banner,
    probe,
    statusByAlias,
    selectedStatusAlias,
    setOverview,
    setLoading,
    setBusy,
    setBanner,
    setProbe,
    setStatusByAlias,
    setSelectedStatusAlias,
  };
}

function useTargetsWizardState(): WizardState {
  const [sshInput, setSshInput] = useState("");
  const [form, setForm] = useState<TargetFormState>(emptyTargetForm);
  const [showAdvancedKey, setShowAdvancedKey] = useState(false);
  const [hostKeyAlert, setHostKeyAlert] = useState<HostKeyAlertState | null>(null);
  const [deployConfirm, setDeployConfirm] = useState<DeployConfirmState | null>(null);
  const [confirmRemoveAlias, setConfirmRemoveAlias] = useState<string | null>(null);
  const [confirmedAliases, setConfirmedAliases] = useState<Record<string, boolean>>({});
  const [bootstrap, setBootstrap] = useState<BootstrapState>(emptyBootstrap);
  return {
    sshInput,
    form,
    showAdvancedKey,
    hostKeyAlert,
    deployConfirm,
    confirmRemoveAlias,
    confirmedAliases,
    bootstrap,
    setSshInput,
    setForm,
    setShowAdvancedKey,
    setHostKeyAlert,
    setDeployConfirm,
    setConfirmRemoveAlias,
    setConfirmedAliases,
    setBootstrap,
  };
}

function useTargetsRuntimePlanState(): RuntimePlanState {
  const [runtimePlanByAlias, setRuntimePlanByAlias] = useState<Record<string, RuntimePlanResponse>>({});
  const [runtimePlanErrorByAlias, setRuntimePlanErrorByAlias] = useState<Record<string, string>>({});
  const [runtimePlanBusyByAlias, setRuntimePlanBusyByAlias] = useState<Record<string, boolean>>({});
  const [selectedRuntimeAlias, setSelectedRuntimeAlias] = useState<string | null>(null);
  const tokenGenRef = useRef(0);
  const nextReqIdRef = useRef(0);
  const activeReqRef = useRef<Record<string, number>>({});
  return {
    runtimePlanByAlias,
    runtimePlanErrorByAlias,
    runtimePlanBusyByAlias,
    selectedRuntimeAlias,
    tokenGenRef,
    nextReqIdRef,
    activeReqRef,
    setRuntimePlanByAlias,
    setRuntimePlanErrorByAlias,
    setRuntimePlanBusyByAlias,
    setSelectedRuntimeAlias,
  };
}

type PanelHeaderProps = {
  localBuild: string | null;
  busy: boolean;
  onRefresh: () => void;
};

function PanelHeader({ localBuild, busy, onRefresh }: PanelHeaderProps) {
  return (
    <div className="cloud-m3a-header">
      <div>
        <h2 className="cloud-m3a-title">
          <ServerIcon size={18} />
          <span>算力与云卡</span>
        </h2>
        <p className="muted small">
          通过 BatchMode SSH 连接云卡并在远端 <code>~/.ftflow/agent</code> 部署轻代理；
          升级代理不会中断正在运行的训练子进程。
        </p>
        {localBuild ? (
          <p className="cloud-m3a-status-summary muted small mono">
            本地 agent 构建指纹：{localBuild}
          </p>
        ) : null}
      </div>
      <button type="button" onClick={onRefresh} disabled={busy}>
        <RefreshIcon size={14} />
        <span>刷新</span>
      </button>
    </div>
  );
}

type AddTargetCardProps = {
  wizard: WizardState;
  busy: string | null;
  onParse: (override?: string) => void;
  onSubmit: () => void;
};

type TargetFieldsGridProps = {
  form: TargetFormState;
  showAdvancedKey: boolean;
  onChange: (next: TargetFormState) => void;
  onToggleKey: () => void;
};

function AdvancedKeyField({
  value,
  open,
  onChange,
  onToggle,
}: {
  value: string;
  open: boolean;
  onChange: (next: string) => void;
  onToggle: () => void;
}) {
  return (
    <div className="cloud-m3a-field">
      <button type="button" className="small" onClick={onToggle}>
        {open ? "收起高级选项" : "高级：本地私钥路径（可选）"}
      </button>
      {open ? (
        <input
          placeholder="本地私钥路径（可选，已配置免密时填写）"
          value={value}
          onChange={(e) => onChange(e.target.value)}
        />
      ) : null}
    </div>
  );
}

function FormField({
  label,
  value,
  placeholder,
  error,
  className,
  onChange,
}: {
  label: string;
  value: string;
  placeholder: string;
  error?: string | null;
  className?: string;
  onChange: (next: string) => void;
}) {
  return (
    <label className="cloud-m3a-field">
      <span className="small muted">{label}</span>
      <input
        className={className}
        placeholder={placeholder}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      />
      {error ? <span className="cloud-m3a-hint error small">{error}</span> : null}
    </label>
  );
}

function TargetFieldsGrid({ form, showAdvancedKey, onChange, onToggleKey }: TargetFieldsGridProps) {
  const aliasError =
    form.alias.trim().length > 0 && validateAlias(form.alias) === null
      ? "仅限字母数字开头及 ._-，长度 1-32"
      : null;
  const portError =
    form.port.trim().length > 0 && validatePort(form.port) === null ? "端口范围 1-65535" : null;
  return (
    <div className="cloud-m3a-grid">
      <FormField label="别名" value={form.alias} placeholder="例如 seeta-4090" error={aliasError} onChange={(alias) => onChange({ ...form, alias })} />
      <FormField label="主机或 IP" value={form.host} placeholder="connect.westb.seetacloud.com" onChange={(host) => onChange({ ...form, host })} />
      <FormField label="用户名" value={form.user} placeholder="root" onChange={(user) => onChange({ ...form, user })} />
      <FormField label="端口" value={form.port} placeholder="22" className="short" error={portError} onChange={(port) => onChange({ ...form, port })} />
      <AdvancedKeyField
        value={form.key}
        open={showAdvancedKey}
        onChange={(key) => onChange({ ...form, key })}
        onToggle={onToggleKey}
      />
    </div>
  );
}

function AddTargetCard({ wizard, busy, onParse, onSubmit }: AddTargetCardProps) {
  const hostLooksLikeCmd = looksLikeSshCommand(wizard.form.host);
  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    onSubmit();
  };
  return (
    <section className="card">
      <div className="cloud-m3a-section-head">
        <h3>第一步：粘贴 SSH 命令并登记云卡</h3>
      </div>
      <div className="cloud-m3a-ssh-row">
        <input
          placeholder="ssh -p 31234 root@connect.westb.seetacloud.com"
          value={wizard.sshInput}
          onChange={(e) => wizard.setSshInput(e.target.value)}
        />
        <button type="button" onClick={() => onParse()} disabled={busy !== null}>
          {busy === "parse" ? "解析中…" : "解析 SSH"}
        </button>
      </div>
      {hostLooksLikeCmd ? (
        <div className="cloud-m3a-hint small muted">
          检测到完整 SSH 命令，
          <button type="button" onClick={() => onParse(wizard.form.host)} disabled={busy !== null}>
            自动拆分填入
          </button>
        </div>
      ) : null}
      <form onSubmit={handleSubmit}>
        <TargetFieldsGrid
          form={wizard.form}
          showAdvancedKey={wizard.showAdvancedKey}
          onChange={wizard.setForm}
          onToggleKey={() => wizard.setShowAdvancedKey((prev) => !prev)}
        />
        <div className="cloud-m3a-actions">
          <button type="submit" disabled={busy !== null}>
            {busy === "add" ? "登记中…" : "登记云卡"}
          </button>
        </div>
      </form>
    </section>
  );
}

function HostKeyAlert({
  alert,
  busy,
  onConfirm,
}: {
  alert: HostKeyAlertState;
  busy: boolean;
  onConfirm: () => void;
}) {
  if (alert.kind === "host_key_mismatch") {
    return (
      <section className="cloud-m3a-alert-danger notice error" role="alert">
        <div className="cloud-m3a-title">
          <XCircleIcon size={16} />
          <strong>主机指纹已变更，已强制中止（退出码 18）</strong>
        </div>
        <p className="mono small">{alert.detail}</p>
        <p className="small muted">
          {alert.hint ?? "可能存在中间人攻击或云卡重装，请人工核验远端主机后按安全流程清理旧指纹。"}
        </p>
      </section>
    );
  }
  const confirmLabel =
    alert.source === "status" || alert.source === "deploy" ? "确认指纹并验证" : "确认指纹并重试";
  return (
    <section className="cloud-m3a-alert-warn notice" role="alert">
      <div className="cloud-m3a-title">
        <AlertTriangleIcon size={16} />
        <strong>首次连接 {alert.alias}，请核对主机指纹</strong>
      </div>
      <p className="mono fingerprint small">{alert.detail}</p>
      <p className="small muted">
        {alert.hint ?? "核对 SHA256 与云平台控制台一致后再确认；确认后指纹将被钉住。"}
      </p>
      <div className="cloud-m3a-actions">
        <button type="button" onClick={onConfirm} disabled={busy}>
          {confirmLabel}
        </button>
      </div>
    </section>
  );
}

function DeployConfirmBanner({
  state,
  busy,
  onConfirm,
  onCancel,
}: {
  state: DeployConfirmState;
  busy: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const countText =
    state.runningJobs !== null ? `${state.runningJobs} 个` : "若干";
  return (
    <section className="cloud-m3a-alert-warn notice" role="alert">
      <div className="cloud-m3a-title">
        <AlertTriangleIcon size={16} />
        <strong>{state.alias} 当前有 {countText}运行中任务，是否继续升级？</strong>
      </div>
      <p className="small">{state.detail}</p>
      <p className="small muted">
        {state.hint ?? "已加锁的训练子进程在 agent 重启期间会保持运行，不会丢失进度。"}
      </p>
      <div className="cloud-m3a-actions">
        <button type="button" onClick={onConfirm} disabled={busy}>
          确认并升级
        </button>
        <button type="button" onClick={onCancel} disabled={busy}>
          取消
        </button>
      </div>
    </section>
  );
}

type BootstrapFormProps = {
  target: Target;
  bootstrap: BootstrapState;
  fingerprintConfirmed: boolean;
  busy: boolean;
  onUpdate: (next: Partial<BootstrapState>) => void;
  onSubmit: () => void;
};

type BootstrapKeyCardProps = BootstrapFormProps & {
  onClose: () => void;
};

function BootstrapPasswordForm(props: BootstrapFormProps) {
  const { target, bootstrap, fingerprintConfirmed, busy, onUpdate, onSubmit } = props;
  const allowed = isPasswordBootstrapAllowed({
    hasKey: Boolean(target.hasKey),
    fingerprintConfirmed,
    acceptNewChecked: bootstrap.acceptNewChecked,
  });
  if (target.hasKey) {
    return (
      <p className="small muted">
        {target.alias} 已保存免密密钥，无需再次执行一次性密码引导。
      </p>
    );
  }
  return (
    <div>
      <div className="cloud-m3a-password-row">
        <input
          type={bootstrap.showPassword ? "text" : "password"}
          autoComplete="off"
          placeholder="输入一次性 SSH 登录密码（仅在内存中使用，请求结束即清空）"
          value={bootstrap.password}
          onChange={(e) => onUpdate({ password: e.target.value })}
        />
        <button type="button" onClick={() => onUpdate({ showPassword: !bootstrap.showPassword })}>
          {bootstrap.showPassword ? "隐藏" : "显示"}
        </button>
      </div>
      {!fingerprintConfirmed ? (
        <label className="cloud-m3a-checkbox-row small">
          <input
            type="checkbox"
            checked={bootstrap.acceptNewChecked}
            onChange={(e) => onUpdate({ acceptNewChecked: e.target.checked })}
          />
          <span>首次连接同时确认主机指纹</span>
        </label>
      ) : (
        <p className="small muted">该主机指纹已确认，可直接写入公钥。</p>
      )}
      <div className="cloud-m3a-actions">
        <button type="button" onClick={onSubmit} disabled={busy || !allowed || !bootstrap.password}>
          {busy ? "引导中…" : "引导免密公钥"}
        </button>
      </div>
    </div>
  );
}

function BootstrapModeToggle({
  authMode,
  onUpdate,
}: {
  authMode: AuthMode;
  onUpdate: (next: Partial<BootstrapState>) => void;
}) {
  const activeCls = "cloud-m3a-badge cloud-m3a-badge-ok";
  const idleCls = "cloud-m3a-badge cloud-m3a-badge-muted";
  return (
    <div className="cloud-m3a-mode-toggle">
      <button
        type="button"
        className={authMode === "password" ? activeCls : idleCls}
        onClick={() => onUpdate({ authMode: "password" })}
      >
        一次性密码引导（推荐，自动写入公钥）
      </button>
      <button
        type="button"
        className={authMode === "key" ? activeCls : idleCls}
        onClick={() => onUpdate({ authMode: "key", password: "", showPassword: false })}
      >
        使用本机密钥文件
      </button>
    </div>
  );
}

function BootstrapKeyCard(props: BootstrapKeyCardProps) {
  const { target, bootstrap, busy, onUpdate, onClose } = props;
  return (
    <section className="card">
      <div className="cloud-m3a-section-head">
        <h3 className="cloud-m3a-title">
          <LockIcon size={16} />
          <span>第二步：配置免密认证（{target.alias}）</span>
        </h3>
        <button type="button" onClick={onClose} disabled={busy}>
          关闭
        </button>
      </div>
      <BootstrapModeToggle authMode={bootstrap.authMode} onUpdate={onUpdate} />
      {bootstrap.authMode === "password" ? (
        <BootstrapPasswordForm {...props} />
      ) : (
        <p className="small muted">
          删除后重新登记时展开“本地私钥路径”填写本机私钥，或使用 CLI：
          <code className="mono">
            ftflow target remove {target.alias} &amp;&amp; ftflow target add {target.alias} --host {target.host} --user {target.user} --port {target.port} --key ~/.ssh/id_ed25519
          </code>
        </p>
      )}
    </section>
  );
}

function ReadinessBadge({ label, ok }: { label: string; ok: boolean }) {
  const cls = ok ? "cloud-m3a-badge cloud-m3a-badge-ok" : "cloud-m3a-badge cloud-m3a-badge-muted";
  return (
    <span className={cls}>
      {ok ? <CheckCircleIcon size={12} /> : <InfoIcon size={12} />}
      <span>{label}：{ok ? "已就绪" : "未检测到"}</span>
    </span>
  );
}

function ProbeReadinessCard({ probe }: { probe: TargetProbe }) {
  const hwText = formatTargetHardwareSummary(probe.hardware);
  return (
    <section className="card">
      <div className="cloud-m3a-section-head">
        <h3>硬件与容器就绪度（{probe.alias}）</h3>
        <span className="muted small mono">{probe.checkedAt}</span>
      </div>
      <div className="cloud-m3a-detail-grid small">
        <div><span className="muted">算力摘要：</span><span>{hwText}</span></div>
        <div><span className="muted">系统：</span><span className="mono">{probe.system || "未知"}</span></div>
        <div><span className="muted">Python：</span><span className="mono">{probe.python || "未知"}</span></div>
        {probe.diskFreeGb !== null && probe.diskFreeGb !== undefined ? (
          <div><span className="muted">可用磁盘：</span><span className="mono">{probe.diskFreeGb} GiB</span></div>
        ) : null}
        <div><span className="muted">GPU 工具：</span><span className="mono">{probe.gpu ?? "无"}</span></div>
        <div><span className="muted">Agent 目录：</span><span>{probe.agentDirExists ? "已存在" : "未创建"}</span></div>
      </div>
      <div className="cloud-m3a-actions">
        <ReadinessBadge label="Podman" ok={probe.containers?.podman === true} />
        <ReadinessBadge label="Docker" ok={probe.containers?.docker === true} />
      </div>
    </section>
  );
}

function formatRuntimeEnvSummary(response: RuntimePlanResponse): string {
  const { environment } = response;
  const parts: string[] = [environment.os_name || "未知", environment.arch];
  if (environment.cuda_max_version) parts.push(`CUDA ${environment.cuda_max_version}`);
  if (environment.gpu_name) parts.push(environment.gpu_name);
  return parts.join(" · ");
}

function runtimeBadgeClass(plan: RuntimePlanResponse["plan"]): string {
  const tone = planBadgeTone(plan);
  if (tone === "ok") return "cloud-m3b-badge cloud-m3b-badge-ok";
  if (tone === "warn") return "cloud-m3b-badge cloud-m3b-badge-warn";
  return "cloud-m3b-badge cloud-m3b-badge-muted";
}

function resolveActiveRuntimeAlias(ctx: ActionCtx): string | null {
  const { targets } = ctx.core.overview;
  const { selectedRuntimeAlias } = ctx.runtimePlan;
  if (selectedRuntimeAlias && targets.some((item) => item.alias === selectedRuntimeAlias)) {
    return selectedRuntimeAlias;
  }
  if (ctx.core.probe && targets.some((item) => item.alias === ctx.core.probe?.alias)) {
    return ctx.core.probe.alias;
  }
  if (
    ctx.core.selectedStatusAlias &&
    targets.some((item) => item.alias === ctx.core.selectedStatusAlias)
  ) {
    return ctx.core.selectedStatusAlias;
  }
  return targets[0]?.alias ?? null;
}

function RuntimePlanDetails({ response }: { response: RuntimePlanResponse }) {
  const { plan } = response;
  const reasons = formatPlanReasons(plan.reasons);
  const showBootstrap = shouldShowBootstrapNotice(plan);
  return (
    <>
      <div className="cloud-m3b-summary">
        <span className={runtimeBadgeClass(plan)}>{formatExecutionModeBadge(plan)}</span>
        {plan.fallback_used ? (
          <span className="cloud-m3b-badge cloud-m3b-badge-warn">已回退</span>
        ) : null}
      </div>
      <div className="cloud-m3b-grid small">
        {plan.mode === "container" ? (
          <div><span className="muted">运行镜像：</span><span className="mono">{plan.image ?? "未指定"}</span></div>
        ) : (
          <div><span className="muted">Python 解释器：</span><span className="mono">{plan.python_executable ?? "未知"}</span></div>
        )}
        <div><span className="muted">CUDA / PyTorch：</span><span className="mono">{formatCudaWheelSummary(plan.cuda_wheel)}</span></div>
        <div><span className="muted">目标环境：</span><span className="mono">{formatRuntimeEnvSummary(response)}</span></div>
      </div>
      {showBootstrap ? (
        <div className="cloud-m3b-bootstrap notice" role="status">
          <AlertTriangleIcon size={15} />
          <span className="small">
            首次运行将在目标机自动创建托管隔离 venv（<code className="mono">.ftflow/venv</code>）并按驱动 CUDA 安装匹配 PyTorch wheel，预计需要数分钟。
          </span>
        </div>
      ) : null}
      {reasons.length > 0 ? (
        <ul className="cloud-m3b-reasons small">
          {reasons.map((item, idx) => <li key={`${idx}-${item}`}>{item}</li>)}
        </ul>
      ) : null}
    </>
  );
}

type RuntimePlanCardProps = {
  targets: Target[];
  activeAlias: string;
  response: RuntimePlanResponse | null;
  error: string | null;
  busy: boolean;
  disabled: boolean;
  onSelectAlias: (alias: string) => void;
  onProbe: () => void;
};

function RuntimePlanCard(props: RuntimePlanCardProps) {
  const { targets, activeAlias, response, error, busy, disabled } = props;
  return (
    <section className="card cloud-m3b-card">
      <div className="cloud-m3b-head">
        <h3 className="cloud-m3b-title">
          <ServerIcon size={16} />
          <span>动态运行方案</span>
        </h3>
        <div className="cloud-m3b-controls">
          {targets.length > 1 ? (
            <select
              className="cloud-m3b-select"
              aria-label="选择运行方案目标"
              value={activeAlias}
              onChange={(e) => props.onSelectAlias(e.target.value)}
              disabled={disabled}
            >
              {targets.map((item) => (
                <option key={item.alias} value={item.alias}>{item.alias}</option>
              ))}
            </select>
          ) : (
            <span className="cloud-m3b-badge cloud-m3b-badge-muted mono">{activeAlias}</span>
          )}
          <button type="button" onClick={props.onProbe} disabled={disabled}>
            {busy ? "探测中…" : "探测运行方案"}
          </button>
        </div>
      </div>
      {error ? (
        <div className="cloud-m3b-error notice error small" role="alert">{error}</div>
      ) : null}
      {response ? (
        <RuntimePlanDetails response={response} />
      ) : !error ? (
        <p className="muted small cloud-m3b-empty">
          尚未探测 {activeAlias} 的运行方案，点击“探测运行方案”或在表格中点击“测试”自动获取。
        </p>
      ) : null}
    </section>
  );
}

function AgentStatusCard({
  status,
  busy,
  onUpgrade,
}: {
  status: TargetStatus;
  busy: boolean;
  onUpgrade: () => void;
}) {
  const drift = shouldShowDriftBanner(status);
  return (
    <section className="card">
      <div className="cloud-m3a-section-head">
        <h3>Agent 状态（{status.alias}）</h3>
        <span className="small muted">{formatStatusLine(status)}</span>
      </div>
      <div className="cloud-m3a-detail-grid small">
        <div><span className="muted">常驻方式：</span><span className="mono">{status.unit ?? "nohup"}</span></div>
        <div><span className="muted">运行中任务：</span><span className="mono">{status.runningJobs ?? 0}</span></div>
        <div><span className="muted">本地构建：</span><span className="mono">{status.localBuild ?? "未知"}</span></div>
        <div><span className="muted">远端状态：</span><span className="mono">{status.state ?? "未知"}</span></div>
      </div>
      {drift ? (
        <div className="cloud-m3a-alert-warn notice">
          <div className="cloud-m3a-title">
            <AlertTriangleIcon size={15} />
            <strong>检测到远端 agent 版本与本地不一致</strong>
          </div>
          <p className="small muted">升级仅替换代理进程，不打断正在运行的训练任务。</p>
          <div className="cloud-m3a-actions">
            <button type="button" onClick={onUpgrade} disabled={busy}>
              升级 agent
            </button>
          </div>
        </div>
      ) : null}
    </section>
  );
}

type TargetRowProps = {
  entry: Target;
  busy: string | null;
  confirmingRemove: boolean;
  onTest: () => void;
  onStatus: () => void;
  onDeploy: () => void;
  onOpenBootstrap: () => void;
  onRequestRemove: () => void;
  onConfirmRemove: () => void;
  onCancelRemove: () => void;
};

function TargetRow(props: TargetRowProps) {
  const { entry, busy, confirmingRemove } = props;
  const disabled = busy !== null;
  const hwSummary = formatTargetHardwareSummary(entry.hardware);
  return (
    <tr>
      <td className="mono">
        <span>{entry.alias}</span>{" "}
        <span className={entry.hasKey ? "cloud-m3a-badge cloud-m3a-badge-ok" : "cloud-m3a-badge cloud-m3a-badge-warn"}>
          {entry.hasKey ? "已免密" : "待引导"}
        </span>
      </td>
      <td className="mono">{entry.user}@{entry.host}:{entry.port}</td>
      <td className="small">{hwSummary}</td>
      <td className="small">
        <span className="muted">{entry.version ? `${entry.version} · ${entry.unit ?? "nohup"}` : "未安装"}</span>{" "}
        {entry.drift ? <span className="cloud-m3a-badge cloud-m3a-badge-warn">需升级</span> : null}
      </td>
      <td>
        <div className="row-actions">
          <button type="button" onClick={props.onTest} disabled={disabled}>测试</button>
          <button type="button" onClick={props.onStatus} disabled={disabled}>状态</button>
          <button type="button" onClick={props.onDeploy} disabled={disabled}>
            {busy === `deploy:${entry.alias}` ? "部署中…" : "安装/升级"}
          </button>
          {!entry.hasKey ? (
            <button type="button" onClick={props.onOpenBootstrap} disabled={disabled}>免密引导</button>
          ) : null}
          {confirmingRemove ? (
            <>
              <button type="button" className="danger" onClick={props.onConfirmRemove} disabled={disabled}>
                确认删除
              </button>
              <button type="button" onClick={props.onCancelRemove} disabled={disabled}>取消</button>
            </>
          ) : (
            <button type="button" className="danger" onClick={props.onRequestRemove} disabled={disabled}>
              <TrashIcon size={13} />
              <span>删除</span>
            </button>
          )}
        </div>
      </td>
    </tr>
  );
}

function TargetTable({ ctx }: { ctx: ActionCtx }) {
  const { targets } = ctx.core.overview;
  if (ctx.core.loading && targets.length === 0) {
    return <section className="card"><p className="muted">正在读取已登记的云卡…</p></section>;
  }
  if (targets.length === 0) {
    return (
      <section className="card">
        <p className="muted">还没有登记远程目标，可在上方粘贴 SSH 命令开始接入。</p>
      </section>
    );
  }
  return (
    <section className="card">
      <div className="cloud-m3a-section-head"><h3>已登记云卡（{targets.length}）</h3></div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>别名</th>
              <th>地址</th>
              <th>硬件摘要</th>
              <th>Agent</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            {targets.map((entry) => (
              <TargetRow
                key={entry.alias}
                entry={entry}
                busy={ctx.core.busy}
                confirmingRemove={ctx.wizard.confirmRemoveAlias === entry.alias}
                onTest={() => void runTestTarget(ctx, entry.alias, false)}
                onStatus={() => void runCheckStatus(ctx, entry.alias)}
                onDeploy={() => void runDeployTarget(ctx, entry.alias, false)}
                onOpenBootstrap={() => ctx.wizard.setBootstrap(emptyBootstrap(entry.alias))}
                onRequestRemove={() => ctx.wizard.setConfirmRemoveAlias(entry.alias)}
                onConfirmRemove={() => void runRemoveTarget(ctx, entry.alias)}
                onCancelRemove={() => ctx.wizard.setConfirmRemoveAlias(null)}
              />
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function TargetsFeedback({ ctx }: { ctx: ActionCtx }) {
  const { banner } = ctx.core;
  const { hostKeyAlert, deployConfirm } = ctx.wizard;
  const busy = ctx.core.busy !== null;
  return (
    <>
      {banner ? (
        <p className={banner.kind === "error" ? "notice error" : banner.kind === "ok" ? "banner banner-ok" : "banner"}>{banner.text}</p>
      ) : null}
      {hostKeyAlert ? (
        <HostKeyAlert
          alert={hostKeyAlert}
          busy={busy}
          onConfirm={() => runConfirmHostKey(ctx, hostKeyAlert)}
        />
      ) : null}
      {deployConfirm ? (
        <DeployConfirmBanner
          state={deployConfirm}
          busy={busy}
          onConfirm={() => void runDeployTarget(ctx, deployConfirm.alias, true)}
          onCancel={() => ctx.wizard.setDeployConfirm(null)}
        />
      ) : null}
    </>
  );
}

function resetTokenScopedState(ctx: ActionCtx): void {
  ctx.core.setOverview(EMPTY_OVERVIEW);
  ctx.core.setBanner(null);
  ctx.core.setProbe(null);
  ctx.core.setStatusByAlias({});
  ctx.core.setSelectedStatusAlias(null);
  ctx.wizard.setConfirmedAliases({});
  ctx.wizard.setHostKeyAlert(null);
  ctx.wizard.setDeployConfirm(null);
  ctx.wizard.setBootstrap(emptyBootstrap(null));
  ctx.wizard.setConfirmRemoveAlias(null);
  ctx.runtimePlan.tokenGenRef.current += 1;
  ctx.runtimePlan.activeReqRef.current = {};
  ctx.runtimePlan.setRuntimePlanByAlias({});
  ctx.runtimePlan.setRuntimePlanErrorByAlias({});
  ctx.runtimePlan.setRuntimePlanBusyByAlias({});
  ctx.runtimePlan.setSelectedRuntimeAlias(null);
}

function useInitialTargetsLoad(ctx: ActionCtx): void {
  const ctxRef = useRef(ctx);
  ctxRef.current = ctx;
  useEffect(() => {
    let cancelled = false;
    resetTokenScopedState(ctxRef.current);
    ctxRef.current.core.setLoading(true);
    void fetchTargetsOverview(ctx.token)
      .then((overview) => {
        if (!cancelled) ctxRef.current.core.setOverview(overview);
      })
      .catch((caught: unknown) => {
        if (!cancelled) handleTargetError(ctxRef.current, caught, null, null);
      })
      .finally(() => {
        if (!cancelled) ctxRef.current.core.setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [ctx.token]);
}

function TargetsDetailSection({ ctx, anyBusy }: { ctx: ActionCtx; anyBusy: boolean }) {
  const { core, wizard, runtimePlan } = ctx;
  const bootstrapTarget = wizard.bootstrap.alias
    ? core.overview.targets.find((item) => item.alias === wizard.bootstrap.alias) ?? null
    : null;
  const activeStatus = core.selectedStatusAlias
    ? core.statusByAlias[core.selectedStatusAlias] ?? null
    : null;
  const activeRuntimeAlias = resolveActiveRuntimeAlias(ctx);
  const runtimeBusy = Boolean(
    activeRuntimeAlias && runtimePlan.runtimePlanBusyByAlias[activeRuntimeAlias],
  );
  return (
    <>
      {bootstrapTarget ? (
        <BootstrapKeyCard
          target={bootstrapTarget}
          bootstrap={wizard.bootstrap}
          fingerprintConfirmed={Boolean(wizard.confirmedAliases[bootstrapTarget.alias])}
          busy={anyBusy}
          onUpdate={(next) => wizard.setBootstrap((prev) => ({ ...prev, ...next }))}
          onSubmit={() => void runBootstrapKey(ctx, bootstrapTarget)}
          onClose={() => wizard.setBootstrap(emptyBootstrap(null))}
        />
      ) : null}
      {core.probe ? <ProbeReadinessCard probe={core.probe} /> : null}
      {activeRuntimeAlias ? (
        <RuntimePlanCard
          targets={core.overview.targets}
          activeAlias={activeRuntimeAlias}
          response={runtimePlan.runtimePlanByAlias[activeRuntimeAlias] ?? null}
          error={runtimePlan.runtimePlanErrorByAlias[activeRuntimeAlias] ?? null}
          busy={runtimeBusy}
          disabled={anyBusy || runtimeBusy}
          onSelectAlias={(alias) => runtimePlan.setSelectedRuntimeAlias(alias)}
          onProbe={() => void runProbeRuntimePlan(ctx, activeRuntimeAlias)}
        />
      ) : null}
      {activeStatus ? (
        <AgentStatusCard
          status={activeStatus}
          busy={anyBusy}
          onUpgrade={() => void runDeployTarget(ctx, activeStatus.alias, false)}
        />
      ) : null}
    </>
  );
}

export function TargetsPanel({ token, onTargetsChanged, onAuthError }: TargetsPanelProps) {
  const core = useTargetsCoreState();
  const wizard = useTargetsWizardState();
  const runtimePlan = useTargetsRuntimePlanState();
  const ctx: ActionCtx = { token, onTargetsChanged, onAuthError, core, wizard, runtimePlan };
  useInitialTargetsLoad(ctx);
  const anyBusy = core.busy !== null;
  return (
    <div className="cloud-m3a-panel">
      <PanelHeader
        localBuild={core.overview.localBuild}
        busy={anyBusy || core.loading}
        onRefresh={() => void runLoadOverview(ctx)}
      />
      <AddTargetCard
        wizard={wizard}
        busy={core.busy}
        onParse={(override) => void runParseSsh(ctx, override)}
        onSubmit={() => void runAddTarget(ctx)}
      />
      <TargetsFeedback ctx={ctx} />
      <TargetsDetailSection ctx={ctx} anyBusy={anyBusy} />
      <TargetTable ctx={ctx} />
    </div>
  );
}
