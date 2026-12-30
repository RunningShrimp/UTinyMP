import { useEffect, useRef, useState } from "react";
import type { Dispatch, MutableRefObject, SetStateAction } from "react";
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
  type RuntimePlanResponse,
  type Target,
  type TargetProbe,
  type TargetStatus,
  type TargetsOverview,
} from "../lib/api";
import { classifyTargetFailure, isPasswordBootstrapAllowed } from "../lib/domain_ui";
import { formatTargetHardwareSummary } from "../lib/format";
import { TrashIcon } from "./Icons";
import {
  AddTargetCard,
  AgentStatusCard,
  BootstrapKeyCard,
  DeployConfirmBanner,
  HostKeyAlert,
  PanelHeader,
  ProbeReadinessCard,
  RuntimePlanCard,
} from "./TargetsPanelCards";
import {
  EMPTY_OVERVIEW,
  buildAddPayload,
  emptyBootstrap,
  emptyTargetForm,
  formatDeployMessage,
  formatStatusLine,
  omitAliasKey,
  resolveActiveRuntimeAlias,
  suggestAliasFromHost,
  type BannerState,
  type BootstrapState,
  type DeployConfirmState,
  type FailureSource,
  type HostKeyAlertState,
  type TargetFormState,
} from "./targetsPanelHelpers";

export type TargetsPanelProps = {
  token: string;
  onTargetsChanged: () => void | Promise<void>;
  onAuthError?: (error: unknown) => void;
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
        <span
          className={
            entry.hasKey ? "cloud-m3a-badge cloud-m3a-badge-ok" : "cloud-m3a-badge cloud-m3a-badge-warn"
          }
        >
          {entry.hasKey ? "已免密" : "待引导"}
        </span>
      </td>
      <td className="mono">
        {entry.user}@{entry.host}:{entry.port}
      </td>
      <td className="small">{hwSummary}</td>
      <td className="small">
        <span className="muted">
          {entry.version ? `${entry.version} · ${entry.unit ?? "nohup"}` : "未安装"}
        </span>{" "}
        {entry.drift ? <span className="cloud-m3a-badge cloud-m3a-badge-warn">需升级</span> : null}
      </td>
      <td>
        <div className="row-actions">
          <button type="button" onClick={props.onTest} disabled={disabled}>
            测试
          </button>
          <button type="button" onClick={props.onStatus} disabled={disabled}>
            状态
          </button>
          <button type="button" onClick={props.onDeploy} disabled={disabled}>
            {busy === `deploy:${entry.alias}` ? "部署中…" : "安装/升级"}
          </button>
          {!entry.hasKey ? (
            <button type="button" onClick={props.onOpenBootstrap} disabled={disabled}>
              免密引导
            </button>
          ) : null}
          {confirmingRemove ? (
            <>
              <button type="button" className="danger" onClick={props.onConfirmRemove} disabled={disabled}>
                确认删除
              </button>
              <button type="button" onClick={props.onCancelRemove} disabled={disabled}>
                取消
              </button>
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
    return (
      <section className="card">
        <p className="muted">正在读取已登记的云卡…</p>
      </section>
    );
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
      <div className="cloud-m3a-section-head">
        <h3>已登记云卡（{targets.length}）</h3>
      </div>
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
        <p
          className={
            banner.kind === "error"
              ? "notice error"
              : banner.kind === "ok"
                ? "banner banner-ok"
                : "banner"
          }
        >
          {banner.text}
        </p>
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
  const activeRuntimeAlias = resolveActiveRuntimeAlias({
    targets: core.overview.targets,
    selectedRuntimeAlias: runtimePlan.selectedRuntimeAlias,
    probeAlias: core.probe?.alias ?? null,
    selectedStatusAlias: core.selectedStatusAlias,
  });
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
        sshInput={wizard.sshInput}
        form={wizard.form}
        showAdvancedKey={wizard.showAdvancedKey}
        busy={core.busy}
        onSshInputChange={wizard.setSshInput}
        onFormChange={wizard.setForm}
        onToggleAdvancedKey={() => wizard.setShowAdvancedKey((prev) => !prev)}
        onParse={(override) => void runParseSsh(ctx, override)}
        onSubmit={() => void runAddTarget(ctx)}
      />
      <TargetsFeedback ctx={ctx} />
      <TargetsDetailSection ctx={ctx} anyBusy={anyBusy} />
      <TargetTable ctx={ctx} />
    </div>
  );
}
