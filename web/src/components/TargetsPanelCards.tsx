/** 算力与云卡面板展示卡片子组件（从 TargetsPanel.tsx 拆分，保持 DOM/CSS 与交互不变）。 */

import type { FormEvent } from "react";
import type { RuntimePlanResponse, Target, TargetProbe, TargetStatus } from "../lib/api";
import {
  isPasswordBootstrapAllowed,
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
import {
  formatRuntimeEnvSummary,
  formatStatusLine,
  runtimeBadgeClass,
  type AuthMode,
  type BannerState,
  type BootstrapState,
  type DeployConfirmState,
  type HostKeyAlertState,
  type TargetFormState,
} from "./targetsPanelHelpers";

export type PanelHeaderProps = {
  localBuild: string | null;
  busy: boolean;
  onRefresh: () => void;
};

export function PanelHeader({ localBuild, busy, onRefresh }: PanelHeaderProps) {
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

export type AddTargetCardProps = {
  sshInput: string;
  form: TargetFormState;
  showAdvancedKey: boolean;
  busy: string | null;
  onSshInputChange: (next: string) => void;
  onFormChange: (next: TargetFormState) => void;
  onToggleAdvancedKey: () => void;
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
      <FormField
        label="别名"
        value={form.alias}
        placeholder="例如 seeta-4090"
        error={aliasError}
        onChange={(alias) => onChange({ ...form, alias })}
      />
      <FormField
        label="主机或 IP"
        value={form.host}
        placeholder="connect.westb.seetacloud.com"
        onChange={(host) => onChange({ ...form, host })}
      />
      <FormField
        label="用户名"
        value={form.user}
        placeholder="root"
        onChange={(user) => onChange({ ...form, user })}
      />
      <FormField
        label="端口"
        value={form.port}
        placeholder="22"
        className="short"
        error={portError}
        onChange={(port) => onChange({ ...form, port })}
      />
      <AdvancedKeyField
        value={form.key}
        open={showAdvancedKey}
        onChange={(key) => onChange({ ...form, key })}
        onToggle={onToggleKey}
      />
    </div>
  );
}

export function AddTargetCard(props: AddTargetCardProps) {
  const {
    sshInput,
    form,
    showAdvancedKey,
    busy,
    onSshInputChange,
    onFormChange,
    onToggleAdvancedKey,
    onParse,
    onSubmit,
  } = props;
  const hostLooksLikeCmd = looksLikeSshCommand(form.host);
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
          value={sshInput}
          onChange={(e) => onSshInputChange(e.target.value)}
        />
        <button type="button" onClick={() => onParse()} disabled={busy !== null}>
          {busy === "parse" ? "解析中…" : "解析 SSH"}
        </button>
      </div>
      {hostLooksLikeCmd ? (
        <div className="cloud-m3a-hint small muted">
          检测到完整 SSH 命令，
          <button type="button" onClick={() => onParse(form.host)} disabled={busy !== null}>
            自动拆分填入
          </button>
        </div>
      ) : null}
      <form onSubmit={handleSubmit}>
        <TargetFieldsGrid
          form={form}
          showAdvancedKey={showAdvancedKey}
          onChange={onFormChange}
          onToggleKey={onToggleAdvancedKey}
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

export function HostKeyAlert({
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

export function DeployConfirmBanner({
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
  const countText = state.runningJobs !== null ? `${state.runningJobs} 个` : "若干";
  return (
    <section className="cloud-m3a-alert-warn notice" role="alert">
      <div className="cloud-m3a-title">
        <AlertTriangleIcon size={16} />
        <strong>
          {state.alias} 当前有 {countText}运行中任务，是否继续升级？
        </strong>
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

export type BootstrapFormProps = {
  target: Target;
  bootstrap: BootstrapState;
  fingerprintConfirmed: boolean;
  busy: boolean;
  onUpdate: (next: Partial<BootstrapState>) => void;
  onSubmit: () => void;
};

export type BootstrapKeyCardProps = BootstrapFormProps & {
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

export function BootstrapKeyCard(props: BootstrapKeyCardProps) {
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
            ftflow target remove {target.alias} &amp;&amp; ftflow target add {target.alias} --host{" "}
            {target.host} --user {target.user} --port {target.port} --key ~/.ssh/id_ed25519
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
      <span>
        {label}：{ok ? "已就绪" : "未检测到"}
      </span>
    </span>
  );
}

export function ProbeReadinessCard({ probe }: { probe: TargetProbe }) {
  const hwText = formatTargetHardwareSummary(probe.hardware);
  return (
    <section className="card">
      <div className="cloud-m3a-section-head">
        <h3>硬件与容器就绪度（{probe.alias}）</h3>
        <span className="muted small mono">{probe.checkedAt}</span>
      </div>
      <div className="cloud-m3a-detail-grid small">
        <div>
          <span className="muted">算力摘要：</span>
          <span>{hwText}</span>
        </div>
        <div>
          <span className="muted">系统：</span>
          <span className="mono">{probe.system || "未知"}</span>
        </div>
        <div>
          <span className="muted">Python：</span>
          <span className="mono">{probe.python || "未知"}</span>
        </div>
        {probe.diskFreeGb !== null && probe.diskFreeGb !== undefined ? (
          <div>
            <span className="muted">可用磁盘：</span>
            <span className="mono">{probe.diskFreeGb} GiB</span>
          </div>
        ) : null}
        <div>
          <span className="muted">GPU 工具：</span>
          <span className="mono">{probe.gpu ?? "无"}</span>
        </div>
        <div>
          <span className="muted">Agent 目录：</span>
          <span>{probe.agentDirExists ? "已存在" : "未创建"}</span>
        </div>
      </div>
      <div className="cloud-m3a-actions">
        <ReadinessBadge label="Podman" ok={probe.containers?.podman === true} />
        <ReadinessBadge label="Docker" ok={probe.containers?.docker === true} />
      </div>
    </section>
  );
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
          <div>
            <span className="muted">运行镜像：</span>
            <span className="mono">{plan.image ?? "未指定"}</span>
          </div>
        ) : (
          <div>
            <span className="muted">Python 解释器：</span>
            <span className="mono">{plan.python_executable ?? "未知"}</span>
          </div>
        )}
        <div>
          <span className="muted">CUDA / PyTorch：</span>
          <span className="mono">{formatCudaWheelSummary(plan.cuda_wheel)}</span>
        </div>
        <div>
          <span className="muted">目标环境：</span>
          <span className="mono">{formatRuntimeEnvSummary(response)}</span>
        </div>
      </div>
      {showBootstrap ? (
        <div className="cloud-m3b-bootstrap notice" role="status">
          <AlertTriangleIcon size={15} />
          <span className="small">
            首次运行将在目标机自动创建托管隔离 venv（<code className="mono">.ftflow/venv</code>
            ）并按驱动 CUDA 安装匹配 PyTorch wheel，预计需要数分钟。
          </span>
        </div>
      ) : null}
      {reasons.length > 0 ? (
        <ul className="cloud-m3b-reasons small">
          {reasons.map((item, idx) => (
            <li key={`${idx}-${item}`}>{item}</li>
          ))}
        </ul>
      ) : null}
    </>
  );
}

export type RuntimePlanCardProps = {
  targets: Target[];
  activeAlias: string;
  response: RuntimePlanResponse | null;
  error: string | null;
  busy: boolean;
  disabled: boolean;
  onSelectAlias: (alias: string) => void;
  onProbe: () => void;
};

export function RuntimePlanCard(props: RuntimePlanCardProps) {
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
                <option key={item.alias} value={item.alias}>
                  {item.alias}
                </option>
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
        <div className="cloud-m3b-error notice error small" role="alert">
          {error}
        </div>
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

export function AgentStatusCard({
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
        <div>
          <span className="muted">常驻方式：</span>
          <span className="mono">{status.unit ?? "nohup"}</span>
        </div>
        <div>
          <span className="muted">运行中任务：</span>
          <span className="mono">{status.runningJobs ?? 0}</span>
        </div>
        <div>
          <span className="muted">本地构建：</span>
          <span className="mono">{status.localBuild ?? "未知"}</span>
        </div>
        <div>
          <span className="muted">远端状态：</span>
          <span className="mono">{status.state ?? "未知"}</span>
        </div>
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

export type TargetTableProps = {
  targets: Target[];
  loading: boolean;
  busy: string | null;
  confirmRemoveAlias: string | null;
  onTest: (alias: string) => void;
  onStatus: (alias: string) => void;
  onDeploy: (alias: string) => void;
  onOpenBootstrap: (alias: string) => void;
  onRequestRemove: (alias: string) => void;
  onConfirmRemove: (alias: string) => void;
  onCancelRemove: () => void;
};

export function TargetTable(props: TargetTableProps) {
  const { targets, loading, busy, confirmRemoveAlias } = props;
  if (loading && targets.length === 0) {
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
                busy={busy}
                confirmingRemove={confirmRemoveAlias === entry.alias}
                onTest={() => props.onTest(entry.alias)}
                onStatus={() => props.onStatus(entry.alias)}
                onDeploy={() => props.onDeploy(entry.alias)}
                onOpenBootstrap={() => props.onOpenBootstrap(entry.alias)}
                onRequestRemove={() => props.onRequestRemove(entry.alias)}
                onConfirmRemove={() => props.onConfirmRemove(entry.alias)}
                onCancelRemove={props.onCancelRemove}
              />
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export type TargetsFeedbackProps = {
  banner: BannerState | null;
  hostKeyAlert: HostKeyAlertState | null;
  deployConfirm: DeployConfirmState | null;
  busy: boolean;
  onConfirmHostKey: (alert: HostKeyAlertState) => void;
  onConfirmDeploy: (alias: string) => void;
  onCancelDeploy: () => void;
};

export function TargetsFeedback(props: TargetsFeedbackProps) {
  const { banner, hostKeyAlert, deployConfirm, busy } = props;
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
          onConfirm={() => props.onConfirmHostKey(hostKeyAlert)}
        />
      ) : null}
      {deployConfirm ? (
        <DeployConfirmBanner
          state={deployConfirm}
          busy={busy}
          onConfirm={() => props.onConfirmDeploy(deployConfirm.alias)}
          onCancel={props.onCancelDeploy}
        />
      ) : null}
    </>
  );
}
