import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  ApiError,
  EXIT_CODE_CONCURRENT,
  fixDoctor,
  getDoctor,
  newIdempotencyKey,
  type DoctorCheck,
  type DoctorFixResult,
  type DoctorReport,
} from "../lib/api";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  CopyIcon,
  RefreshIcon,
  StethoscopeIcon,
  XCircleIcon,
} from "./Icons";

export type DoctorPanelProps = {
  token: string;
  /** 可选：来自上层任务列表的活跃任务数（running / lost），>0 时触发 R1/R7 保护禁用修复。 */
  runningJobsCount?: number;
  /** 可选：远端 SSH target 别名候选列表。 */
  targetOptions?: string[];
  onError?: (caught: unknown) => void;
  onClose?: () => void;
};

type CheckGroupKey = "error" | "warn" | "ok";

const CHECK_LABELS: Record<string, string> = {
  python_version: "Python 运行环境",
  workspace_ready: "工作区目录结构",
  hardware_accelerator: "计算硬件与磁盘空间",
  train_engine: "训练引擎可用性",
  model_cache: "模型下载与缓存目录",
  podman: "容器运行时（Podman）",
  ssh: "SSH 客户端",
  tool_uv: "uv 包管理工具",
  tool_git: "Git 版本控制",
  container_runtime: "容器运行时",
  remote_target: "远程目标登记",
  remote_host_key: "远程主机指纹",
  remote_ssh: "远程 SSH 连通性",
  remote_gpu: "远程 GPU 环境",
  remote_agent: "远程 Agent 服务",
};

function classifyCheck(check: DoctorCheck): CheckGroupKey {
  if (!check.ok && check.severity === "error") return "error";
  if (!check.ok || check.severity === "warn") return "warn";
  return "ok";
}

function checkTitle(id: string): string {
  return CHECK_LABELS[id] ?? id;
}

function severityLabel(group: CheckGroupKey): string {
  if (group === "error") return "异常";
  if (group === "warn") return "警告";
  return "通过";
}

type CopyStatus = {
  id: string;
  ok: boolean;
} | null;

type CheckCardProps = {
  check: DoctorCheck;
  group: CheckGroupKey;
  copyStatus: CopyStatus;
  onCopy: (id: string, cmd: string) => void;
};

function CheckCard({ check, group, copyStatus, onCopy }: CheckCardProps) {
  const isThisCopy = copyStatus?.id === check.id;
  return (
    <div className={`doctor-item ${group}`}>
      <div className="doctor-item-head">
        {group === "ok" ? (
          <CheckCircleIcon size={16} />
        ) : group === "warn" ? (
          <AlertTriangleIcon size={16} />
        ) : (
          <XCircleIcon size={16} />
        )}
        <strong>{checkTitle(check.id)}</strong>
        <code className="mono muted">{check.id}</code>
        <span className={`badge ${group === "ok" ? "ok" : group === "warn" ? "warn" : "bad"}`}>
          {severityLabel(group)}
        </span>
        {!check.ok ? (
          <span className={check.auto_fixable ? "badge ok-soft" : "badge"}>
            {check.auto_fixable ? "可白名单自动修复" : "需手动处理"}
          </span>
        ) : null}
      </div>
      <p className="doctor-item-detail">{check.detail}</p>
      {check.fix_cmd ? (
        <div className="doctor-fix-row">
          <span className="field-hint">建议命令：</span>
          <code className="cli doctor-fix-cmd">{check.fix_cmd}</code>
          <button
            type="button"
            className="icon-btn"
            onClick={() => onCopy(check.id, check.fix_cmd)}
          >
            <CopyIcon size={13} />{" "}
            {isThisCopy ? (copyStatus.ok ? "已复制" : "复制失败") : "复制"}
          </button>
          {isThisCopy && !copyStatus.ok ? (
            <span className="field-error">请手动选中命令复制</span>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

type CheckGroupProps = {
  title: string;
  group: CheckGroupKey;
  items: DoctorCheck[];
  copyStatus: CopyStatus;
  onCopy: (id: string, cmd: string) => void;
};

function CheckGroup({ title, group, items, copyStatus, onCopy }: CheckGroupProps) {
  if (items.length === 0) return null;
  return (
    <div className="doctor-group">
      <h2>
        {title}（{items.length}）
      </h2>
      <div className="doctor-list">
        {items.map((check) => (
          <CheckCard
            key={check.id}
            check={check}
            group={group}
            copyStatus={copyStatus}
            onCopy={onCopy}
          />
        ))}
      </div>
    </div>
  );
}

function legacyCopyText(text: string): boolean {
  if (typeof document === "undefined" || !document.body) return false;
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.readOnly = true;
  textarea.setAttribute("aria-hidden", "true");
  textarea.style.position = "fixed";
  textarea.style.left = "-9999px";
  textarea.style.top = "0";
  document.body.appendChild(textarea);
  try {
    textarea.focus();
    textarea.select();
    return document.execCommand("copy");
  } catch {
    return false;
  } finally {
    document.body.removeChild(textarea);
  }
}

/** 环境体检与受 R1/R4/R7 保护的白名单修复面板。 */
export function DoctorPanel({
  token,
  runningJobsCount = 0,
  targetOptions = [],
  onError,
  onClose,
}: DoctorPanelProps) {
  const [targetInput, setTargetInput] = useState("");
  const [activeTarget, setActiveTarget] = useState("");
  const [report, setReport] = useState<DoctorReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [fixing, setFixing] = useState(false);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [fixResult, setFixResult] = useState<DoctorFixResult | null>(null);
  const [blockedDetail, setBlockedDetail] = useState<string | null>(null);
  const [copyStatus, setCopyStatus] = useState<CopyStatus>(null);
  const fixKeyRef = useRef<{ signature: string; key: string } | null>(null);
  const mountedRef = useRef(true);
  const doctorEpochRef = useRef(0);
  const fixEpochRef = useRef(0);
  const copyTimerRef = useRef<number | null>(null);
  const runningJobsCountRef = useRef(runningJobsCount);
  runningJobsCountRef.current = runningJobsCount;
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      doctorEpochRef.current += 1;
      fixEpochRef.current += 1;
      if (copyTimerRef.current !== null) {
        globalThis.clearTimeout(copyTimerRef.current);
        copyTimerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (runningJobsCount === 0 && (report?.running_jobs_count ?? 0) === 0) {
      setBlockedDetail(null);
    }
  }, [runningJobsCount, report?.running_jobs_count]);

  const runDoctor = useCallback(
    async (target: string) => {
      const epoch = doctorEpochRef.current + 1;
      doctorEpochRef.current = epoch;
      setLoading(true);
      setError(null);
      try {
        const nextReport = await getDoctor(token, target || undefined);
        if (!mountedRef.current || doctorEpochRef.current !== epoch) return;
        setReport(nextReport);
        setConfirmOpen(false);
        if (runningJobsCountRef.current === 0 && (nextReport.running_jobs_count ?? 0) === 0) {
          setBlockedDetail(null);
        }
      } catch (caught) {
        if (!mountedRef.current || doctorEpochRef.current !== epoch) return;
        setError(caught);
        onErrorRef.current?.(caught);
      } finally {
        if (mountedRef.current && doctorEpochRef.current === epoch) {
          setLoading(false);
        }
      }
    },
    [token],
  );

  useEffect(() => {
    void runDoctor(activeTarget);
  }, [activeTarget, runDoctor]);

  async function handleTargetSubmit(event: FormEvent): Promise<void> {
    event.preventDefault();
    const cleaned = targetInput.trim();
    setFixResult(null);
    if (cleaned === activeTarget) {
      await runDoctor(cleaned);
    } else {
      setActiveTarget(cleaned);
    }
  }

  async function handleConfirmFix(): Promise<void> {
    const targetAtSubmit = activeTarget;
    const payload = { confirm: true, target: targetAtSubmit || undefined };
    const signature = JSON.stringify(payload);
    if (!fixKeyRef.current || fixKeyRef.current.signature !== signature) {
      fixKeyRef.current = { signature, key: newIdempotencyKey() };
    }
    const epoch = fixEpochRef.current + 1;
    fixEpochRef.current = epoch;
    setFixing(true);
    setError(null);
    setFixResult(null);
    try {
      const result = await fixDoctor(token, payload, fixKeyRef.current.key);
      if (!mountedRef.current || fixEpochRef.current !== epoch) return;
      fixKeyRef.current = null;
      setFixResult(result);
      setConfirmOpen(false);
      await runDoctor(targetAtSubmit);
    } catch (caught) {
      if (!mountedRef.current || fixEpochRef.current !== epoch) return;
      setError(caught);
      onErrorRef.current?.(caught);
      if (caught instanceof ApiError && caught.code === EXIT_CODE_CONCURRENT) {
        setBlockedDetail(caught.detail);
        setConfirmOpen(false);
      }
    } finally {
      if (mountedRef.current && fixEpochRef.current === epoch) {
        setFixing(false);
      }
    }
  }

  function recordCopyResult(id: string, ok: boolean): void {
    if (!mountedRef.current) return;
    if (copyTimerRef.current !== null) {
      globalThis.clearTimeout(copyTimerRef.current);
    }
    setCopyStatus({ id, ok });
    copyTimerRef.current = globalThis.setTimeout(() => {
      copyTimerRef.current = null;
      if (mountedRef.current) {
        setCopyStatus((current) => (current?.id === id ? null : current));
      }
    }, ok ? 1600 : 2800);
  }

  function handleCopy(id: string, cmd: string): void {
    const clipboard = globalThis.navigator?.clipboard;
    if (clipboard && typeof clipboard.writeText === "function") {
      void clipboard.writeText(cmd).then(
        () => recordCopyResult(id, true),
        () => recordCopyResult(id, legacyCopyText(cmd)),
      );
      return;
    }
    recordCopyResult(id, legacyCopyText(cmd));
  }

  const grouped: Record<CheckGroupKey, DoctorCheck[]> = { error: [], warn: [], ok: [] };
  for (const check of report?.checks ?? []) {
    grouped[classifyCheck(check)].push(check);
  }
  const planCount = report?.plan.length ?? 0;
  const effectiveRunningJobs = Math.max(runningJobsCount, report?.running_jobs_count ?? 0);
  const runningBlocked = effectiveRunningJobs > 0 || blockedDetail !== null;
  const appliedFailedCount =
    fixResult?.applied.filter((entry) => entry.exit_code !== 0).length ?? 0;
  const isAuditCopied = copyStatus?.id === "audit_ref";

  return (
    <div className="doctor-view">
      <div className="view-head">
        <div>
          <h1>
            <StethoscopeIcon size={18} /> 环境体检
          </h1>
          <p>只读诊断本地运行环境与可选远端 SSH 目标；自动修复仅作用于工作区白名单目录。</p>
        </div>
        <div className="row-actions">
          <button
            type="button"
            className="icon-btn"
            onClick={() => void runDoctor(activeTarget)}
            disabled={loading || fixing}
          >
            <RefreshIcon size={14} /> 重新体检
          </button>
          {onClose ? (
            <button type="button" onClick={onClose} disabled={fixing}>
              返回
            </button>
          ) : null}
        </div>
      </div>

      <form className="doctor-target-bar" onSubmit={(event) => void handleTargetSubmit(event)}>
        <div className="form-field doctor-target-field">
          <label htmlFor="doctor-target-input">远端 SSH 目标别名（可选）</label>
          <input
            id="doctor-target-input"
            type="text"
            list="doctor-target-options"
            placeholder="留空仅检查本机，例如：gpu-a100"
            value={targetInput}
            onChange={(event) => setTargetInput(event.target.value)}
            disabled={loading || fixing}
          />
          {targetOptions.length > 0 ? (
            <datalist id="doctor-target-options">
              {targetOptions.map((alias) => (
                <option key={alias} value={alias} />
              ))}
            </datalist>
          ) : null}
        </div>
        <button type="submit" disabled={loading || fixing}>
          检查环境
        </button>
        {activeTarget ? (
          <button
            type="button"
            disabled={loading || fixing}
            onClick={() => {
              setTargetInput("");
              setActiveTarget("");
              setFixResult(null);
            }}
          >
            切回本机
          </button>
        ) : null}
      </form>

      {runningBlocked ? (
        <div className="notice">
          <strong>R1/R7 运行中任务保护已生效：</strong>
          {effectiveRunningJobs > 0
            ? `当前检测到 ${effectiveRunningJobs} 个运行中或失联未落终态的任务，为避免干扰在跑训练/评测进程，一键修复已禁用。`
            : `服务端检测到活跃任务（${blockedDetail}），已阻止修复；请等待任务结束或先停止任务后再试。`}
        </div>
      ) : null}

      {error !== null ? <FriendlyErrorBanner error={error} /> : null}

      {fixResult ? (
        <div className={appliedFailedCount > 0 ? "notice" : "doctor-ok-banner"}>
          <strong>
            {appliedFailedCount > 0
              ? `修复已执行（${appliedFailedCount} 项返回非零退出码）`
              : `已完成 ${fixResult.applied.length} 项白名单修复并刷新体检结果`}
          </strong>
          {fixResult.audit_ref ? (
            <div className="doctor-fix-row small">
              <span>审计记录：</span>
              <code className="cli">{fixResult.audit_ref}</code>
              <button
                type="button"
                className="icon-btn"
                onClick={() => handleCopy("audit_ref", fixResult.audit_ref)}
              >
                <CopyIcon size={13} />{" "}
                {isAuditCopied ? (copyStatus.ok ? "已复制" : "复制失败") : "复制"}
              </button>
              {isAuditCopied && !copyStatus.ok ? (
                <span className="field-error">请手动选中路径复制</span>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : null}

      {report ? (
        <>
          <div className="doctor-summary">
            <span className="badge ok">
              <CheckCircleIcon size={13} /> 通过 {grouped.ok.length}
            </span>
            <span className="badge warn">
              <AlertTriangleIcon size={13} /> 警告 {grouped.warn.length}
            </span>
            <span className="badge bad">
              <XCircleIcon size={13} /> 异常 {grouped.error.length}
            </span>
            {report.target ? <span className="chip">远端目标：{report.target}</span> : null}
          </div>

          <div className="doctor-fix-bar">
            <div className="doctor-plan-block">
              <strong>白名单自动修复计划</strong>
              {planCount > 0 ? (
                <ul className="doctor-plan-list">
                  {report.plan.map((item) => (
                    <li key={`${item.check_id}:${item.relative || item.target}`}>
                      {item.description || item.action}
                      {item.relative ? (
                        <>
                          {" "}
                          <code className="mono">({item.relative})</code>
                        </>
                      ) : null}
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="muted small">当前没有需要自动修复的白名单项。</p>
              )}
            </div>
            {planCount > 0 ? (
              <button
                type="button"
                className="primary-btn"
                disabled={runningBlocked || loading || fixing || confirmOpen}
                onClick={() => setConfirmOpen(true)}
              >
                {fixing ? "正在修复…" : `一键修复白名单项（${planCount}）`}
              </button>
            ) : null}
          </div>

          {confirmOpen && planCount > 0 ? (
            <div className="confirm-inline" role="region" aria-label="R4 修复确认">
              <p className="confirm-inline-title">
                <AlertTriangleIcon size={15} /> 请确认执行白名单环境修复（R4 审批）
              </p>
              <p className="small">
                将按上述计划修复 <strong>{planCount}</strong> 个工作区目录/缓存项，并将本次确认记录写入{" "}
                <code className="mono">agent/audit/doctor.jsonl</code>。不会触碰系统 Python、显卡驱动或 SSH 指纹文件。
              </p>
              <div className="confirm-inline-actions">
                <button
                  type="button"
                  className="primary-btn"
                  disabled={fixing || runningBlocked}
                  onClick={() => void handleConfirmFix()}
                >
                  {fixing ? "正在执行并复检…" : "确认并执行修复"}
                </button>
                <button type="button" disabled={fixing} onClick={() => setConfirmOpen(false)}>
                  取消
                </button>
              </div>
            </div>
          ) : null}

          <CheckGroup
            title="需要处理（异常）"
            group="error"
            items={grouped.error}
            copyStatus={copyStatus}
            onCopy={handleCopy}
          />
          <CheckGroup
            title="建议关注（警告）"
            group="warn"
            items={grouped.warn}
            copyStatus={copyStatus}
            onCopy={handleCopy}
          />
          <CheckGroup
            title="检查通过"
            group="ok"
            items={grouped.ok}
            copyStatus={copyStatus}
            onCopy={handleCopy}
          />
        </>
      ) : loading ? (
        <div className="empty">正在执行只读环境体检…</div>
      ) : null}
    </div>
  );
}
