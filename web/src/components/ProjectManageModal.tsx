import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  cleanCheckpoints,
  cloneProject,
  getProjectDisk,
  listTrash,
  newIdempotencyKey,
  purgeTrash,
  renameProject,
  restoreTrash,
  trashProject,
  type ProjectDiskUsage,
  type ProjectSummary,
  type TrashItem,
} from "../lib/api";
import { suggestSlugFromDisplayName } from "../lib/domain_ui";
import { formatBytes } from "../lib/format";
import { PROJECT_NAME_RE } from "../lib/validation";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import {
  AlertTriangleIcon,
  CopyIcon,
  HardDriveIcon,
  PencilIcon,
  RefreshIcon,
  RotateCcwIcon,
  TrashIcon,
  XIcon,
} from "./Icons";

export type ProjectManageTab = "rename" | "clone" | "disk" | "trash";

export type ProjectManageModalProps = {
  token: string;
  /** 正在管理的目标工程；仅浏览回收站时可不传或传 null。 */
  project?: ProjectSummary | null;
  initialTab?: ProjectManageTab;
  /** 发生重命名、克隆、移入回收站、恢复或彻底删除后通知父级刷新。 */
  onChanged?: (nextSelectedProject?: string | null) => void;
  onClose: () => void;
};

const MAX_DISPLAY_NAME_LEN = 80;
const DISK_CATEGORY_LABELS: Record<string, string> = {
  datasets: "数据集",
  artifacts: "模型与产物",
  experiments: "实验记录",
  distill: "蒸馏产出",
  reports: "报告文件",
  other: "其他文件",
};

function hasControlChars(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
}

type RenameTabProps = {
  token: string;
  project: ProjectSummary;
  onChanged?: (nextSelectedProject?: string | null) => void;
  onBusyChange?: (busy: boolean) => void;
};

function RenameTab({ token, project, onChanged, onBusyChange }: RenameTabProps) {
  const [displayName, setDisplayName] = useState(project.display_name ?? "");
  const dirtyRef = useRef(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [success, setSuccess] = useState<string | null>(null);
  const keyRef = useRef<{ signature: string; key: string } | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    setDisplayName(project.display_name ?? "");
    dirtyRef.current = false;
    setError(null);
    setSuccess(null);
    keyRef.current = null;
  }, [project.name]);

  useEffect(() => {
    if (!dirtyRef.current) {
      setDisplayName(project.display_name ?? "");
    }
  }, [project.display_name]);

  useEffect(() => {
    onBusyChange?.(busy);
    return () => onBusyChange?.(false);
  }, [busy, onBusyChange]);

  const trimmed = displayName.trim();
  const invalidReason =
    trimmed.length === 0
      ? "显示名不能为空白。"
      : displayName.length > MAX_DISPLAY_NAME_LEN
        ? `显示名长度不能超过 ${MAX_DISPLAY_NAME_LEN} 个字符。`
        : hasControlChars(displayName)
          ? "显示名不能包含控制字符或换行。"
          : null;

  async function handleSubmit(event: FormEvent): Promise<void> {
    event.preventDefault();
    if (invalidReason) return;
    const signature = JSON.stringify({ name: project.name, display_name: trimmed });
    if (!keyRef.current || keyRef.current.signature !== signature) {
      keyRef.current = { signature, key: newIdempotencyKey() };
    }
    setBusy(true);
    setError(null);
    setSuccess(null);
    try {
      const result = await renameProject(project.name, trimmed, token, keyRef.current.key);
      if (!mountedRef.current) return;
      keyRef.current = null;
      setDisplayName(result.display_name);
      dirtyRef.current = false;
      setSuccess(
        `已更新显示名为「${result.display_name}」，slug 仍为 ${result.name}${
          result.audit_ref ? `（审计：${result.audit_ref}）` : ""
        }`,
      );
      onChanged?.(undefined);
    } catch (caught) {
      if (!mountedRef.current) return;
      setError(caught);
    } finally {
      if (mountedRef.current) {
        setBusy(false);
      }
    }
  }

  return (
    <form className="modal-section-card" onSubmit={(event) => void handleSubmit(event)}>
      <h4>重命名显示名</h4>
      <p className="muted small">
        仅修改中文显示名，内部目录与 slug（<code className="mono">{project.name}</code>
        ）保持不变，确保脚本、实验记录与 Git 历史零漂移。
      </p>
      <div className="form-field compact">
        <label htmlFor="manage-rename-display">中文显示名</label>
        <input
          id="manage-rename-display"
          type="text"
          maxLength={MAX_DISPLAY_NAME_LEN}
          placeholder="例如：客服售后问答机器人"
          value={displayName}
          onChange={(event) => {
            dirtyRef.current = true;
            setDisplayName(event.target.value);
          }}
          disabled={busy}
        />
        {invalidReason ? <span className="field-error">{invalidReason}</span> : null}
      </div>
      {project.goal ? (
        <div className="form-field compact">
          <span className="small">
            <strong>当前任务目标（只读）</strong>
          </span>
          <div className="settings-readonly-box">
            <span className="small">{project.goal}</span>
          </div>
          <span className="field-hint">
            重命名接口仅变更显示名；如需调整训练目标，请在对话或项目 Spec 中修改。
          </span>
        </div>
      ) : null}
      <div className="confirm-inline-actions">
        <button type="submit" className="primary-btn" disabled={busy || invalidReason !== null}>
          {busy ? "正在保存…" : "保存显示名"}
        </button>
      </div>
      {success ? <div className="doctor-ok-banner small modal-inline-status">{success}</div> : null}
      {error !== null ? <FriendlyErrorBanner error={error} /> : null}
    </form>
  );
}

type CloneTabProps = {
  token: string;
  project: ProjectSummary;
  onChanged?: (nextSelectedProject?: string | null) => void;
  onBusyChange?: (busy: boolean) => void;
};

function CloneTab({ token, project, onChanged, onBusyChange }: CloneTabProps) {
  const defaultDisplay = `${project.display_name || project.name} 副本`.slice(
    0,
    MAX_DISPLAY_NAME_LEN,
  );
  const [displayName, setDisplayName] = useState(defaultDisplay);
  const [slug, setSlug] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [success, setSuccess] = useState<string | null>(null);
  const keyRef = useRef<{ signature: string; key: string } | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    setDisplayName(
      `${project.display_name || project.name} 副本`.slice(0, MAX_DISPLAY_NAME_LEN),
    );
    setSlug("");
    setError(null);
    setSuccess(null);
    keyRef.current = null;
  }, [project.name]);

  useEffect(() => {
    onBusyChange?.(busy);
    return () => onBusyChange?.(false);
  }, [busy, onBusyChange]);

  const trimmedSlug = slug.trim();
  const trimmedDisplay = displayName.trim();
  const suggested = suggestSlugFromDisplayName(trimmedDisplay);
  const slugInvalid = trimmedSlug !== "" && !PROJECT_NAME_RE.test(trimmedSlug);
  const displayInvalid =
    displayName.length > MAX_DISPLAY_NAME_LEN || hasControlChars(displayName);

  async function handleClone(event: FormEvent): Promise<void> {
    event.preventDefault();
    if (slugInvalid || displayInvalid) return;
    const payload = {
      name: trimmedSlug || null,
      display_name: trimmedDisplay || null,
    };
    const signature = JSON.stringify({ source: project.name, ...payload });
    if (!keyRef.current || keyRef.current.signature !== signature) {
      keyRef.current = { signature, key: newIdempotencyKey() };
    }
    setBusy(true);
    setError(null);
    setSuccess(null);
    try {
      const result = await cloneProject(project.name, payload, token, keyRef.current.key);
      if (!mountedRef.current) return;
      keyRef.current = null;
      setSuccess(
        `已克隆新工程「${result.display_name || result.name}」（slug：${result.name}）${
          result.audit_ref ? `；审计：${result.audit_ref}` : ""
        }`,
      );
      onChanged?.(result.name);
    } catch (caught) {
      if (!mountedRef.current) return;
      setError(caught);
    } finally {
      if (mountedRef.current) {
        setBusy(false);
      }
    }
  }

  return (
    <form className="modal-section-card" onSubmit={(event) => void handleClone(event)}>
      <h4>复制项目配置</h4>
      <p className="muted small">
        仅复制 Spec 清单、配置文件与自定义代码，<strong>不会复制</strong>大体积数据集、模型权重与{" "}
        <code className="mono">.git</code> 历史；新工程会独立初始化仓库与编辑基线。
      </p>
      <div className="form-field compact">
        <label htmlFor="manage-clone-display">新工程显示名（可选）</label>
        <input
          id="manage-clone-display"
          type="text"
          maxLength={MAX_DISPLAY_NAME_LEN}
          placeholder="留空自动追加「副本」"
          value={displayName}
          onChange={(event) => setDisplayName(event.target.value)}
          disabled={busy}
        />
        {displayInvalid ? (
          <span className="field-error">显示名不能包含控制字符或超过 {MAX_DISPLAY_NAME_LEN} 字符。</span>
        ) : null}
      </div>
      <div className="form-field compact">
        <label htmlFor="manage-clone-slug">新工程 slug（可选）</label>
        <input
          id="manage-clone-slug"
          type="text"
          maxLength={39}
          placeholder={suggested ? `留空自动派生（建议 ${suggested}）` : "留空由系统自动派生"}
          value={slug}
          onChange={(event) => setSlug(event.target.value)}
          disabled={busy}
        />
        {slugInvalid ? (
          <span className="field-error">
            格式不合法：须以小写字母开头，2–39 位，仅含小写字母、数字和连字符 -
          </span>
        ) : (
          <span className="field-hint">
            留空时系统会基于显示名自动生成不冲突的英文标识。
          </span>
        )}
      </div>
      <div className="confirm-inline-actions">
        <button type="submit" className="primary-btn" disabled={busy || slugInvalid || displayInvalid}>
          {busy ? "正在克隆…" : "克隆项目配置"}
        </button>
      </div>
      {success ? <div className="doctor-ok-banner small modal-inline-status">{success}</div> : null}
      {error !== null ? <FriendlyErrorBanner error={error} /> : null}
    </form>
  );
}

type DiskTabProps = {
  token: string;
  project: ProjectSummary;
  onBusyChange?: (busy: boolean) => void;
};

function DiskTab({ token, project, onBusyChange }: DiskTabProps) {
  const [disk, setDisk] = useState<ProjectDiskUsage | null>(null);
  const [loading, setLoading] = useState(true);
  const [cleaning, setCleaning] = useState(false);
  const [keepResumable, setKeepResumable] = useState(true);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [message, setMessage] = useState<string | null>(null);
  const cleanKeyRef = useRef<{ signature: string; key: string } | null>(null);
  const mountedRef = useRef(true);
  const diskEpochRef = useRef(0);
  const cleanEpochRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      diskEpochRef.current += 1;
      cleanEpochRef.current += 1;
    };
  }, []);

  useEffect(() => {
    setDisk(null);
    setConfirmOpen(false);
    setError(null);
    setMessage(null);
    setKeepResumable(true);
    cleanKeyRef.current = null;
  }, [project.name]);

  useEffect(() => {
    onBusyChange?.(cleaning);
    return () => onBusyChange?.(false);
  }, [cleaning, onBusyChange]);

  const loadDisk = useCallback(async () => {
    const epoch = diskEpochRef.current + 1;
    diskEpochRef.current = epoch;
    setLoading(true);
    setError(null);
    try {
      const next = await getProjectDisk(project.name, token);
      if (!mountedRef.current || diskEpochRef.current !== epoch) return;
      setDisk(next);
    } catch (caught) {
      if (!mountedRef.current || diskEpochRef.current !== epoch) return;
      setError(caught);
    } finally {
      if (mountedRef.current && diskEpochRef.current === epoch) {
        setLoading(false);
      }
    }
  }, [project.name, token]);

  useEffect(() => {
    void loadDisk();
  }, [loadDisk]);

  async function handleClean(): Promise<void> {
    const payload = { confirm: true, keep_latest_resumable: keepResumable };
    const signature = JSON.stringify({ name: project.name, ...payload });
    if (!cleanKeyRef.current || cleanKeyRef.current.signature !== signature) {
      cleanKeyRef.current = { signature, key: newIdempotencyKey() };
    }
    const epoch = cleanEpochRef.current + 1;
    cleanEpochRef.current = epoch;
    setCleaning(true);
    setError(null);
    setMessage(null);
    try {
      const result = await cleanCheckpoints(
        project.name,
        payload,
        token,
        cleanKeyRef.current.key,
      );
      if (!mountedRef.current || cleanEpochRef.current !== epoch) return;
      cleanKeyRef.current = null;
      setConfirmOpen(false);
      setMessage(
        `已清理 ${result.removed_count} 个 checkpoint，释放 ${formatBytes(result.freed_bytes)}${
          result.audit_ref ? `（审计：${result.audit_ref}）` : ""
        }`,
      );
      await loadDisk();
    } catch (caught) {
      if (!mountedRef.current || cleanEpochRef.current !== epoch) return;
      setError(caught);
    } finally {
      if (mountedRef.current && cleanEpochRef.current === epoch) {
        setCleaning(false);
      }
    }
  }

  const maxBytes = Math.max(disk?.total_bytes ?? 0, 1);
  const categoryEntries = Object.entries(disk?.categories ?? {});
  const protectedBytes = disk
    ? disk.protected_checkpoints.reduce((sum, item) => sum + item.bytes, 0)
    : 0;
  const removableBytes = disk
    ? disk.cleanable_checkpoint_bytes + (keepResumable ? 0 : protectedBytes)
    : 0;
  const removableCount = disk
    ? disk.cleanable_checkpoints.length +
      (keepResumable ? 0 : disk.protected_checkpoints.length)
    : 0;

  return (
    <div className="modal-section-card">
      <div className="modal-section-head">
        <h4>磁盘占用与历史 checkpoint 清理</h4>
        <button type="button" className="icon-btn" onClick={() => void loadDisk()} disabled={loading || cleaning}>
          <RefreshIcon size={13} /> 刷新统计
        </button>
      </div>

      {error !== null ? <FriendlyErrorBanner error={error} /> : null}
      {message ? <div className="doctor-ok-banner small modal-inline-status">{message}</div> : null}

      {loading && !disk ? (
        <p className="muted small">正在统计目录体积…</p>
      ) : disk ? (
        <>
          <div className="disk-summary">
            <div className="disk-stat">
              <div className="disk-stat-label">工程总占用</div>
              <div className="disk-stat-value">{formatBytes(disk.total_bytes)}</div>
            </div>
            <div className="disk-stat">
              <div className="disk-stat-label">Checkpoint 总计</div>
              <div className="disk-stat-value">{formatBytes(disk.checkpoints_bytes)}</div>
            </div>
            <div className="disk-stat">
              <div className="disk-stat-label">
                {keepResumable ? "默认可清理空间（保留 R8）" : "本次可清理空间（含 R8）"}
              </div>
              <div className="disk-stat-value">{formatBytes(removableBytes)}</div>
            </div>
          </div>

          <div className="disk-bars">
            {categoryEntries.map(([key, bytes]) => {
              const pct = bytes > 0 ? Math.max(2, Math.round((bytes / maxBytes) * 100)) : 0;
              return (
                <div key={key} className="disk-bar-row">
                  <span className="muted">{DISK_CATEGORY_LABELS[key] ?? key}</span>
                  <div className="disk-bar-track">
                    <div className="disk-bar-fill" style={{ width: `${pct}%` }} />
                  </div>
                  <span className="mono">{formatBytes(bytes)}</span>
                </div>
              );
            })}
          </div>

          <label className="settings-checkbox-row">
            <input
              type="checkbox"
              checked={keepResumable}
              onChange={(event) => setKeepResumable(event.target.checked)}
              disabled={cleaning}
            />
            <span>保留失败实验最新可恢复的 checkpoint（R8 默认保护）</span>
          </label>
          {!keepResumable ? (
            <div className="notice small">
              取消 R8 保护后，失败实验的最新断点也会一并删除，之后将无法从断点续训。
            </div>
          ) : null}

          {disk.protected_checkpoints.length > 0 ? (
            <div className="checkpoint-list">
              {disk.protected_checkpoints.map((item) => (
                <div key={item.path} className="checkpoint-item">
                  <code className="mono">{item.path}</code>
                  <div className="trash-item-actions">
                    <span className={keepResumable ? "badge ok" : "badge bad"}>
                      {keepResumable ? "R8 保护保留" : "将被清理"}
                    </span>
                    <span className="mono small muted">{formatBytes(item.bytes)}</span>
                  </div>
                </div>
              ))}
            </div>
          ) : null}

          {disk.cleanable_checkpoints.length > 0 ? (
            <div className="checkpoint-list">
              {disk.cleanable_checkpoints.map((item) => (
                <div key={item.path} className="checkpoint-item">
                  <code className="mono">{item.path}</code>
                  <div className="trash-item-actions">
                    <span className="badge warn">可清理</span>
                    <span className="mono small muted">{formatBytes(item.bytes)}</span>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="muted small modal-inline-status">当前没有多余的可清理 checkpoint。</p>
          )}

          {removableCount > 0 ? (
            <div className="confirm-inline-actions">
              <button
                type="button"
                className="danger"
                disabled={cleaning || confirmOpen}
                onClick={() => setConfirmOpen(true)}
              >
                清理历史 checkpoint（{removableCount} 项 · {formatBytes(removableBytes)}）
              </button>
            </div>
          ) : null}

          {confirmOpen ? (
            <div className="confirm-inline" role="region" aria-label="确认清理 checkpoint">
              <p className="confirm-inline-title">
                <AlertTriangleIcon size={15} /> 请确认清理历史 checkpoint（R4）
              </p>
              <p className="small">
                即将删除 <strong>{removableCount}</strong> 个非符号链接断点目录（预计释放{" "}
                <strong>{formatBytes(removableBytes)}</strong>）；
                {keepResumable ? "已保留失败实验最新可恢复断点。" : "已关闭 R8 保护，相关续训断点也会删除。"}
                若当前有任务在运行（R1/R6），服务端会拒绝执行。
              </p>
              <div className="confirm-inline-actions">
                <button
                  type="button"
                  className="danger"
                  disabled={cleaning}
                  onClick={() => void handleClean()}
                >
                  {cleaning ? "正在清理…" : "确认清理"}
                </button>
                <button type="button" disabled={cleaning} onClick={() => setConfirmOpen(false)}>
                  取消
                </button>
              </div>
            </div>
          ) : null}
        </>
      ) : null}
    </div>
  );
}

type TrashTabProps = {
  token: string;
  project?: ProjectSummary | null;
  onChanged?: (nextSelectedProject?: string | null) => void;
  onBusyChange?: (busy: boolean) => void;
};

function TrashTab({ token, project, onChanged, onBusyChange }: TrashTabProps) {
  const [items, setItems] = useState<TrashItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [trashConfirmOpen, setTrashConfirmOpen] = useState(false);
  const [purgeTargetId, setPurgeTargetId] = useState<string | null>(null);
  const [purgeSlugInput, setPurgeSlugInput] = useState("");
  const [error, setError] = useState<unknown>(null);
  const [message, setMessage] = useState<string | null>(null);
  const mountedRef = useRef(true);
  const trashEpochRef = useRef(0);
  const prevProjectNameRef = useRef<string | undefined>(project?.name);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      trashEpochRef.current += 1;
    };
  }, []);

  useEffect(() => {
    const prevName = prevProjectNameRef.current;
    const nextName = project?.name;
    prevProjectNameRef.current = nextName;
    if (prevName !== nextName) {
      setTrashConfirmOpen(false);
      if (prevName !== undefined && nextName !== undefined) {
        setPurgeTargetId(null);
        setPurgeSlugInput("");
        setError(null);
        setMessage(null);
      }
    }
  }, [project?.name]);

  useEffect(() => {
    onBusyChange?.(busyId !== null);
    return () => onBusyChange?.(false);
  }, [busyId, onBusyChange]);

  const loadTrash = useCallback(async () => {
    const epoch = trashEpochRef.current + 1;
    trashEpochRef.current = epoch;
    setLoading(true);
    setError(null);
    try {
      const next = await listTrash(token);
      if (!mountedRef.current || trashEpochRef.current !== epoch) return;
      setItems(next);
    } catch (caught) {
      if (!mountedRef.current || trashEpochRef.current !== epoch) return;
      setError(caught);
    } finally {
      if (mountedRef.current && trashEpochRef.current === epoch) {
        setLoading(false);
      }
    }
  }, [token]);

  useEffect(() => {
    void loadTrash();
  }, [loadTrash]);

  async function handleMoveToTrash(): Promise<void> {
    if (!project) return;
    setBusyId(`trash:${project.name}`);
    setError(null);
    setMessage(null);
    try {
      const result = await trashProject(project.name, true, token);
      if (!mountedRef.current) return;
      setTrashConfirmOpen(false);
      setMessage(
        `已将「${result.display_name || result.name}」移入回收站（${result.trash_id}，归档任务 ${result.archived_jobs} 条、会话 ${result.archived_conversations} 条）。`,
      );
      await loadTrash();
      if (!mountedRef.current) return;
      onChanged?.(null);
    } catch (caught) {
      if (!mountedRef.current) return;
      setError(caught);
    } finally {
      if (mountedRef.current) {
        setBusyId(null);
      }
    }
  }

  async function handleRestore(item: TrashItem): Promise<void> {
    setBusyId(item.trash_id);
    setError(null);
    setMessage(null);
    try {
      const result = await restoreTrash(item.trash_id, token);
      if (!mountedRef.current) return;
      if (purgeTargetId === item.trash_id) {
        setPurgeTargetId(null);
        setPurgeSlugInput("");
      }
      setMessage(
        `已从回收站恢复「${result.display_name || result.name}」（slug：${result.name}）。`,
      );
      await loadTrash();
      if (!mountedRef.current) return;
      onChanged?.(result.name);
    } catch (caught) {
      if (!mountedRef.current) return;
      setError(caught);
    } finally {
      if (mountedRef.current) {
        setBusyId(null);
      }
    }
  }

  async function handlePurge(item: TrashItem): Promise<void> {
    if (purgeSlugInput.trim() !== item.name) return;
    setBusyId(item.trash_id);
    setError(null);
    setMessage(null);
    try {
      const result = await purgeTrash(item.trash_id, true, token);
      if (!mountedRef.current) return;
      setPurgeTargetId(null);
      setPurgeSlugInput("");
      setMessage(
        `已彻底删除 ${result.name}（${result.trash_id}），清理幂等记录 ${result.cleared_idempotency} 条；只增审计与训练信号已永久保留。`,
      );
      await loadTrash();
      if (!mountedRef.current) return;
      onChanged?.();
    } catch (caught) {
      if (!mountedRef.current) return;
      setError(caught);
    } finally {
      if (mountedRef.current) {
        setBusyId(null);
      }
    }
  }

  const anyBusy = busyId !== null;

  return (
    <div className="trash-panel">
      {project ? (
        <div className="modal-section-card">
          <h4>移入回收站（第一阶段）</h4>
          <p className="muted small">
            将工程 <code className="mono">{project.name}</code>{" "}
            移入回收站并归档相关任务与会话，随时可从下方列表恢复；若存在在跑任务（R1/R6）会被拒绝。
          </p>
          <div className="confirm-inline-actions">
            <button
              type="button"
              className="danger"
              disabled={anyBusy || trashConfirmOpen}
              onClick={() => setTrashConfirmOpen(true)}
            >
              <TrashIcon size={14} /> 将当前工程移入回收站
            </button>
          </div>
          {trashConfirmOpen ? (
            <div className="confirm-inline" role="region" aria-label="确认移入回收站">
              <p className="confirm-inline-title">
                <AlertTriangleIcon size={15} /> 确认将「{project.display_name || project.name}」移入回收站？
              </p>
              <p className="small">
                该工程会从侧边栏隐藏，但在回收站执行「彻底删除」前仍可完整恢复。
              </p>
              <div className="confirm-inline-actions">
                <button
                  type="button"
                  className="danger"
                  disabled={anyBusy}
                  onClick={() => void handleMoveToTrash()}
                >
                  {busyId === `trash:${project.name}` ? "正在移入…" : "确认移入回收站"}
                </button>
                <button type="button" disabled={anyBusy} onClick={() => setTrashConfirmOpen(false)}>
                  取消
                </button>
              </div>
            </div>
          ) : null}
        </div>
      ) : null}

      <div className="modal-section-card">
        <div className="modal-section-head">
          <h4>回收站列表（第二阶段：恢复 / 彻底删除）</h4>
          <button type="button" className="icon-btn" onClick={() => void loadTrash()} disabled={loading || anyBusy}>
            <RefreshIcon size={13} /> 刷新
          </button>
        </div>

        {error !== null ? <FriendlyErrorBanner error={error} /> : null}
        {message ? <div className="doctor-ok-banner small modal-inline-status">{message}</div> : null}

        {loading && items.length === 0 ? (
          <p className="muted small">正在读取回收站…</p>
        ) : items.length === 0 ? (
          <p className="muted small">回收站当前为空。</p>
        ) : (
          <div className="trash-list">
            {items.map((item) => {
              const isPurgingThis = purgeTargetId === item.trash_id;
              const slugMatched = purgeSlugInput.trim() === item.name;
              return (
                <div key={item.trash_id} className="modal-section-card">
                  <div className="trash-item">
                    <div className="trash-item-meta">
                      <strong>{item.display_name || item.name}</strong>
                      <span className="small muted">
                        slug: <code className="mono">{item.name}</code> · ID:{" "}
                        <code className="mono">{item.trash_id}</code>
                      </span>
                      <span className="small muted">
                        归档时间：{item.archived_at || "未知"} · 任务 {item.archived_jobs} 条 · 会话{" "}
                        {item.archived_conversations} 条 · 附属目录 {item.sidecars.length} 个
                      </span>
                    </div>
                    <div className="trash-item-actions">
                      <button
                        type="button"
                        className="icon-btn"
                        disabled={anyBusy}
                        onClick={() => void handleRestore(item)}
                      >
                        <RotateCcwIcon size={13} />{" "}
                        {busyId === item.trash_id ? "处理中…" : "恢复"}
                      </button>
                      <button
                        type="button"
                        className="danger"
                        disabled={anyBusy || isPurgingThis}
                        onClick={() => {
                          setPurgeTargetId(item.trash_id);
                          setPurgeSlugInput("");
                        }}
                      >
                        彻底删除
                      </button>
                    </div>
                  </div>
                  {isPurgingThis ? (
                    <div className="confirm-inline" role="region" aria-label="确认彻底删除">
                      <p className="confirm-inline-title">
                        <AlertTriangleIcon size={15} /> 不可撤销：彻底删除「{item.name}」
                      </p>
                      <p className="small">
                        彻底删除将永久移除回收站内的工程目录与附属文件；但为保证合规可追溯，
                        <strong>审计日志、编辑历史与训练信号永久只增不删</strong>。
                      </p>
                      <div className="form-field compact">
                        <label htmlFor={`purge-confirm-${item.trash_id}`}>
                          请手动输入项目 slug <code className="mono">{item.name}</code> 以确认彻底删除
                        </label>
                        <input
                          id={`purge-confirm-${item.trash_id}`}
                          type="text"
                          autoComplete="off"
                          placeholder={item.name}
                          value={purgeSlugInput}
                          onChange={(event) => setPurgeSlugInput(event.target.value)}
                          disabled={anyBusy}
                        />
                      </div>
                      <div className="confirm-inline-actions">
                        <button
                          type="button"
                          className="danger"
                          disabled={anyBusy || !slugMatched}
                          onClick={() => void handlePurge(item)}
                        >
                          {busyId === item.trash_id ? "正在彻底删除…" : "确认彻底删除"}
                        </button>
                        <button
                          type="button"
                          disabled={anyBusy}
                          onClick={() => {
                            setPurgeTargetId(null);
                            setPurgeSlugInput("");
                          }}
                        >
                          取消
                        </button>
                      </div>
                    </div>
                  ) : null}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

/** 项目生命周期管理弹窗：重命名、配置克隆、磁盘统计/断点清理、二阶段回收站与彻底删除。 */
export function ProjectManageModal({
  token,
  project = null,
  initialTab,
  onChanged,
  onClose,
}: ProjectManageModalProps) {
  const defaultTab: ProjectManageTab = project ? (initialTab ?? "rename") : "trash";
  const [tab, setTab] = useState<ProjectManageTab>(defaultTab);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!project && tab !== "trash") {
      setTab("trash");
    }
  }, [project, tab]);

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape" && !busy) onClose();
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [busy, onClose]);

  const activeTab: ProjectManageTab = project ? tab : "trash";
  const title = project
    ? `管理工程 · ${project.display_name || project.name}`
    : "回收站管理";

  const tabs: { id: ProjectManageTab; label: string; icon: typeof PencilIcon }[] = project
    ? [
        { id: "rename", label: "重命名显示名", icon: PencilIcon },
        { id: "clone", label: "复制配置", icon: CopyIcon },
        { id: "disk", label: "磁盘与断点", icon: HardDriveIcon },
        { id: "trash", label: "回收站", icon: TrashIcon },
      ]
    : [{ id: "trash", label: "回收站", icon: TrashIcon }];

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="ftflow-manage-title"
      onClick={(event) => {
        if (event.target === event.currentTarget && !busy) onClose();
      }}
    >
      <div className="modal-dialog modal-dialog-wide">
        <div className="modal-head">
          <div>
            <h2 id="ftflow-manage-title">{title}</h2>
            {project ? (
              <p className="muted small">
                slug：<code className="mono">{project.name}</code>
              </p>
            ) : null}
          </div>
          <button
            type="button"
            aria-label="关闭弹窗"
            className="icon-btn"
            disabled={busy}
            onClick={onClose}
          >
            <XIcon size={14} /> 关闭
          </button>
        </div>

        <div className="modal-tabs" role="tablist" aria-label="项目管理分页">
          {tabs.map((entry) => {
            const Icon = entry.icon;
            return (
              <button
                key={entry.id}
                id={`manage-tab-${entry.id}`}
                type="button"
                role="tab"
                aria-selected={activeTab === entry.id}
                aria-controls={`manage-panel-${entry.id}`}
                className={`modal-tab ${activeTab === entry.id ? "active" : ""}`}
                disabled={busy}
                onClick={() => setTab(entry.id)}
              >
                <Icon size={13} /> {entry.label}
              </button>
            );
          })}
        </div>

        <div
          className="modal-body"
          role="tabpanel"
          id={`manage-panel-${activeTab}`}
          aria-labelledby={`manage-tab-${activeTab}`}
        >
          {activeTab === "rename" && project ? (
            <RenameTab
              key={project.name}
              token={token}
              project={project}
              onChanged={onChanged}
              onBusyChange={setBusy}
            />
          ) : activeTab === "clone" && project ? (
            <CloneTab
              key={project.name}
              token={token}
              project={project}
              onChanged={onChanged}
              onBusyChange={setBusy}
            />
          ) : activeTab === "disk" && project ? (
            <DiskTab
              key={project.name}
              token={token}
              project={project}
              onBusyChange={setBusy}
            />
          ) : (
            <TrashTab
              token={token}
              project={project}
              onChanged={onChanged}
              onBusyChange={setBusy}
            />
          )}
        </div>
      </div>
    </div>
  );
}
