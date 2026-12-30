import { useEffect, useState } from "react";
import type { ProjectSummary } from "../lib/api";
import { CopyIcon, HardDriveIcon, PencilIcon, TrashIcon, XIcon } from "./Icons";
import { CloneTab, DiskTab, RenameTab, TrashTab } from "./ProjectManageTabs";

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
