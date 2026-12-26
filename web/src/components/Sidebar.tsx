import type { ProjectSummary } from "../lib/api";
import { PlusIcon, SlidersIcon, TrashIcon } from "./Icons";

export type SidebarProps = {
  projects: ProjectSummary[];
  selected: string | null;
  isSimple: boolean;
  onSelectProject: (name: string) => void;
  onNewProject: () => void;
  onManageProject: (project: ProjectSummary) => void;
  onOpenTrash: () => void;
};

/** 侧边栏：新建任务按钮、display_name 优先工程列表、单工程管理入口与回收站快捷入口。 */
export function Sidebar({
  projects,
  selected,
  isSimple,
  onSelectProject,
  onNewProject,
  onManageProject,
  onOpenTrash,
}: SidebarProps) {
  return (
    <aside className="sidebar">
      <div className="sidebar-head">
        <h2>工程</h2>
        <button
          type="button"
          className="primary-btn sidebar-new-btn"
          onClick={onNewProject}
        >
          <PlusIcon size={14} />
          <span>新建微调任务</span>
        </button>
      </div>

      <div className="sidebar-list">
        {projects.length === 0 ? (
          <p className="muted small">
            {isSimple
              ? "还没有工程，点击上方「新建微调任务」开始，或切到「AI 助手」。"
              : "还没有工程。点击上方「新建微调任务」，或在终端运行 `ftflow new <name>`。"}
          </p>
        ) : (
          projects.map((entry) => {
            const label = entry.display_name || entry.name;
            const showSlug = Boolean(
              !isSimple && entry.display_name && entry.display_name !== entry.name,
            );
            return (
              <div key={entry.name} className="sidebar-project-row">
                <button
                  type="button"
                  className={`project-item ${entry.name === selected ? "active" : ""}`}
                  aria-current={entry.name === selected ? "true" : undefined}
                  onClick={() => onSelectProject(entry.name)}
                >
                  <span className={entry.valid ? "dot ok" : "dot bad"} />
                  <span className="project-item-text">
                    <span className="project-name">{label}</span>
                    {showSlug ? <span className="project-slug mono">{entry.name}</span> : null}
                  </span>
                  <span className={`badge ${entry.valid ? "ok" : "bad"}`}>
                    {entry.valid ? (isSimple ? "就绪" : "valid") : `异常 (${entry.error_count})`}
                  </span>
                </button>
                <button
                  type="button"
                  className="sidebar-manage-btn"
                  aria-label={`管理工程 ${label}`}
                  title="重命名、克隆、磁盘清理与回收站"
                  onClick={() => onManageProject(entry)}
                >
                  <SlidersIcon size={14} />
                </button>
              </div>
            );
          })
        )}
      </div>

      <div className="sidebar-footer">
        <button
          type="button"
          className="icon-btn sidebar-trash-btn"
          onClick={onOpenTrash}
        >
          <TrashIcon size={14} />
          <span>回收站</span>
        </button>
      </div>
    </aside>
  );
}
