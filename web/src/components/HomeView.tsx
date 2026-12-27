import { useEffect, useRef, useState } from "react";
import {
  createTutorialProject,
  newIdempotencyKey,
  type ProjectSummary,
} from "../lib/api";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import {
  ArrowRightIcon,
  DatabaseIcon,
  FolderIcon,
  PlayIcon,
  SparklesIcon,
} from "./Icons";

export type HomeViewProps = {
  projects: ProjectSummary[];
  token: string;
  isSimple: boolean;
  onStartWithData: () => void;
  onStartWithIdea: () => void;
  onTutorialCreated: (projectName: string, displayName: string | null) => void;
  onOpenProject: (projectName: string) => void;
  onError?: (caught: unknown) => void;
  getErrorAction?: (caught: unknown) => { actionLabel?: string; onAction?: () => void };
};

const MAX_RECENT_PROJECTS = 6;

/** 双起点首页：有数据直通创建向导，只有想法进入 AI 助手，并提供一键试用示例数据。 */
export function HomeView({
  projects,
  token,
  isSimple,
  onStartWithData,
  onStartWithIdea,
  onTutorialCreated,
  onOpenProject,
  onError,
  getErrorAction,
}: HomeViewProps) {
  const [tutorialBusy, setTutorialBusy] = useState(false);
  const [tutorialError, setTutorialError] = useState<unknown>(null);
  const tutorialKeyRef = useRef<string | null>(null);
  const busyRef = useRef(false);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  async function handleStartTutorial(): Promise<void> {
    if (busyRef.current || tutorialBusy) return;
    busyRef.current = true;
    if (!tutorialKeyRef.current) {
      tutorialKeyRef.current = newIdempotencyKey();
    }
    setTutorialBusy(true);
    setTutorialError(null);
    try {
      const result = await createTutorialProject(token, tutorialKeyRef.current);
      if (!mountedRef.current) return;
      tutorialKeyRef.current = null;
      const createdName = result.project.name || result.tutorial.name;
      const displayName =
        result.tutorial.display_name ||
        result.project.spec?.metadata.display_name ||
        null;
      onTutorialCreated(createdName, displayName);
    } catch (caught) {
      if (!mountedRef.current) return;
      setTutorialError(caught);
      onError?.(caught);
    } finally {
      busyRef.current = false;
      if (mountedRef.current) {
        setTutorialBusy(false);
      }
    }
  }

  const recentProjects = projects.slice(0, MAX_RECENT_PROJECTS);
  const errorAction =
    tutorialError !== null && getErrorAction ? getErrorAction(tutorialError) : {};

  return (
    <div className="home-view">
      <section className="home-hero">
        <h1>从这里开始你的模型微调任务</h1>
        <p>
          无需手写脚本：按「准备数据 → 选型配置 → 训练监控 → 评测验证 → 导出使用」五步完成本地或远端微调。
        </p>
      </section>

      <div className="home-grid">
        <button
          type="button"
          className="home-card"
          onClick={onStartWithData}
          disabled={tutorialBusy}
        >
          <span className="home-card-icon">
            <DatabaseIcon size={20} />
          </span>
          <span className="home-card-title">我有数据，直接微调</span>
          <span className="home-card-desc">
            拖入本地 Excel（.xlsx）、CSV、JSON 或 JSONL 数据文件，可视化映射提问与回答列，自动生成工程骨架并衔接防泄漏体检与推荐配置。
          </span>
          <span className="home-card-cta">
            新建任务并上传数据 <ArrowRightIcon size={14} />
          </span>
        </button>

        <button
          type="button"
          className="home-card"
          onClick={onStartWithIdea}
          disabled={tutorialBusy}
        >
          <span className="home-card-icon">
            <SparklesIcon size={20} />
          </span>
          <span className="home-card-title">我只有想法，AI 帮我规划和造数据</span>
          <span className="home-card-desc">
            用自然语言描述业务场景与预期效果，AI 助手会协助澄清需求、生成任务简报、规划模型方案并引导准备样本数据。
          </span>
          <span className="home-card-cta">
            进入 AI 助手对话 <ArrowRightIcon size={14} />
          </span>
        </button>
      </div>

      <section className="home-tutorial-bar" aria-label="内置示例快速体验">
        <div>
          <strong>第一次使用？先用内置客服问答样例跑通全流程</strong>
          <p>
            自动创建示例工程并导入内置问答数据（无需联网下载数据集），几秒内即可体验 5 步微调工作台。
          </p>
        </div>
        <button
          type="button"
          className="primary-btn cta-btn home-tutorial-btn"
          onClick={() => void handleStartTutorial()}
          disabled={tutorialBusy}
        >
          <PlayIcon size={14} />
          {tutorialBusy ? "正在创建示例工程…" : "一键试用示例数据"}
        </button>
      </section>

      {tutorialError !== null ? (
        <FriendlyErrorBanner
          error={tutorialError}
          actionLabel={errorAction.actionLabel}
          onAction={errorAction.onAction}
        />
      ) : null}

      {recentProjects.length > 0 ? (
        <section className="home-recent-section" aria-label="最近工程">
          <div className="home-recent-head">
            <h2>最近工程</h2>
            <span className="muted small">点击快速进入工程工作台</span>
          </div>
          <div className="home-recent-grid">
            {recentProjects.map((entry) => {
              const title = entry.display_name || entry.name;
              const showSlug = Boolean(entry.display_name && entry.display_name !== entry.name);
              return (
                <button
                  key={entry.name}
                  type="button"
                  className="home-recent-card"
                  onClick={() => onOpenProject(entry.name)}
                >
                  <div className="home-recent-top">
                    <span className="home-recent-title-wrap">
                      <FolderIcon size={15} />
                      <span className="home-recent-title">{title}</span>
                    </span>
                    <span className={`badge ${entry.valid ? "ok" : "bad"}`}>
                      {entry.valid ? (isSimple ? "就绪" : "valid") : `异常 (${entry.error_count})`}
                    </span>
                  </div>
                  {showSlug && !isSimple ? (
                    <span className="project-slug mono">{entry.name}</span>
                  ) : null}
                  <p className="home-recent-goal">{entry.goal || "未填写任务目标"}</p>
                </button>
              );
            })}
          </div>
        </section>
      ) : null}
    </div>
  );
}
