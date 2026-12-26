import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import type { Health } from "../lib/api";
import { shouldShowTokenPrompt, type ThemeMode } from "../lib/m1b_helpers";
import {
  CpuIcon,
  HomeIcon,
  LockIcon,
  MessageSquareIcon,
  MoonIcon,
  RefreshIcon,
  SettingsIcon,
  SparklesIcon,
  StethoscopeIcon,
  SunIcon,
} from "./Icons";

export type UiMode = "simple" | "developer";
export type ActiveView = "home" | "workspace" | "playground" | "chat" | "doctor" | "settings";

export type TopBarProps = {
  view: ActiveView;
  onNavigate: (next: ActiveView) => void;
  health: Health | null;
  lastAuthStatus: number | null;
  theme: ThemeMode;
  onToggleTheme: () => void;
  uiMode: UiMode;
  onChangeUiMode: (next: UiMode) => void;
  token: string;
  onTokenChange: (next: string) => void;
  loading: boolean;
  onRefresh: () => void;
};

const NAV_ITEMS: ReadonlyArray<{ id: ActiveView; label: string }> = [
  { id: "home", label: "首页" },
  { id: "workspace", label: "工作台" },
  { id: "playground", label: "在线试聊" },
  { id: "chat", label: "AI 助手" },
  { id: "doctor", label: "环境体检" },
  { id: "settings", label: "设置中心" },
];

function renderNavIcon(id: ActiveView) {
  switch (id) {
    case "home":
      return <HomeIcon size={14} />;
    case "workspace":
      return <CpuIcon size={14} />;
    case "playground":
      return <MessageSquareIcon size={14} />;
    case "chat":
      return <SparklesIcon size={14} />;
    case "doctor":
      return <StethoscopeIcon size={14} />;
    case "settings":
      return <SettingsIcon size={14} />;
  }
}

/** 顶栏：品牌导航、主视图切换、主题切换、模式开关、健康状态与按需掩码解锁弹窗。 */
export function TopBar({
  view,
  onNavigate,
  health,
  lastAuthStatus,
  theme,
  onToggleTheme,
  uiMode,
  onChangeUiMode,
  token,
  onTokenChange,
  loading,
  onRefresh,
}: TopBarProps) {
  const [popoverOpen, setPopoverOpen] = useState(false);
  const [tokenDraft, setTokenDraft] = useState(token);
  const [showDraft, setShowDraft] = useState(false);
  const popoverWrapRef = useRef<HTMLDivElement | null>(null);

  const showUnlock = shouldShowTokenPrompt(health?.auth_required === true, lastAuthStatus);
  const isSimple = uiMode === "simple";

  useEffect(() => {
    setTokenDraft(token);
  }, [token]);

  useEffect(() => {
    if (!showUnlock) setPopoverOpen(false);
  }, [showUnlock]);

  useEffect(() => {
    if (!popoverOpen) return;
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") setPopoverOpen(false);
    }
    function handleMouseDown(event: MouseEvent): void {
      if (
        popoverWrapRef.current &&
        event.target instanceof Node &&
        !popoverWrapRef.current.contains(event.target)
      ) {
        setPopoverOpen(false);
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    document.addEventListener("mousedown", handleMouseDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("mousedown", handleMouseDown);
    };
  }, [popoverOpen]);

  function handleApplyToken(event: FormEvent): void {
    event.preventDefault();
    onTokenChange(tokenDraft.trim());
    setShowDraft(false);
    setPopoverOpen(false);
  }

  function handleClearToken(): void {
    setTokenDraft("");
    setShowDraft(false);
    onTokenChange("");
    setPopoverOpen(false);
  }

  return (
    <header className="topbar">
      <button
        type="button"
        className="topbar-brand"
        onClick={() => onNavigate("home")}
        aria-label="返回首页"
      >
        <span className="brand">
          ftflow
          <small>控制面</small>
        </span>
      </button>

      <nav className="topbar-nav" aria-label="主导航">
        {NAV_ITEMS.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`icon-btn ${view === item.id ? "active" : ""}`}
            aria-current={view === item.id ? "page" : undefined}
            onClick={() => onNavigate(item.id)}
          >
            {renderNavIcon(item.id)}
            <span>{item.label}</span>
          </button>
        ))}
      </nav>

      <div className="spacer" />

      <div className="topbar-actions">
        <span className="topbar-status">
          <span className={`dot ${health?.ok ? "ok" : "bad"}`} />
          <span className="muted mono">{health ? `v${health.version}` : "未连接"}</span>
        </span>

        {showUnlock ? (
          <div className="token-popover-wrap" ref={popoverWrapRef}>
            <button
              type="button"
              className={`icon-btn ${popoverOpen || lastAuthStatus === 401 ? "active" : ""}`}
              aria-expanded={popoverOpen}
              onClick={() => setPopoverOpen((open) => !open)}
            >
              <LockIcon size={14} />
              <span>{token ? "访问令牌" : "解锁"}</span>
            </button>
            {popoverOpen ? (
              <form
                className="token-popover"
                role="dialog"
                aria-label="控制面访问令牌解锁"
                onSubmit={handleApplyToken}
              >
                <span className="small muted">
                  控制面已启用鉴权，请输入访问令牌（默认掩码隐藏）：
                </span>
                <div className="token-popover-row">
                  <input
                    type={showDraft ? "text" : "password"}
                    autoComplete="off"
                    aria-label="控制面访问令牌"
                    placeholder="输入访问令牌"
                    value={tokenDraft}
                    onChange={(event) => setTokenDraft(event.target.value)}
                  />
                  <button type="button" onClick={() => setShowDraft((prev) => !prev)}>
                    {showDraft ? "隐藏" : "显示"}
                  </button>
                </div>
                <div className="token-popover-row">
                  <button type="submit" className="primary-btn">
                    应用并刷新
                  </button>
                  <button type="button" onClick={handleClearToken}>
                    清空
                  </button>
                </div>
              </form>
            ) : null}
          </div>
        ) : null}

        <div className="mode-toggle" role="group" aria-label="界面模式">
          <button
            type="button"
            className={`chip ${isSimple ? "active" : ""}`}
            onClick={() => onChangeUiMode("simple")}
          >
            简洁模式
          </button>
          <button
            type="button"
            className={`chip ${!isSimple ? "active" : ""}`}
            onClick={() => onChangeUiMode("developer")}
          >
            开发者模式
          </button>
        </div>

        <button
          type="button"
          className="icon-btn"
          onClick={onToggleTheme}
          aria-label={theme === "dark" ? "切换到浅色主题" : "切换到深色主题"}
          title={theme === "dark" ? "切换到浅色主题" : "切换到深色主题"}
        >
          {theme === "dark" ? <SunIcon size={14} /> : <MoonIcon size={14} />}
          <span>{theme === "dark" ? "浅色" : "深色"}</span>
        </button>

        <button
          type="button"
          className="icon-btn"
          onClick={onRefresh}
          disabled={loading}
        >
          <RefreshIcon size={14} />
          <span>{loading ? "刷新中…" : "刷新"}</span>
        </button>
      </div>
    </header>
  );
}
