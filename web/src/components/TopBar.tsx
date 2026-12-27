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
  ServerIcon,
  SettingsIcon,
  SparklesIcon,
  StethoscopeIcon,
  SunIcon,
} from "./Icons";

export type UiMode = "simple" | "developer";
export type ActiveView =
  | "home"
  | "workspace"
  | "playground"
  | "targets"
  | "chat"
  | "doctor"
  | "settings";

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
  onApplyToken: (next: string) => void;
  loading: boolean;
  onRefresh: () => void;
};

const NARROW_MEDIA_QUERY = "(max-width: 768px)";

const NAV_ITEMS: ReadonlyArray<{ id: ActiveView; label: string }> = [
  { id: "home", label: "首页" },
  { id: "workspace", label: "工作台" },
  { id: "playground", label: "在线试聊" },
  { id: "chat", label: "AI 助手" },
  { id: "doctor", label: "环境体检" },
  { id: "settings", label: "设置中心" },
  { id: "targets", label: "算力与云卡" },
];

function renderNavIcon(id: ActiveView) {
  switch (id) {
    case "home":
      return <HomeIcon size={14} />;
    case "workspace":
      return <CpuIcon size={14} />;
    case "playground":
      return <MessageSquareIcon size={14} />;
    case "targets":
      return <ServerIcon size={14} />;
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
  onApplyToken,
  loading,
  onRefresh,
}: TopBarProps) {
  const [popoverOpen, setPopoverOpen] = useState(false);
  const [tokenDraft, setTokenDraft] = useState(token);
  const [showDraft, setShowDraft] = useState(false);
  const [narrowTop, setNarrowTop] = useState<number | null>(null);
  const topbarRef = useRef<HTMLElement | null>(null);
  const popoverWrapRef = useRef<HTMLDivElement | null>(null);
  const unlockBtnRef = useRef<HTMLButtonElement | null>(null);
  const tokenInputRef = useRef<HTMLInputElement | null>(null);

  const showUnlock = shouldShowTokenPrompt(health?.auth_required === true, lastAuthStatus);
  const isSimple = uiMode === "simple";

  useEffect(() => {
    setTokenDraft(token);
  }, [token]);

  useEffect(() => {
    if (!showUnlock) setPopoverOpen(false);
  }, [showUnlock]);

  useEffect(() => {
    if (!popoverOpen) {
      setNarrowTop(null);
      return;
    }
    const updatePosition = (): void => {
      const isNarrow =
        typeof window.matchMedia === "function"
          ? window.matchMedia(NARROW_MEDIA_QUERY).matches
          : window.innerWidth <= 768;
      if (!isNarrow) {
        setNarrowTop(null);
        return;
      }
      const bottom = topbarRef.current?.getBoundingClientRect().bottom ?? 58;
      setNarrowTop(Math.max(8, Math.round(bottom + 6)));
    };
    updatePosition();
    tokenInputRef.current?.focus();

    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") {
        setPopoverOpen(false);
        unlockBtnRef.current?.focus();
      }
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
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", updatePosition, { passive: true });
    document.addEventListener("mousedown", handleMouseDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", updatePosition);
      document.removeEventListener("mousedown", handleMouseDown);
    };
  }, [popoverOpen]);

  function closeAndRestoreFocus(): void {
    setPopoverOpen(false);
    unlockBtnRef.current?.focus();
  }

  function handleApplyToken(event: FormEvent): void {
    event.preventDefault();
    const cleaned = tokenDraft.trim();
    setShowDraft(false);
    closeAndRestoreFocus();
    onApplyToken(cleaned);
  }

  function handleClearToken(): void {
    setTokenDraft("");
    setShowDraft(false);
    closeAndRestoreFocus();
    onTokenChange("");
  }

  return (
    <header className="topbar" ref={topbarRef}>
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
              ref={unlockBtnRef}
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
                style={narrowTop !== null ? { top: `${narrowTop}px` } : undefined}
                onSubmit={handleApplyToken}
              >
                <span className="small muted">
                  控制面已启用鉴权，请输入访问令牌（默认掩码隐藏）：
                </span>
                <div className="token-popover-row">
                  <input
                    ref={tokenInputRef}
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
            aria-pressed={isSimple}
            onClick={() => onChangeUiMode("simple")}
          >
            简洁模式
          </button>
          <button
            type="button"
            className={`chip ${!isSimple ? "active" : ""}`}
            aria-pressed={!isSimple}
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
