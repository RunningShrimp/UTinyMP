use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ftflow_desktop_core::config::DesktopConfig;
use ftflow_desktop_core::port::validate_loopback_http_url;
use ftflow_desktop_core::sidecar::{
    build_init_script, discover_python_binary, evaluate_quit_plan, BackendManager, DesktopStatus,
    QuitPlan,
};
use ftflow_desktop_core::workspace::{ensure_workspace_initialized, resolve_workspace_dir};
use serde::Serialize;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, RunEvent, State, WebviewUrl, WebviewWindowBuilder, WindowEvent};

const MAIN_WINDOW_LABEL: &str = "main";
const TRAY_SHOW_ID: &str = "tray_show_window";
const TRAY_OPEN_BROWSER_ID: &str = "tray_open_browser";
const TRAY_STATUS_ID: &str = "tray_show_status";
const TRAY_SAFE_QUIT_ID: &str = "tray_safe_quit";
const QUIT_REQUEST_DISPATCH_SCRIPT: &str =
    "window.dispatchEvent(new CustomEvent('ftflow:desktop-quit-request'));";
const R1_DEFAULT_NOTICE: &str =
    "仅停止桌面 Web 控制面进程；正在运行的训练与评测任务保持不受影响（R1）。";

pub struct AppState {
    manager: Arc<Mutex<Option<BackendManager>>>,
    token_consumed: AtomicBool,
    close_to_tray: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BootstrapPayload {
    pub version: String,
    pub workspace_dir: String,
    pub api_base: String,
    pub token: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatusPayload {
    pub ok: bool,
    pub active_jobs_count: usize,
    pub r1_safe_quit: bool,
    pub r1_notice: String,
}

impl From<DesktopStatus> for StatusPayload {
    fn from(status: DesktopStatus) -> Self {
        Self {
            ok: status.ok,
            active_jobs_count: status.active_jobs_count,
            r1_safe_quit: status.r1_safe_quit,
            r1_notice: status.r1_notice,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct QuitPlanPayload {
    pub requires_confirmation: bool,
    pub active_jobs_count: usize,
    pub r1_safe_quit: bool,
    pub r1_notice: String,
    pub summary: String,
}

impl From<QuitPlan> for QuitPlanPayload {
    fn from(plan: QuitPlan) -> Self {
        Self {
            requires_confirmation: plan.requires_confirmation,
            active_jobs_count: plan.active_jobs_count,
            r1_safe_quit: plan.r1_safe_quit,
            r1_notice: plan.r1_notice,
            summary: plan.summary,
        }
    }
}

fn with_manager<T, F>(state: &AppState, op: F) -> Result<T, String>
where
    F: FnOnce(&BackendManager) -> Result<T, String>,
{
    let guard = state
        .manager
        .lock()
        .map_err(|_| "后台服务状态锁异常".to_string())?;
    let manager = guard
        .as_ref()
        .ok_or_else(|| "后台 Web 服务尚未启动或已停止".to_string())?;
    op(manager)
}

fn shutdown_backend_r1(manager: &Arc<Mutex<Option<BackendManager>>>) {
    if let Ok(mut guard) = manager.lock() {
        // R1: 仅优雅停止本壳拉起的 Web 控制面子进程，不中断任何训练或评测任务。
        if let Some(mut backend) = guard.take() {
            backend.shutdown_gracefully();
        }
    }
}

fn open_system_target(target: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let mut cmd = Command::new("open");
    #[cfg(target_os = "windows")]
    let mut cmd = Command::new("explorer");
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut cmd = Command::new("xdg-open");

    cmd.arg(target)
        .spawn()
        .map_err(|err| format!("无法打开目标路径或地址：{err}"))?;
    Ok(())
}

fn open_validated_browser(url: &str) -> Result<(), String> {
    validate_loopback_http_url(url)?;
    open_system_target(url)
}

fn show_main_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window(MAIN_WINDOW_LABEL) {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

#[tauri::command]
fn desktop_bootstrap(state: State<'_, AppState>) -> Result<BootstrapPayload, String> {
    // 一次性会话令牌：仅首次引导返回明文，后续调用一律返回 None。
    let first_call = !state.token_consumed.swap(true, Ordering::AcqRel);
    with_manager(&state, |mgr| {
        Ok(BootstrapPayload {
            version: env!("CARGO_PKG_VERSION").to_string(),
            workspace_dir: mgr.workspace_dir().to_string_lossy().into_owned(),
            api_base: mgr.base_url(),
            token: first_call.then(|| mgr.token().expose().to_string()),
        })
    })
}

#[tauri::command]
fn desktop_status(state: State<'_, AppState>) -> Result<StatusPayload, String> {
    with_manager(&state, |mgr| mgr.query_status().map(StatusPayload::from))
}

#[tauri::command]
fn desktop_quit_plan(state: State<'_, AppState>) -> Result<QuitPlanPayload, String> {
    with_manager(&state, |mgr| {
        mgr.query_status()
            .map(|status| QuitPlanPayload::from(evaluate_quit_plan(&status)))
    })
}

#[tauri::command]
fn desktop_open_workspace(state: State<'_, AppState>) -> Result<(), String> {
    let dir = with_manager(&state, |mgr| Ok(mgr.workspace_dir().to_path_buf()))?;
    if !dir.is_dir() {
        return Err(format!("工作区目录不存在：{}", dir.display()));
    }
    open_system_target(&dir.to_string_lossy())
}

#[tauri::command]
fn desktop_safe_quit(app: AppHandle, state: State<'_, AppState>) -> Result<StatusPayload, String> {
    let status = with_manager(&state, |mgr| mgr.query_status().map(StatusPayload::from))
        .unwrap_or_else(|_| StatusPayload {
            ok: true,
            active_jobs_count: 0,
            r1_safe_quit: true,
            r1_notice: R1_DEFAULT_NOTICE.to_string(),
        });
    shutdown_backend_r1(&state.manager);
    app.exit(0);
    Ok(status)
}

fn locate_static_dir(resource_dir: Option<&Path>) -> PathBuf {
    if let Some(res_dir) = resource_dir {
        let bundled = res_dir.join("resources").join("web-dist");
        if bundled.is_dir() {
            return bundled;
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("web")
        .join("dist")
}

fn handle_tray_menu(app: &AppHandle, menu_id: &str) {
    match menu_id {
        TRAY_SHOW_ID => show_main_window(app),
        TRAY_OPEN_BROWSER_ID => {
            let state = app.state::<AppState>();
            if let Ok(url) = with_manager(&state, |mgr| Ok(mgr.base_url())) {
                if let Err(err) = open_validated_browser(&url) {
                    eprintln!("[ftflow-desktop] 打开浏览器失败：{err}");
                }
            }
        }
        TRAY_STATUS_ID => {
            let state = app.state::<AppState>();
            match with_manager(&state, |mgr| mgr.query_status()) {
                Ok(status) => {
                    eprintln!(
                        "[ftflow-desktop] active_jobs={} safe_quit={} notice={}",
                        status.active_jobs_count, status.r1_safe_quit, status.r1_notice
                    );
                }
                Err(err) => eprintln!("[ftflow-desktop] 查询后台任务状态失败：{err}"),
            }
            show_main_window(app);
        }
        TRAY_SAFE_QUIT_ID => {
            let state = app.state::<AppState>();
            let requires_confirmation = with_manager(&state, |mgr| mgr.query_status())
                .map(|status| evaluate_quit_plan(&status).requires_confirmation)
                .unwrap_or(false);
            if requires_confirmation {
                if let Some(window) = app.get_webview_window(MAIN_WINDOW_LABEL) {
                    show_main_window(app);
                    if window.eval(QUIT_REQUEST_DISPATCH_SCRIPT).is_ok() {
                        return;
                    }
                }
            }
            // 无在跑任务、状态查询失败或主窗口不可用时兜底直接按 R1 安全退出。
            shutdown_backend_r1(&state.manager);
            app.exit(0);
        }
        _ => {}
    }
}

fn build_tray(app: &AppHandle) -> Result<(), String> {
    let show_item = MenuItem::with_id(app, TRAY_SHOW_ID, "显示主窗口", true, None::<&str>)
        .map_err(|err| format!("创建托盘菜单失败：{err}"))?;
    let browser_item = MenuItem::with_id(
        app,
        TRAY_OPEN_BROWSER_ID,
        "在浏览器中打开",
        true,
        None::<&str>,
    )
    .map_err(|err| format!("创建托盘菜单失败：{err}"))?;
    let status_item = MenuItem::with_id(
        app,
        TRAY_STATUS_ID,
        "查看后台任务状态",
        true,
        None::<&str>,
    )
    .map_err(|err| format!("创建托盘菜单失败：{err}"))?;
    let quit_item = MenuItem::with_id(
        app,
        TRAY_SAFE_QUIT_ID,
        "安全退出（不停止训练任务）",
        true,
        None::<&str>,
    )
    .map_err(|err| format!("创建托盘菜单失败：{err}"))?;
    let menu = Menu::with_items(app, &[&show_item, &browser_item, &status_item, &quit_item])
        .map_err(|err| format!("构建托盘菜单失败：{err}"))?;

    let mut builder = TrayIconBuilder::new()
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app_handle, event| handle_tray_menu(app_handle, event.id().as_ref()))
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                show_main_window(tray.app_handle());
            }
        });
    if let Some(icon) = app.default_window_icon() {
        builder = builder.icon(icon.clone());
    }
    builder
        .build(app)
        .map_err(|err| format!("初始化系统托盘失败：{err}"))?;
    Ok(())
}

fn is_allowed_navigation(url: &tauri::Url, expected_port: u16) -> bool {
    url.scheme() == "http"
        && matches!(
            url.host_str(),
            Some("127.0.0.1" | "localhost" | "::1" | "[::1]")
        )
        && url.port_or_known_default() == Some(expected_port)
}

fn create_main_window(app: &AppHandle, manager: &BackendManager) -> Result<(), String> {
    let base_url = manager.base_url();
    validate_loopback_http_url(&base_url)?;
    let expected_port = manager.port();
    let parsed_url: tauri::Url = base_url
        .parse()
        .map_err(|err| format!("本地服务地址无效：{err}"))?;
    // 令牌仅经 initialization_script 注入页面内存上下文，绝不拼入 URL。
    let init_script = build_init_script(
        env!("CARGO_PKG_VERSION"),
        manager.workspace_dir(),
        manager.token(),
    );
    WebviewWindowBuilder::new(app, MAIN_WINDOW_LABEL, WebviewUrl::External(parsed_url))
        .title("ftflow")
        .inner_size(1280.0, 820.0)
        .min_inner_size(960.0, 640.0)
        .initialization_script(&init_script)
        .on_navigation(move |url| is_allowed_navigation(url, expected_port))
        .build()
        .map_err(|err| format!("创建主窗口失败：{err}"))?;
    Ok(())
}

fn start_and_attach_backend(app: &AppHandle) -> Result<(), String> {
    let resource_dir = app.path().resource_dir().ok();
    let bundled_resources = resource_dir.as_deref().map(|d| d.join("resources"));
    let python_bin = discover_python_binary(bundled_resources.as_deref())
        .ok_or_else(|| "未找到可用的 Python 解释器（请确认已随包内置 python-runtime）".to_string())?;
    let workspace_dir = resolve_workspace_dir(None)?;
    ensure_workspace_initialized(&workspace_dir, &python_bin)?;
    let static_dir = locate_static_dir(resource_dir.as_deref());
    let mut config = DesktopConfig::new(workspace_dir, static_dir);
    config.python_bin = Some(python_bin);
    let backend = BackendManager::start(config)?;
    create_main_window(app, &backend)?;
    let state = app.state::<AppState>();
    let mut guard = state
        .manager
        .lock()
        .map_err(|_| "后台服务状态锁异常".to_string())?;
    *guard = Some(backend);
    Ok(())
}

pub fn run() {
    let state = AppState {
        manager: Arc::new(Mutex::new(None)),
        token_consumed: AtomicBool::new(false),
        close_to_tray: true,
    };

    let app = tauri::Builder::default()
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            desktop_bootstrap,
            desktop_status,
            desktop_quit_plan,
            desktop_open_workspace,
            desktop_safe_quit,
        ])
        .setup(|app| {
            let handle = app.handle();
            start_and_attach_backend(handle).map_err(|err| err)?;
            build_tray(handle).map_err(|err| err)?;
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let state = window.state::<AppState>();
                if window.label() == MAIN_WINDOW_LABEL && state.close_to_tray {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("构建 ftflow Tauri 桌面应用失败");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::ExitRequested { .. } | RunEvent::Exit) {
            let state = app_handle.state::<AppState>();
            shutdown_backend_r1(&state.manager);
        }
    });
}
