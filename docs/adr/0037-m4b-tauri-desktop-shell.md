REQ: REQ-XPLAT-002

# ADR-0037 M4-B Tauri 2 桌面端外壳（python-build-standalone + uv + SignPath）

- 状态：Accepted（M4-B 底座，2026-12-29；`ftflow-desktop-core` 离线可验，`desktop/src-tauri` 三端安装包与 SignPath 签名待联网 CI 实测）
- 决策者：rs + AI 审查
- 影响范围：`desktop/`（`crates/ftflow-desktop-core/`、`src-tauri/`、`scripts/prepare_python_runtime.py`）、`.github/workflows/{ci,desktop-release}.yml`、`packaging/signpath-policy.md`、`AGENTS.md §1.1 / §1.3 / §3.1`
- 既有底座：`ftflow web` 本地控制面（`src/ftflow/cli/_desktop.py`、`src/ftflow/api/app.py` Bearer `--token` 与 `/api/health`）、M4-A 跨平台文件锁与 `uvx`/`--app` 轻量入口（ADR-0034）、`scripts/fitness_check.sh` 零棘轮分层门禁
- 相关：`docs/spec/prd-v1.0.md §6.9`（`REQ-XPLAT-002`）、`§8.1`（方案 A2）、`OQ-05`（已归档：M4-B 走 SignPath Foundation 免费代码签名）、`AGENTS.md §0.3 / §1.3 / §2.1 / §2.4 / §2.6 R1 / §3.1 / §6.3`

## 背景

M4-A（ADR-0034）已交付零签名门槛的 `ftflow web --app` 独立窗口与 `uvx ftflow` 入口，覆盖具备基础环境的开发者；但面向零命令行经验的用户，`PRD REQ-XPLAT-002` 要求提供「双击安装包、无黑框终端直达主界面、关闭窗口不强杀后台训练任务（R1）」的原生桌面壳体。

技术选型与合规边界已在 `PRD REQ-XPLAT-002` 与 `OQ-05` 拍板：

1. **严禁 PyInstaller `--onefile`**：自解压单文件包极易触发 Windows Defender 误报，冷启动解包缓慢，且对 `templates/`、`web/dist/` 等包内静态资源的相对路径脆弱。
2. **避免重型 Electron 壳体**：内置 Chromium 会额外增加约 150 MB 安装包体积；改用复用系统 WebView 的 **Tauri 2**。
3. **运行时可复现打包**：采用 **`python-build-standalone` + `uv`** 离线暂存隔离 Python 3.12 环境，避免污染宿主 Python 或依赖用户手工安装运行库。
4. **签名路径（`OQ-05`）**：Microsoft Azure Artifact Signing 仅面向美加实体，且微软自 2024 年起取消 EV 证书即时 SmartScreen 信誉；本项目采用 **SignPath Foundation** 免费开源代码签名，仓库保持 Apache-2.0 合规与最小权限 CI。

## 决策

### 1. 组件分层与 R1 隔离边界

```mermaid
flowchart LR
    SHELL["Tauri 2 Shell (desktop/src-tauri)"]
    CORE["ftflow-desktop-core (pure stdlib)"]
    WEB["Python Web Control Plane (127.0.0.1:port, FTFLOW_WEB_TOKEN)"]
    VIEW["WebView (desktopBridge one-shot consumeToken)"]
    DAEMON["ftflow daemon / Training Jobs (R1 untouched)"]

    SHELL --> CORE
    CORE -->|"spawn via env + CREATE_NO_WINDOW"| WEB
    CORE -->|"poll /api/health & /api/desktop/status"| WEB
    VIEW -->|"Bearer token (memory only)"| WEB
    SHELL -.->|"initialization_script"| VIEW
    WEB -.->|"control plane only, separate process group"| DAEMON
```

*图 1：M4-B 桌面端组件与 R1 隔离边界：纯标准库 `ftflow-desktop-core` 承载端口分配、CSPRNG 令牌、子进程托管与安全退出逻辑，独立于 Tauri 胶水层与后台 `ftflow daemon`/训练任务（触发：`REQ-XPLAT-002` / `ADR-0037` / `AGENTS.md §2.6 R1`、`§3.1`、`§6.3`）。*

### 2. 启动与安全退出时序

```mermaid
sequenceDiagram
    actor User
    participant Shell as Tauri 2 Shell (src-tauri)
    participant Core as ftflow-desktop-core
    participant Web as Python Web Control Plane
    participant View as WebView (desktopBridge)
    participant Daemon as ftflow daemon / Training Jobs

    User->>Shell: Double-click desktop installer app
    Shell->>Core: Allocate free loopback port + CSPRNG SessionToken
    Core->>Web: Spawn child process (env: FTFLOW_WEB_TOKEN, zero shell=True, CREATE_NO_WINDOW)
    loop Readiness poll
        Core->>Web: GET /api/health
        Web-->>Core: 200 OK
    end
    Shell->>View: Inject one-shot bootstrap via initialization_script
    View->>View: desktopBridge.consumeToken() (single-read, memory only)
    View->>Web: Authorized API requests (127.0.0.1 loopback)

    User->>Shell: Close window
    Shell->>Shell: Hide window to tray (app keeps running)
    User->>Shell: Trigger Quit app (TRAY_SAFE_QUIT_ID static dispatch)
    Shell->>Core: desktop_quit_plan / desktop_safe_quit
    Core->>Web: GET /api/desktop/status
    Web-->>Core: Active job count / daemon status
    Core->>Core: evaluate_quit_plan (prompt if active jobs > 0)
    Shell->>View: DesktopShellControls.tsx confirmation modal (when active jobs > 0)
    User-->>Shell: Confirm quit web control plane
    Core->>Web: SIGTERM ONLY web child PID (graceful stop)
    Note over Daemon: Daemon & training jobs keep running (R1 untouched)
```

*图 2：启动（端口分配 → CSPRNG 令牌 → 环境变量注入启动 Web → `/api/health` 探活 → 一次性 `initialization_script` 注入）与安全退出（关闭窗口隐藏至托盘；显式退出经 `TRAY_SAFE_QUIT_ID` 静态派发触发 `desktop_quit_plan` / `evaluate_quit_plan` → 查询 `/api/desktop/status` → 有活跃任务时弹出 `DesktopShellControls.tsx` R1 交互确认弹窗 → 确认后经 `desktop_safe_quit` 仅 `SIGTERM` Web 子进程，训练任务不受扰）时序（触发：`REQ-XPLAT-002` / `ADR-0037` / `AGENTS.md §2.6 R1`、`§6.3`）。*

### 3. 安全模型

| 防护面 | 机制 | 安全判据 |
| --- | --- | --- |
| 令牌传递 | 通过子进程环境变量 `FTFLOW_WEB_TOKEN` 传递，**不写入 argv** | `ps` / Windows 任务管理器命令行无明文令牌 |
| WebView 取令牌 | `initialization_script` 注入一次性桥接，`desktopBridge.consumeToken()` 读后即销毁 | 仅驻留内存，严禁写入 `localStorage` / `sessionStorage` |
| 日志防泄漏 | Rust `SessionToken` 自定义 `Debug` 实现输出脱敏占位（`SessionToken([REDACTED])`） | 日志、panic 与错误堆栈不含明文 token |
| 来源隔离 | `tauri.conf.json` CSP 限定 `'self'` 与 `http://127.0.0.1:*` / `ws://127.0.0.1:*`（`script-src 'self'`） | 拒绝对外暴露监听、远程脚本与跨源注入 |
| 最小权限 | `src-tauri` 声明最小 Tauri `capabilities`（仅窗口与受控退出/桥接命令） | WebView 无自由文件系统与 shell 权限 |
| 无 Shell 拼接 | `ftflow-desktop-core` 以固定参数数组直接拉起 Python 入口，零 `shell=True` | 杜绝命令注入（`AGENTS.md §2.6 R3`） |
| 零黑框体验 | Windows 启动子进程附带 `CREATE_NO_WINDOW` 创建标志 | 双击启动与退出全程无控制台黑框闪现 |
| 训练不中断（R1） | `desktop_safe_quit` 仅向受管 Web 子进程 PID 发送 `SIGTERM` | `ftflow daemon` 与在跑训练/评测任务保持运行 |

### 4. 分层、事实分级与 CI 验证边界（`AGENTS.md §0.3`）

- **目录契约**：新增顶层目录 `desktop/`（已同步登记 `AGENTS.md §3.1`），不向 `pyproject.toml`、`uv.lock` 或 `web/package.json` 引入任何新依赖。
- **离线实测范围（当前 Linux VM）**：仅 `desktop/crates/ftflow-desktop-core`（纯 Rust 标准库，零外部 crate 依赖）可通过 `cargo test` 离线验证，辅以 `desktop/scripts/prepare_python_runtime.py --dry-run` 与 GitHub Actions YAML 语法校验。
- **待联网 CI / 真机实测范围**：当前无 GPU Linux VM 无法访问 `crates.io` 且缺少 WebKitGTK 开发库，`desktop/src-tauri` 构建、三端安装包（`.exe`/`.msi`/`.dmg`/`.AppImage`/`.deb`）与 SignPath 签名流程均已编排进 `.github/workflows/desktop-release.yml`，待推送联网三端 CI 并登记于 `AGENTS.md §1.3`。

## 被否方案

- **PyInstaller `--onefile`**：Defender 误报率高、冷启动解包慢、静态模板打包路径脆，PRD `REQ-XPLAT-002` 已明确禁止。
- **Electron**：壳体安装包增加约 150 MB，且资源占用高于复用系统 WebView 的 Tauri 2。
- **自购 OV/EV 证书或 Azure Artifact Signing**：按 `OQ-05` 归档结论，Artifact Signing 仅限美加且 EV 不再享有即时 SmartScreen 信誉，改为 SignPath Foundation 免费开源代码签名。

## 后果、风险与回滚

- **正面后果**：为非技术用户提供零终端双击安装入口；`ftflow-desktop-core` 零第三方 crate 依赖即可在全平台 CI 秒级回归；关闭桌面窗口严格守住 R1。
- **风险与缓解**：
  1. **离线环境无法本地编译 `src-tauri`**：通过 `ci.yml` 新增的 `desktop-core` 三端矩阵先守住核心逻辑，由 `desktop-release.yml` 在联网 runner 完成全量构建。
  2. **SignPath 审批门槛**：`sign-windows` job 由 `startsWith(github.ref, 'refs/tags/v') && vars.SIGNPATH_ENABLED == 'true'` 显式门控，无凭据时跳过签名但不阻塞源码 CI 与未签名试构建。
- **回滚**：`desktop/` 与 `.github/workflows/desktop-release.yml` 对 Python 控制面与 `web/` 完全解耦，可随时独立回退；用户侧继续通过 M4-A `ftflow web --app` 或 `uvx ftflow` 启动控制台。

## 验收判据（GWT）

| 层级 | Given / When / Then | 验证方式 | 状态 |
| --- | --- | --- | --- |
| 离线核心与弹窗（VM） | Given 纯标准库 `ftflow-desktop-core` 与 `DesktopShellControls.tsx`，When 执行 `cargo test --locked --manifest-path desktop/crates/ftflow-desktop-core/Cargo.toml` 与 Vitest，Then 端口分配、令牌脱敏、探活、`evaluate_quit_plan` 与交互确认弹窗逻辑全绿且零外部 crate 下载（`18 passed`、0 警告） | `cargo test --locked` + Vitest (`DesktopShellControls.tsx`) | 离线已验（2026-12-29） |
| 三端联网 CI | Given 推送源码或 `v*` tag，When 触发 `ci.yml`（`desktop-core`）与 `desktop-release.yml`（`build-desktop`），Then Linux/macOS/Windows 均完成 `web/dist` 构建、`prepare_python_runtime.py` 校验与 Tauri 2 安装包产出 | GitHub Actions 三端运行日志 | 待联网 CI（§1.3） |
| 原生安装包与签名 | Given `SIGNPATH_ENABLED=true` 且获 Approver 批准的 `v*` tag，When 安装并双击启动桌面包后在有训练任务时关闭窗口，Then 无黑框直达主界面、仅 Web 控制面退出而训练任务保持运行（R1），Windows 安装包通过 SignPath 签名校验 | 三端真机录屏/日志 + SignPath 回执 | 待联网 CI 与真机（§1.3） |
