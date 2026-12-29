REQ: REQ-XPLAT-001, REQ-XPLAT-002

# ADR-0034 M4-A 跨平台锁与启动、Agent `--compact`、薄云卡 FinOps 与零依赖文档造数

- 状态：Accepted (M4-A)（2026-12-29）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/core/{platform_ops,locks,generator,verify}.py`、`src/ftflow/supervisor/monitor/evaluator.py`、`src/ftflow/supervisor/{service,worker,daemon}.py`、`src/ftflow/deploy/_remote_ssh.py`、`templates/project/launch.py.tpl`（已落地，保留 `launch.sh.tpl`）、`.github/workflows/ci.yml`、`src/ftflow/cli/{_compact,_desktop,_parser,_cmd_ops,_cmd_chat,main}.py`、`skills/ftflow/SKILL.md`、`src/ftflow/deploy/cloud_providers.py`（已落地）、`src/ftflow/api/routes_targets.py`、`src/ftflow/core/doc_ingest.py`（已落地）、`src/ftflow/api/routes_data.py`、`AGENTS.md §1.1 / §1.3 / §6.7`、对应单测与契约测试
- 既有底座（已落地）：`src/ftflow/core/platform_ops.py`（已实现 Win32 `LockFileEx` 共享/独占非阻塞锁、POSIX `fcntl.flock` 与 `kill_process_group`）、`src/ftflow/core/locks.py`（已实现 NTFS 安全百分比编码、`shared:` 前缀与规范资源名校验）、`src/ftflow/core/xlsx_guard.py`（ZIP 流式解压防炸弹口径）、`src/ftflow/deploy/remote_export.py`（M3-C 远端导出/回收/清理与 R4 审批门）、`AGENTS.md`（基线日期 `2026-12-29`，预算 `<= 360 行 / < 30 KiB`）
- 相关：`docs/spec/prd-v1.0.md §6.9`（`REQ-XPLAT-001`、`REQ-XPLAT-002`、`REQ-XPLAT-003`）、`§8.1`（方案 A1 先行 / A2 后置）、`§12.2`（阶段 0/M3-C → M4-A → M5 → v2.0 路线图）；`docs/guide/strategy-and-painpoints-research-2026.md`（Runpod `stopAt` / AutoDL `autodl.art` / Vast.ai 调研结论）；`AGENTS.md` §0.1–§0.3、§1.1–§1.3、§2.1–§2.6（R1/R2/R3/R4/R6/R11）、§3.1–§3.6（G1–G6）、§4 #2–#5/#8、§5.1、§6.0、§6.3；ADR-0026（`xlsx_guard` ZIP 防护）、ADR-0029（两阶段合成蒸馏）、ADR-0032（M3-A 云卡向导）、ADR-0033（M3-B 双引擎与 `managed_venv`）

## 背景

随阶段 0 / M3-C（`REQ-CLOUD-004` 远端导出回收清理、`REQ-EVAL-103` 双向换序盲评裁判与 Playground 回流飞轮）收口，仓库启动 M4-A（瘦身先行）阶段。当时对照 `2026-12-29` 初始基线代码实测，存在以下 5 类结构性缺口（本 ADR 落地过程中各项进展如下标注）：

1. **Windows 文件锁命名与共享语义（已修复）**：
   - 原先 `edit:demo` 等含冒号（`:`）的规范资源名直接拼入 `<canonical>.lock` 会在 NTFS 上触发备用数据流（ADS）；`src/ftflow/core/locks.py`（`_safe_lock_filename` / `_validate_resource`）现已实现 NTFS 安全百分比编码（`edit:demo` → `edit%3Ademo.lock`，先转义 `%` → `%25`）并拦截 Windows 保留设备名与尾部点/空白。
   - 原先 Win32 缺少共享非阻塞锁（`LOCK_SH | LOCK_NB`）；`src/ftflow/core/platform_ops.py`（`_lock_fd_win32`）现已通过 `ctypes` 调用 `kernel32.LockFileEx` 实现共享/独占非阻塞与阻塞锁，将 `ERROR_LOCK_VIOLATION (33)` / `ERROR_SHARING_VIOLATION (32)` 统一映射为 `BlockingIOError`。
   - Windows `CreateProcess` 不支持 POSIX `pass_fds` 继承，`locks.ResourceLock.fds()` 的跨进程继承模型在 Windows 上无法保活 Worker 持锁语义。
2. **生成工程与三端 CI（已补齐）**：
   - 原先 `templates/project/` 仅有 POSIX `launch.sh.tpl`；现已新增跨平台 `templates/project/launch.py.tpl`（保留 `launch.sh.tpl`），且 `.github/workflows/ci.yml` 除 `ubuntu-latest`（`backend`/`web`）外已包含 `cross-platform` 矩阵（`macos-latest`、`windows-latest`），覆盖锁竞争、进程启停、模板与 CLI 子集验证。
3. **Coding Agent 输出预算与桌面直达启动体验缺失**：
   - CLI 默认结构化输出未约束字节上限，外部 Coding Agent 在长列表/诊断场景下易消耗过多上下文 token。
   - 小白与轻度开发者尚无零重型壳的本机直达入口（无黑框/独立窗口启动 Web 控制台），而过早引入 PyInstaller `--onefile` 或 Tauri 2 会带来杀软误报、冷启动慢以及签名证书门槛（Microsoft Artifact Signing 仅限美加，macOS 15+ 取消右键绕过 Gatekeeper）。
4. **云卡 FinOps 缺少薄治理适配器**：
   - 自租云卡场景下缺乏统一的停机防烧钱原语：Runpod REST v1（`https://rest.runpod.io/v1`）需强制 `stopAt` 死人开关时间戳与 `restarts=False` 退出即停；AutoDL `autodl.art` 官方明示 `start_command` 退出不自动关机；Vast.ai 需按可靠性阈值过滤节点。同时必须确保开卡、停机等高成本动作走 R4 审批门（`confirm=False` fail-closed；续租/删卷留作后续按需）。
5. **非结构化文档造数缺少零依赖默认路径**：
   - 已有结构化表格（CSV/JSON/JSONL/XLSX）工作台，但用户常见的 Markdown / TXT / HTML / DOCX / PDF 资料尚无安全解析与章节级防泄漏切分入口；若将 `docling`/`mineru` 直接打入控制面运行依赖，会导致核心安装体积骤增并破坏轻量化目标（`uv.lock` 仅 35 包）。

## 决策

```mermaid
flowchart TD
    subgraph XPLAT["D1 / D2: 跨平台执行底座 (REQ-XPLAT-001)"]
        LOCK["core/locks.py: 百分比编码 (edit:demo -> edit%3Ademo.lock)"]
        OPS["core/platform_ops.py: POSIX flock / Win32 LockFileEx"]
        HANDOFF["Windows Worker 自持锁交接 (替代 pass_fds)"]
        LAUNCH["templates/project/launch.py.tpl + 保留 launch.sh.tpl (G1-G6)"]
        CI[".github/workflows/ci.yml: ubuntu / macos / windows"]
        LOCK --> OPS --> HANDOFF
        LAUNCH --> CI
    end

    subgraph ENTRY["D3: Agent 输出与轻量桌面入口 (REQ-XPLAT-002)"]
        COMPACT["CLI --compact (严格 <= 4096 UTF-8 bytes + 文件指针)"]
        LAUNCHER["ftflow web --app / --open (Chromium/Edge --app 或系统浏览器)"]
    end

    subgraph FINOPS["D4: 纯标准库薄云卡 FinOps (R4 fail-closed)"]
        PORT["BaseCloudAdapter (纯 urllib.request/json, 零新依赖)"]
        RP["Runpod REST v1 (https://rest.runpod.io/v1): stopAt + restarts=False"]
        AD["AutoDL autodl.art: 告警 + 远端自关机策略"]
        VA["Vast.ai: reliability >= 0.98 过滤"]
        GATE{"confirm=True?"}
        PORT --> GATE
        GATE -- "否" --> DENY["FtwError (EXIT_APPROVAL=6)"]
        GATE -- "是" --> RP
        GATE -- "是" --> AD
        GATE -- "是" --> VA
    end

    subgraph DOC["D5: 文档造数与防泄漏桥接"]
        BUILTIN["零依赖内置解析: MD / TXT / HTML / DOCX (代码块感知 + ZIP 防炸弹)"]
        PDF["可选隔离 PDF 子进程: docling / mineru (独立 venv)"]
        SPLIT["章节级 group_id 防泄漏切分 (train/eval 严格隔离, R2)"]
        DISTILL["两阶段合成 / 蒸馏种子桥接 (distill/)"]
        BUILTIN --> SPLIT
        PDF --> SPLIT
        SPLIT --> DISTILL
    end
```

*图 1：M4-A 五项核心设计决策组件关系与边界流向：跨平台锁与三端 CI、Agent `--compact` 与轻量独立窗口启动器、R4 守卫的纯标准库 FinOps `BaseCloudAdapter`、零依赖内置文档解析加可选隔离 PDF 子进程与防泄漏切分桥接（触发：`REQ-XPLAT-001`、`REQ-XPLAT-002` / `ADR-0034` / `AGENTS.md §2.6 R2/R4/R6`、`§6.3`）。*

### D1：NTFS 安全锁文件名编码、Win32 `LockFileEx` 与 Windows Worker 锁交接

1. **锁文件名百分比编码（`core/locks.py`）**：
   - 保持内部规范资源名语义不变（如 `edit:demo`、`gpu:0`），仅在映射至文件系统路径 `<root>/state/locks/<encoded>.lock` 时执行可逆百分比编码（`urllib.parse.quote` 或显式白名单转义，确保冒号等 NTFS 保留字符编码为大写十六进制，如 `edit:demo` → `edit%3Ademo.lock`，且 `%` 本身编码为 `%25` 防止碰撞）。
   - 仍先经 `_validate_resource` 拦截空名、`/`、`\`、`..` 与 `\x00`，并规避 Windows 保留设备名（`CON`/`PRN`/`AUX`/`NUL`/`COM1-9`/`LPT1-9`）。
   - 兼容性：无保留字符的普通资源名（如 `demo`、`train`）编码结果与既有文件名完全一致，避免破坏已有锁文件路径断言。
2. **Win32 `LockFileEx` 共享/独占非阻塞锁（`core/platform_ops.py`）**：
   - 在 `sys.platform == "win32"` 时使用纯标准库 `ctypes` 调用 `kernel32.LockFileEx`（配合 `msvcrt.get_osfhandle(fd)` 获取 Win32 `HANDLE`、`OVERLAPPED` 结构体偏移量置 0、锁定长度 1 字节）：
     - 独占非阻塞：`LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY`；
     - 共享非阻塞：`LOCKFILE_FAIL_IMMEDIATELY`（不置 `LOCKFILE_EXCLUSIVE_LOCK`）。
   - 竞争失败（`ERROR_LOCK_VIOLATION = 33`）统一映射为 `BlockingIOError`，由 `core/locks.py` 转化为 `FtwError(..., code=EXIT_CONCURRENT)`（退出码 `17`）；关闭 fd / 释放时由内核自动解锁，杜绝 PID 文件假占用。
   - POSIX（Linux / macOS）继续使用 `fcntl.flock(fd, (LOCK_SH|LOCK_EX) | LOCK_NB)`，保持零行为变更。
   - 零顶层 `fcntl` / `msvcrt` / `ctypes.windll` 导入，保证三端模块导入安全。
3. **Windows Worker 锁资源交接与跨平台执行面（`supervisor/{monitor/evaluator,service,worker,daemon}.py`、`deploy/_remote_ssh.py`）**：
   - POSIX 沿用父进程持锁并通过 `pass_fds` 继承给子进程的语义。
   - Windows 上 `subprocess.Popen(..., pass_fds=...)` 不可用：改为在派发参数/环境契约中传递需持有的规范资源列表，由 Worker 进程启动后第一时间自行调用 `locks.acquire(...)`（若与在跑任务冲突则退 `17`），或仅在父进程侧等待启动就绪握手后交接；交接窗口内禁止无锁并行启动第二个同工程/同 GPU 任务（遵循 `AGENTS.md §2.6 R6`）。

### D2：生成工程跨平台 `launch.py` 与三端 CI 矩阵

1. **新增 `templates/project/launch.py.tpl`（已落地，保留 `launch.sh.tpl`）**：
   - 使用纯 Python 标准库（严禁 `import ftflow`，遵守 **G1**；全路径基于 `Path(__file__).resolve().parent` 相对解析，遵守 **G3**；零新增依赖，遵守 **G4**；移走平台目录后独立可运行，遵守 **G5**；不含 `agent` 段/目录，遵守 **G6**）。
   - 负责统一跨平台启动流程（解析子命令、检查 Python/虚拟环境、设置相对路径环境变量、转发子进程退出码与信号清理），同时保留 `launch.sh` 确保既有 POSIX 脚本与 **G2** 文档命令向后兼容。
   - 同步更新 `AGENTS.md §6.7` 生成工程目录契约树（`launch.sh launch.py`）。
2. **三端 CI 矩阵（`.github/workflows/ci.yml`）**：
   - 将后端任务扩展为 `os: [ubuntu-latest, macos-latest, windows-latest]` 矩阵（Python 3.12 + `uv sync --frozen`）。
   - 在三端验证跨平台文件锁（含冒号编码、`shared:` 并发读与独占互斥）、Worker 进程启停、模板生成 `launch.py` 与 `ftflow verify --standalone` 契约；容器专属测试继续通过环境变量开关隔离。
   - `scripts/fitness_check.sh`、`uv run ruff check .`、`uv run mypy` 与 wheel 资源打包校验在 `ubuntu-latest` 必跑且退出码 0（Windows 跑对应 Python 门禁）。

### D3：Coding Agent `--compact` 与 `ftflow web --app`/`--open` 轻量独立窗口启动器

1. **CLI `--compact` 输出预算（已落地：`src/ftflow/cli/_compact.py`，严格 `<= 4096` UTF-8 bytes）**：
   - 面向外部 Coding Agent 调用，为只读/状态/诊断等 JSON 输出子命令提供 `--compact` 开关（联动 `_parser.py`、`main.py`、`_cmd_ops.py`、`_cmd_chat.py` 与 `skills/ftflow/SKILL.md`）。
   - 序列化后严格校验 `len(encoded) <= 4096`（按 **UTF-8 字节数**而非字符数计算，防止中文多字节字符撑破限制）：超限时按确定性优先级保留核心状态字段（`ok`、`status`、`code`、`summary`、`error`、`truncated: true`、`full_bytes` 及相对证据文件路径指针 `ref`），将明细列表逐项裁剪或截断，确保输出仍为合法 JSON 且 `<= 4096` UTF-8 bytes。
   - `--compact` 不改变默认非 compact 模式字段契约，不隐藏关键退出码与 R4 审批提示。
2. **`ftflow web --app` / `--open` 轻量独立窗口启动器（已落地：`src/ftflow/cli/_desktop.py`）**：
   - 100% 复用现有 FastAPI + Vite React 控制面，仅在 Python 标准库层增加启动选项：
     - `--open`：启动服务并探活 `127.0.0.1:<port>` 就绪后，调用 `webbrowser.open(url)` 打开系统默认浏览器；
     - `--app`：优先按固定顺序探测本机 Chromium 系浏览器可执行文件（Edge / Chrome / Chromium，零 shell 拼接，数组参数启动 `--app=<url>`），实现无地址栏独立应用窗口体验；未探测到时显式提示并回退系统默认浏览器。
   - 关闭浏览器窗口或退出托盘时，若后台仍有 `running` 训练/评测任务，仅提示确认且默认不强杀后台 Worker（严格遵循 **R1**）。
   - 分发策略对齐方案 A1（`uvx ftflow` / WinGet / Homebrew Cask），明确避开 PyInstaller `--onefile`（易触发 Windows Defender 误报且冷启动慢）与过重桌面壳（Electron 安装包增加约 150 MB）；M4-B（Tauri 2 + `python-build-standalone` + `uv` + SignPath Foundation 免费代码签名）保持按需后置至 v2.0。

### D4：纯标准库薄云卡 FinOps `BaseCloudAdapter` 与 R4 fail-closed

1. **零新增依赖与薄契约边界**：
   - 实现已落盘于 `src/ftflow/deploy/cloud_providers.py`，路由挂于 `src/ftflow/api/routes_targets.py`（遵循 `AGENTS.md §3.1`：`core/` 零云厂商逻辑与零反向依赖，`deploy/` 不 import `supervisor`/`agent`）。
   - 仅使用 Python 标准库（`urllib.request`、`urllib.error`、`json`、`dataclasses` / `typing.Protocol`），定义薄 `BaseCloudAdapter`（`list_offers`、`plan_provision`、`provision`、`stop_instance`；续租与删卷留作后续按需扩展）。
   - API Token 仅从环境变量或系统凭据库按需读取，严禁写入仓库、`project.yaml`、`cmd.json` 或日志（`AGENTS.md §2.1 #1`）；HTTP 调用统一设显式超时与响应体大小上限，并记脱敏耗时与 correlation id（`§2.5 #2`）。
2. **首批三家云卡适配器策略**：
   - **Runpod REST v1（`https://rest.runpod.io/v1`）**：创建时显式强制 `stopAt` 死人开关时间戳与 `restarts=False`（退出即停）策略，并核算持久化 Network Volume 月费（续租与删卷留作后续按需）。
   - **AutoDL（`autodl.art` Pro API）**：因官方明示 `start_command` 退出后实例**不会自动关机**，适配器必须返回显式风险告警字段，并配合远端自关机策略（任务终态后经用户授权触发的兜底关机命令/脚本，非静默覆盖用户交互实例）。
   - **Vast.ai**：筛选报价与实例列表时硬约束 `reliability >= 0.98`（可配置只允许更严格阈值或显式覆盖并附告警），规避高掉线率节点导致训练中断与资金浪费。
3. **R4 审批门（`confirm=False` fail-closed）**：
   - 当前已实现的变更写操作（开卡 `provision`、停机 `stop_instance`；续租与删卷留作后续按需）默认 `confirm: bool = False`。
   - `confirm=False` 时一律**在发起任何变更 HTTP 请求前**抛出 `FtwError(..., code=EXIT_APPROVAL)`（退出码 `6`），预演通过 `POST /api/cloud/providers/{provider}/plan`（调用 `plan_provision`）仅返回预估费用、单价币种、风险告警与拟执行动作摘要；真实执行记录脱敏审计日志。

### D5：零依赖内置文档解析、可选隔离 PDF 子进程与防泄漏切分桥接

1. **零新增依赖内置解析器（已落地：`src/ftflow/core/doc_ingest.py`，路由挂于 `src/ftflow/api/routes_data.py`）**：
   - 控制面默认内置纯标准库文档解析器，支持 **Markdown (`.md`)、TXT (`.txt`)、HTML (`.html`/`.htm`)、DOCX (`.docx`)**，维持 `uv.lock` 零膨胀（35 包不变）；因环境未安装 `python-multipart` 且遵循零新增依赖约束，上传入口当前采用纯标准库有界流式 `multipart/form-data` 解析。
   - **Markdown 代码块感知**：逐行状态机跟踪围栏代码块（`` ``` `` 与 `~~~`），忽略围栏内部的 `#` 标题行与伪结构标记，防止把示例脚本/配置注释误判为章节边界。
   - **DOCX ZIP 防炸弹**：复用 `src/ftflow/core/xlsx_guard.py` 同款防护口径（校验路径穿越/绝对路径/符号链接、限制成员数、头部与流式实际解压字节上限、超过阈值后的真实压缩比上限），拒绝损坏或恶意压缩包而不全量解压入内存。
   - **HTML 纯标准库提取**：使用 `html.parser` 剔除 `<script>`/`<style>` 后按标题标签（`h1`–`h6`）与段落提取纯文本，避免引入外部解析库或注入风险。
2. **可选隔离 `docling` / `mineru` PDF 子进程**：
   - PDF 版面解析不打入控制面核心依赖，仅在用户显式启用并已准备独立解析虚拟环境时，以**独立子进程**（固定 argv 数组，禁 `shell=True`，限超时与输出大小）调用 `docling` 或 `mineru` 输出中间 Markdown/JSON。
   - 未安装对应隔离环境时，明确返回可读错误与安装指引（fail-closed，统一退 `EXIT_PREFLIGHT = 10`），不静默跳过、不私自联网下载数百 MB 模型/依赖包。
3. **章节级 `group_id` 防泄漏切分与两阶段蒸馏种子桥接**：
   - 解析结果按章节生成稳定确定性的 `group_id`（基于规范化文档相对标识 + 章节路径哈希）。
   - 数据切分按 `group_id` 分组执行，确保同一文档同一章节的所有片段/候选问答严格落入同一个分片（`train` 或 `eval`），杜绝跨段语义重叠泄漏（遵循 `AGENTS.md §2.6 R2`）。
   - 结构化章节块直接输出可衔接既有两阶段合成/蒸馏流水线（ADR-0029）的种子文件（写入项目 `distill/` 或用户指定数据暂存区），支持 dry-run 预览章节数、字符统计与预期切分比例。

## 被否方案

- **继续在 Windows 回退 `msvcrt.locking` 1 字节独占锁且不编码锁名**：会导致 `edit:demo` 触发 NTFS ADS 文件名冲突，且并发只读请求误退 `17`，无法通过跨平台锁契约。
- **M4-A 直接打包 PyInstaller `--onefile` 或 Electron/Tauri 2 安装包**：PyInstaller `--onefile` 存在 Defender 误报与冷启动慢问题；Electron 增加约 150 MB 体积；Tauri 2 受限于跨平台签名公证门槛（Artifact Signing 仅限美加、macOS 15+ 取消右键绕过），按方案 A1 后置至 M4-B 按需落地。
- **在 FinOps 适配器引入第三方云 SDK 或 `httpx`**：增加控制面依赖面并放大供应链风险，违反 `AGENTS.md §5.1` 极简阶梯；三家云卡 REST/JSON 接口均可用纯标准库 `urllib` 覆盖。
- **将 `docling` / `mineru` 直接写入 `pyproject.toml` 核心依赖**：会把 35 包轻量化控制面膨胀数百 MB（违背 `NFR-07` 与「仅用云卡 0 MB」目标）；改为零依赖内置常见格式 + 可选隔离 PDF 子进程。
- **对文档片段按随机行级切分 train/eval**：同一章节相邻段落会同时出现在训练集与验证集，造成评测虚高；改为章节级 `group_id` 强制同组切分。

## 后果、风险与回滚

- **正面后果**：为 Linux/macOS/Windows 三端提供统一锁语义与独立启动入口；控制面与 `uv.lock` 保持零新第三方依赖；Coding Agent 交互上下文开销受控（`<= 4096` UTF-8 bytes）；云卡租赁具备死人开关/退出告警/可靠性过滤与 R4 硬审批门；文档造数默认离线零依赖可用且与两阶段蒸馏及防泄漏门禁贯通。
- **风险与缓解**：
  1. **Win32 `ctypes` 签名与结构偏移错误**：仅在 `win32` 分支按标准 `OVERLAPPED` 结构声明 `argtypes`/`restype`，并由 `windows-latest` CI 矩阵实跑锁竞争测试拦截。
  2. **Windows 与 POSIX 锁文件名迁移**：百分比编码保持普通字母/数字/连字符/下划线/点不变，仅转义 `:`/`%` 等特殊字符；升级期间旧锁文件在进程退出后可安全清理。
  3. **AutoDL 非自动关机与云 API 字段漂移**：AutoDL 适配器强制暴露告警并支持远端自关机策略；全部三家云卡 API 契约测试以离线 mock + 真实低成本云卡手工冒烟双轨核验。
  4. **DOCX 恶意构造与超大 PDF 解析阻塞**：DOCX 复用流式实际字节与压缩比校验；PDF 隔离运行于独立子进程并施加超时、退出码校验与临时目录清理。
  5. **未真机验证边界声明**：当前 `2026-12-29` 基线仅在无 GPU Linux VM 完成离线验证；Windows 原生 `LockFileEx`、AutoDL/Runpod/Vast.ai 实盘 API 与 `docling`/`mineru` 真实 PDF 解析均须在对应环境实测通过后再移除待验证状态（见 `AGENTS.md §1.3`）。
- **回滚**：各项子能力（D1–D5）按模块独立提交，无 Canonical Spec 破坏性变更与 DB DDL 变更，任一子项可独立 `git revert`；保留 `launch.sh` 可无损回退既有启动方式。

## 验收判据（GWT）

1. **`REQ-XPLAT-001`（跨平台锁与资源交接）**：Given 资源名 `edit:demo` 与 `shared:read`，When 在 Windows/macOS/Linux 调用 `locks.lock_path` 与并发 `acquire`，Then 锁文件名映射为 `edit%3Ademo.lock`（无 NTFS 冒号），同资源双共享锁同时获锁成功、共享与独占互斥退 `EXIT_CONCURRENT = 17`，Windows Worker 不依赖 `pass_fds` 仍保持持锁互斥语义。
2. **`REQ-XPLAT-001`（跨平台启动与三端 CI）**：Given 生成的新工程与干净虚拟环境，When 执行 `python launch.py` 与 `ftflow verify <name> --standalone`，Then 满足 G1–G6（零 `import ftflow`、全相对路径、保留 `launch.sh`），且 `.github/workflows/ci.yml` 的 `ubuntu-latest` / `macos-latest` / `windows-latest` 矩阵退出码全为 `0`。
3. **`REQ-XPLAT-002`（Agent `--compact` 与轻量独立窗口）**：Given 超长结构化 CLI 输出或含大量中文字符结果，When 附加 `--compact`，Then 输出合法 JSON 且严格满足 `len(output.encode("utf-8")) <= 4096`（含截断标识与证据引用路径）；Given 本机执行 `ftflow web --app` 或 `--open`，Then 优先拉起 Chromium/Edge `--app` 窗口或回退系统默认浏览器，关闭窗口时后台在跑任务不受强杀（R1）。
4. **云卡 FinOps（D4，R4 审批门）**：Given Runpod/AutoDL/Vast.ai 薄 `BaseCloudAdapter`（零新第三方依赖），When `confirm=False` 调用开卡/停机动作（续租/删卷留作后续按需），Then 在发变更 HTTP 请求前即抛 `FtwError(..., code=EXIT_APPROVAL)`（退出码 `6`）；`dry_run` 正确输出 Runpod `stopAt`、AutoDL 非自动关机告警及 Vast.ai `reliability >= 0.98` 筛选结果。
5. **文档造数与防泄漏桥接（D5，R2）**：Given 含围栏代码块的 Markdown、合法/炸弹构造 DOCX 及 HTML/TXT 文档，When 执行内置零依赖解析与切分，Then 代码块内 `#` 不被误切为章节、炸弹 DOCX 被流式限额拒绝、输出片段按章节 `group_id` 严格归入单一分片（跨分片 `group_id` 重叠为 `0`），可桥接 `distill/` 种子；可选 PDF 未安装 `docling`/`mineru` 时 fail-closed 并返回可读安装提示。
