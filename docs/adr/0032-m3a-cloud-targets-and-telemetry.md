REQ: REQ-CLOUD-001, REQ-CLOUD-003

# ADR-0032 M3-A 自租云卡接入向导、一次性公钥引导、原子升级与 detached 实时遥测

- 状态：Accepted (M3-A)（2026-12-27）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/agent/service.py`、`src/ftflow/deploy/{remote,dispatch}.py`、`src/ftflow/supervisor/{daemon.py,monitor/evaluator.py}`、`src/ftflow/api/{app,routes_targets}.py`、`tests/{test_agent_service,test_remote,test_api_targets,test_monitor,test_daemon,test_api_monitoring}.py`（按任务扩展，可新增 `tests/test_remote_telemetry.py`）、`web/src/lib/{m3a_helpers,api}.ts`（`m3a_helpers.ts` 新建）、`web/src/components/{Icons,TopBar,TargetsPanel}.tsx`（`TargetsPanel.tsx` 新建）、`web/src/{App.tsx,styles.css}`、`web/scripts/check_m3a_cloud.mjs`（新建）
- 冻结文件（相对 `f23de11` 零改动）：`AGENTS.md`（已占 `388 行 / 32,559 字节`，距 32,768 字节上限仅余 209 字节，本里程碑禁改）、`pyproject.toml`、`uv.lock`（35 包）、`web/package.json`、`web/pnpm-lock.yaml`、`src/ftflow/core/spec.py`、`tests/golden/project_schema.json`、`templates/`、`docker/`、`src/ftflow/adapters/container.py`、`src/ftflow/core/{chat,vram,hardware,locks,jobs,logs,errors,workspace,selector,models,model_pull,importer,data_workbench,settings}.py`、`src/ftflow/agent/{planner,tools,dataset_hub,proposals,collect,apply}.py`、`src/ftflow/runtime/`、`src/ftflow/api/{common,routes_chat,routes_projects,routes_ops,routes_data,routes_code,routes_models,routes_export,routes_playground,routes_distill,routes_doctor,routes_lifecycle,routes_settings}.py`、`web/src/lib/{chat,m1a_helpers,m1b_helpers,m1c_helpers,m1d_helpers,m1e_helpers,m2a_helpers,m2b_helpers,m2c_helpers}.ts`、`web/src/components/{ChatView,ChatDataUploadCard,ChatActionCards,DataLabPanel,SynthDataWizard,PublicDatasetPanel,DataReports,ModelConfigPanel,ModelCatalogModal,ModelPullCard,PlaygroundPanel,ExportDeployPanel,DevExportCard,HomeView,LogsPanel,DoctorPanel,SettingsPanel}.tsx`
- 相关：`docs/spec/prd-v1.0.md §6.6`（行 186：`REQ-CLOUD-001`；行 188：`REQ-CLOUD-003`）、`§11`（行 325）、`§12.2`（行 365、367）；`AGENTS.md` §0.1–§0.2、§1.3（`detached 远端实时信号流`）、§2.1–§2.6（R1/R4/R6/R11）、§3.1、§3.4 #4、§4 #2–#5/#8/#11、§5.1–§5.2、§6.0；ADR-0012（GPU 映射）、ADR-0021（统一退出码）、ADR-0027（监控与自愈）

## 背景

核对 `f23de11` 实测代码后，`REQ-CLOUD-001` 与 `REQ-CLOUD-003` 仍存在以下 6 类结构性断点：

1. **SSH 解析缺失与指纹抓取阻断密码机**：
   - `src/ftflow/deploy/remote.py:308-328` 仅提供分字段 `add_remote`，无标准 `ssh -p <port> <user>@<host>` 命令解析器。
   - `src/ftflow/deploy/remote.py:162-178` 的 `_capture_host_key_entry` 在 `completed.returncode != 0`（`:170-176`）时直接抛 `FtwError` 返回，**未在抛错前读取 `tmp_known`**（`:177`）。对于仅开密码登录、尚未注入公钥的 AutoDL/RunPod 新实例，`BatchMode=yes` 认证失败退 `255` 时无法取出主机公钥指纹。
   - `src/ftflow/deploy/remote.py:460-492` 的 `probe` 仅探测 `uname`/`python3`/`nvidia-smi`/agent 目录，不返回 `podman`/`docker` 双引擎、`disk_free_gb` 或远端硬件画像摘要。
2. **agent 源码指纹漏盖 `core/vram.py`、非原子覆盖部署与缺少 GPU 互斥锁**：
   - `src/ftflow/agent/service.py:124-137` 的 `build_hash(root)` 仅遍历 `root.rglob("*.py")`（`:131` 注释限定 agent 子树），修改按文件加载的 `src/ftflow/core/vram.py`（`:219-232`）不会触发漂移检测；`status_payload`（`:140-152`）与 `GET /health`（`:588-592`）缺 `running_jobs` 计数（`/health` 也缺 `build`）。
   - `src/ftflow/agent/service.py:259-306` 的 `start_job` 虽校验 `run_dir` 后启动 `_watch_vram`（`:287-292`），但未把校验后的相对 `run_dir` 持久化到 `jobs/<id>.json`（`:293-304`），且未在远端获取非阻塞 GPU 独占 `flock`。
   - `src/ftflow/deploy/remote.py:689-770` 的 `deploy` 在 `:706` 直接 `scp` 覆盖运行中的 `~/.ftflow/agent/src/`，随后才在 `:719` 做 `--version` 握手、在 `:727` 查旧状态、在 `:741-748` 停旧进程，升级失败时会损坏在跑实例。
3. **`agent_call` 查询串过窄，缺少字节偏移增量遥测**：
   - `src/ftflow/agent/service.py:484-497, 611-614` 的 `read_log` 与 `/jobs/<id>/log` 仅支持 `?tail=N`，无 `?offset=N&max_bytes=M`，也无聚合端点 `/jobs/<id>/telemetry`。
   - `src/ftflow/deploy/remote.py:957` 的 `agent_call` 查询串白名单仅放行 `r"tail=[0-9]{1,9}"`。
4. **detached 远端任务运行期无增量拉取，`evaluator.py` 误读本机显存**：
   - `src/ftflow/deploy/dispatch.py:405-406` 在 `detach=True` 时直接返回，运行期不再轮询远端日志与显存采样（`AGENTS.md §1.3`）。
   - `src/ftflow/supervisor/daemon.py:402-415` 与 `src/ftflow/api/app.py:293-307` 仅调用 `monitor.poll` / `pipelines.advance_pipelines`，未驱动远端 detached 任务同步与终态自动回收。
   - `src/ftflow/supervisor/monitor/evaluator.py:435-449` 的 `_vram_pair` 在 `:444` 硬编码 `load_cached("local")`，导致远端任务显存告警误用本机缓存（对比 `src/ftflow/api/common.py:528-544` 的 `job_vram_total_mib` 已通过 `remote.json` 解析远端别名）。
5. **目标 API 缺解析/公钥引导/漂移字段与运行期升级确认门**：
   - `src/ftflow/api/routes_targets.py:34-141` 缺 `POST /api/targets/parse` 与 `POST /api/targets/{alias}/bootstrap-key`；`GET /api/targets` 未附带缓存 `hardware`、`local_build`、`drift`；`POST /api/targets/{alias}/deploy` 无 `confirm_with_running_jobs` 守卫（`running_jobs > 0` 时需拦截退 `EXIT_APPROVAL = 6` / HTTP `409`）。
   - 既有测试核对：`tests/test_api_targets.py` 中仅 `:126` 与 `:250` 的 deploy 用例带 `Idempotency-Key`，其余 `POST /api/targets`、`DELETE /api/targets/{alias}`、`POST /api/targets/{alias}/test`（含 `tests/test_error_codes_contract.py:183, 192`）均省略 `Idempotency-Key`。既有目标写路由须锁定为「可选且命中时生效（optional-honored）」。
6. **前端远端卡片分散 3 处且缺独立一级入口**：
   - `web/src/components/TopBar.tsx:19, 39-46` 的 `ActiveView` 与 `NAV_ITEMS` 仅含 6 项（无 `"targets"` / `"算力与云卡"`）；`web/src/components/Icons.tsx`（共 324 行，末项 `ShuffleIcon` `:311-321`）无 `ServerIcon`。
   - `web/src/App.tsx:1316-1436` 的 `renderRemoteTargetsCard()` 在 `:1936`、`:1979`、`:2249` 重复挂载 3 次，无 SSH 粘贴解析、无公钥引导、无 GPU/容器卡片、无漂移升级横幅，删除按钮（`:1418-1424`）无内联二次确认。

## 决策

```mermaid
sequenceDiagram
    participant U as "用户 / TargetsPanel"
    participant API as "FastAPI routes_targets"
    participant RM as "deploy.remote"
    participant SSH as "OpenSSH / PTY"
    participant H as "远端 Linux 云卡"

    U->>API: "POST /api/targets/parse (ssh -p ... user@host)"
    API->>RM: "parse_ssh_command(raw)"
    RM-->>U: "host / port / user / key_hint (拦截元字符)"
    U->>API: "POST /api/targets (登记主机记录)"
    U->>API: "POST /api/targets/{alias}/test (accept_new_host_key=false)"
    API->>RM: "ensure_host_key -> _capture_host_key_entry"
    RM->>SSH: "ssh -o UserKnownHostsFile=tmp_known -o StrictHostKeyChecking=accept-new"
    SSH->>H: "SSH 握手 (认证退出 255 前已写入 tmp_known)"
    RM-->>U: "退出 18 + HOST_KEY_CONFIRM_PREFIX + SHA256 指纹 (不写入 known_hosts)"
    U->>API: "POST /api/targets/{alias}/bootstrap-key (accept_new_host_key=true + SecretStr 密码)"
    API->>RM: "bootstrap_public_key"
    RM->>RM: "先钉 ~/.ftflow/known_hosts 并复用或生成 ~/.ftflow/id_ed25519 (0600)"
    RM->>SSH: "stdlib pty 一次性注入公钥 (擦除 stderr 密码后立即丢弃)"
    SSH->>H: "追加 authorized_keys (0600)"
    RM->>SSH: "BatchMode=yes 验证免密连通"
    RM-->>U: "写入 remotes.json 的 key 路径并清除密码 (200)"
    U->>API: "POST /api/targets/{alias}/test"
    RM->>H: "probe() + hardware.collect_remote() + 双容器探测"
    RM-->>U: "GPU / 显存 / CUDA / 磁盘 / podman 与 docker 就绪卡片"
```

*图 1：云卡粘贴 SSH 解析、首次主机指纹确认（认证失败退出 `255` 仍先读 `tmp_known`）、一次性公钥引导与免密探测时序（触发：`REQ-CLOUD-001` / `ADR-0032` / `AGENTS.md §2.4 #5`）。*

```mermaid
flowchart LR
    A["daemon.py 主循环 与 api/app.py _pipeline_loop"] --> B["dispatch.sync_remote_jobs(root, on_terminal=service.notify_job_terminal)"]
    B --> C{"非阻塞 flock remote_sync-{job_id}"}
    C -- "锁冲突跳过" --> Z["等待下一轮 5s 周期"]
    C -- "获锁" --> D["remote.job_telemetry (ControlMaster 127.0.0.1 + agent.token)"]
    D --> E["GET /jobs/{id}/telemetry?log_offset=N&vram_offset=M&max_bytes=K"]
    E -- "连续失败满 60s" --> L["_mark_lost (保持 GPU 独占锁)"]
    E -- "正常返回" --> F["ab 模式追加日志与 vram_samples.jsonl (truncated 时重置游标 0)"]
    F --> G["临时文件 + os.replace 原子写 run_dir/vram.json 与 telemetry_cursor.json"]
    G --> H["evaluator._vram_pair 读 remote.json alias 后调 load_cached(alias)"]
    H --> I["monitor.poll 告警 + routes_projects.stream_log SSE 增量推流"]
    E -- "远端进入终态" --> J["_collect() 校验 SHA-256 + on_terminal 回填会话"]
    K["POST /api/targets/{alias}/deploy (confirm_with_running_jobs)"] --> M["src.new 暂存 + --version 校验 + 停旧进程 + src/src.old 原子切换与回滚"]
```

*图 2：detached 远端任务周期增量拉取（`ControlMaster` + 字节游标 + `evaluator.py` 远端别名 VRAM + 现有 `stream_log` SSE）与 agent 原子升级回滚流（触发：`REQ-CLOUD-003` / `ADR-0032` / `AGENTS.md §1.3`）。*

### D1：`src/ftflow/agent/service.py` 远端 agent 底座（纯标准库）

- **纯标准库约束**：保持零第三方依赖（不引入 `pydantic`、`fastapi`、`paramiko`），仅依赖 Python 3.11+ 标准库与 `ftflow` 版本串；按文件路径加载 `core/vram.py`（`:219-232`），`src/ftflow/core/vram.py` 维持冻结零改动。
- **源码指纹覆盖 `core/vram.py`（`:124-137`）**：`build_hash(root)` 哈希 `sorted(root.rglob("*.py"))` 全部文件；若 `(root.parent / "core" / "vram.py")` 存在则追加相对键 `"../core/vram.py"` 与其 SHA-256 摘要（当单测传入仅含 `agent/` 的临时目录时，`core/vram.py` 不存在，现有 `tests/test_agent_service.py:42-50, 82` 断言保持通过）。
- **状态与健康检查扩展**：
  - 抽取 `_running_jobs_count(state_dir: Path) -> int`（统计 `list_jobs(state_dir)` 中 `status == "running"` 条目，或跳过当前异常文件避免影响健康探活）。
  - `GET /health`（`:588-592`）在既有字段 `{version, python, executable, ok, pid, time}` 基础上新增 `"build": build_hash(Path(__file__).resolve().parents[0])` 与 `"running_jobs": _running_jobs_count(state_dir)`。
  - `status_payload(state_dir)`（`:140-152`）新增 `"running_jobs": _running_jobs_count(state_dir)`（未运行时为 `0`）。
- **持久化 `run_dir` 与远端 GPU 非阻塞独占锁（`:259-306`）**：
  - 新增校验助手 `_safe_run_dir(workdir: Path, run_relative: str) -> Path | None`：拒绝绝对路径、`..` 逃逸与符号链接链越界（`is_relative_to(workdir.resolve())` 且拒绝 `candidate.is_symlink()` 或父链越界），合法时返回相对 POSIX 路径并写入 `jobs/<id>.json` 的 `"run_dir"` 字段（未传或非法则不写或置 `None` 且跳过采样，保持 `tests/test_agent_service.py:184-207` 兼容）。
  - 当 `spec.get("exclusive_gpu", True)` 为真时（默认 `True`；显式 `False` 仅供无 GPU/测试任务跳过），在启动子进程前尝试对 `<state_dir>/locks/gpu.lock` 执行 `fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)`；竞争失败时关闭 fd 并抛专用 `GpuBusyError(blocking_job_id)`，`_Handler.do_POST` 返回 HTTP `409` JSON `{"error": ..., "code": 17, "blocking_job_id": ...}`；同时将占用该锁的 `job_id` 记入 `<state_dir>/locks/gpu.owner`。
  - 成功获取的 fd 存入进程级 `_JOB_LOCK_FDS: dict[str, int]`（在 `_PROCS` 同模块维护），并在子进程启动抛错、`job_status` 观察到终态、`stop_job` 完成退出、以及 `server.serve_forever` 退出时释放并关闭 fd；若 agent 重启，先按旧 `gpu.owner` 对应 pid 存活状态做只读判断，绝不杀在跑任务（R1）。
- **字节偏移增量日志与聚合遥测端点**：
  - `read_log_chunk(state_dir: Path, job_id: str, *, offset: int = 0, max_bytes: int = LOG_TAIL_LIMIT) -> dict[str, Any]`：按字节 `seek(offset)` 读取至多 `max_bytes` 字节，返回 `{"text", "next_offset", "size", "truncated"}`。当 `size < offset` 时判定为日志截断/轮转，置 `"truncated": True` 并从偏移 `0` 重读返回。
  - `GET /jobs/<id>/log`（`:611-614`）：若带 `offset` 参数则返回 `{"log": chunk["text"], **chunk}`（或仅在带 `offset` 时附带偏移元数据，保持 `?tail=N` 原响应 `{"log": str}` 不变以兼容 `tests/test_agent_service.py:330-331` 与 `tests/test_remote.py:819-836`）。
  - 新增 `GET /jobs/<id>/telemetry?log_offset=N&vram_offset=M&max_bytes=K`（受 Bearer token 鉴权保护，`_query_int` 限幅 `0 <= max_bytes <= LOG_TAIL_LIMIT`）：返回 `{"job": status, "log": log_chunk, "vram": vram_dict_or_none, "vram_samples": samples_chunk}`。读取 `vram.json` 与 `vram_samples.jsonl` 前，必须以 `jobs/<id>.json` 中持久化的 `run_dir` 对 `workdir` 做 `resolve()` 归属校验与逐段 `is_symlink()` 拒绝（`truncated: true` 时重置 `next_offset`）；缺失文件返回 `vram: None` / 空 `samples_chunk`（`size=0, next_offset=0, truncated=false`）。

### D2：`src/ftflow/deploy/remote.py` SSH 解析、指纹修复、一次性公钥引导与原子升级

- **`parse_ssh_command(raw: str) -> dict[str, Any]`**：
  - 仅接受标准 SSH 命令形态（允许可选前导/尾随空白、`ssh` 前缀可带或不带）：`-p <port>`、可选 `-i <key_path>`（只做路径格式校验与 `expanduser`，不读取文件内容、不透传任意 OpenSSH 选项）以及 `<user>@<host>`。
  - **严格拒绝（抛 `FtwError(..., code=EXIT_CONFIG)`）**：包含换行/回车/控制字符（`ord(ch) < 0x20 or ord(ch) == 0x7f`）、shell 元字符（`;`、`|`、`&`、`$`、`` ` ``、`<`、`>`、`'`、`"`、`\`、`(`、`)`、`{`、`}`、`[`、`]`）、任意未允许选项（如 `-o ProxyCommand`、`-o`、`-L`、`-R`、`-D`、`-J`、`-F`、`--`）、空或全空白 `user`/`host`、非法 `user`（不匹配 `^[A-Za-z0-9._-]{1,32}$`）、非法 `host`（长度 `> 253` 或含非法字符，仅允许字母数字与 `.-:` IPv6 字面量无空白）、以及超出 `1..65535` 的端口。
  - 返回 `{"host": str, "user": str, "port": int, "key": str | None}`。
- **修复 `_capture_host_key_entry`（`:162-178`）**：
  - 调整顺序：先调用 `_run(ssh_argv(target, "true", accept_new=True, known_hosts=tmp_known))`，**立即**读取 `tmp_known` 中的 `line = _host_key_line(host, port, tmp_known)`。
  - 若 `line` 非空且 `fingerprint_of(line)` 非空，即使 `completed.returncode != 0`（如仅密码登录主机在 `BatchMode=yes` 下返回 `255 Permission denied`），仍正常返回 `(fingerprint, line)`，供上层展示并人工确认指纹。
  - 若 `tmp_known` 无公钥行（如网络拒绝连接、超时、DNS 失败）且 `completed.returncode != 0`，则沿用原路径按 `_failure_code(message)` 抛 `FtwError`（维持退出码 `13` 与 `tests/test_remote.py:137-166` 行为）。
- **一次性公钥引导 `bootstrap_public_key(root, alias, password, *, accept_new_host_key=False)`**：
  - **步骤 1（先钉指纹，绝不使用 `StrictHostKeyChecking=no`）**：先调用 `ensure_host_key(root, alias, accept_new=accept_new_host_key)`。未确认且未传 `accept_new_host_key=True` 时抛退出码 `18`（`HOST_KEY_CONFIRM_PREFIX`），绝不触碰 `~/.ftflow/known_hosts`。
  - **步骤 2（生成或复用平台专用密钥对）**：复用 `~/.ftflow/id_ed25519`（缺失则调用 `ssh-keygen -t ed25519 -N "" -C ftflow -f ~/.ftflow/id_ed25519` 生成）；强制校验私钥权限 `0o600`、公钥 `.pub` 权限 `0o644`。
  - **步骤 3（stdlib `pty` 注入公钥，零明文留痕）**：使用标准库 `pty` / `select` / `os`（Linux 与 macOS 均内置；注释说明非 PTY 环境或未来 Windows 端口可采用临时 `SSH_ASKPASS` 助手脚本回退），在**禁用** `ControlMaster`、强制 `StrictHostKeyChecking=yes` + `UserKnownHostsFile=~/.ftflow/known_hosts` + `PubkeyAuthentication=no` + `PreferredAuthentications=password,keyboard-interactive` 下执行单次远端 POSIX 脚本（`mkdir -p ~/.ssh && chmod 700 ~/.ssh && grep -qxF "$PUB" ~/.ssh/authorized_keys 2>/dev/null || printf '%s\n' "$PUB" >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys`）。公钥以 `shlex.quote` 传入，**密码绝不进入 `argv`、环境变量、磁盘文件、日志或异常文本**；从捕获的 stderr/stdout/异常中执行 `_scrub_secret(text, password)`（将非空密码替换为 `"***"`）并在函数退出时清零局部引用。
  - **步骤 4（校验免密并记录 `key`）**：将 `~/.ftflow/id_ed25519` 写入 `remotes.json` 对应记录的 `"key"` 字段（`0o600` 原子替换），立即用 `BatchMode=yes` 执行 `ssh ... true` 验证免密成功；若失败则抛 `FtwError(..., code=EXIT_REMOTE_UNREACHABLE)`（并附擦除密码后的摘要）。
  - **注记 `key_path` 安全**：`add_remote` 与 `bootstrap_public_key` 写入的 `key` 仅存于 `state/remotes.json`（`0o600`），API 响应继续经 `_public_target`（`routes_targets.py:59-63`）剥离 `"key"`；`parse_ssh_command` 产出的 `key` 仅接受安全路径字符，拒绝含 `..` 的相对路径或控制字符（若以 `-` 开头则拒绝以防被当成 CLI 选项）。
- **向后兼容扩展 `probe(root, alias)`（`:460-492`）**：
  - 保留全部既有键 `{alias, host, system, python, gpu, agent_dir_exists, checked_at}`（兼容 `tests/test_remote.py:107-121`）。
  - 扩展 `PROBE_SCRIPT` 或复用同次 SSH 输出读取 `containers: {"podman": bool, "docker": bool}` 与 `disk_free_gb: int | None`；另通过 `try ... except FtwError` 调用 `hardware.collect_remote(alias, root)` 并缓存结果（`hardware.save_cache`），向返回体追加可选 `"hardware"` 摘要 dict（采集失败时为 `None`，不阻断连通测试）。
- **`agent_call` 查询白名单与 `job_telemetry`（`:957, 1010-1024`）**：
  - 将 `:957` 的 query 校验由 `r"tail=[0-9]{1,9}"` 改为参数级严格白名单解析：拆解 `&` 分段后仅允许 `{tail, offset, log_offset, vram_offset, max_bytes}` 且每个键至多出现一次、值严格匹配 `^[0-9]{1,9}$`。既有违规用例 `"/jobs/job-1/log?tail=10&x=1"`（`tests/test_remote.py:838-851`）仍抛 `EXIT_CONFIG`。
  - 新增 `job_telemetry(target: dict[str, Any], job_id: str, *, log_offset: int = 0, vram_offset: int = 0, max_bytes: int = 200_000) -> dict[str, Any]`，调用 `GET /jobs/{job_id}/telemetry?log_offset={...}&vram_offset={...}&max_bytes={...}`。
- **`deploy()` 原子暂存切换与 `status()` 漂移字段（`:689-770, 862-888`）**：
  - `deploy()` 先执行 preflight、磁盘校验、Python 探测与 `status(root, alias)`；若已运行、版本/代码指纹/unit 全一致且 `not force`，直接走 `unchanged` 快路径，**不写入远端目录**。
  - 真正安装/升级时：先清空并拷贝平台包至暂存目录 `$HOME/.ftflow/agent/src.new`（`scp` 到 `~/.ftflow/agent/src.new/`），以 `PYTHONPATH="$HOME/.ftflow/agent/src.new"` 运行 `--version` 校验版本与预期一致；握手失败则清理 `src.new` 并中止，**在跑旧进程不受影响**。
  - 握手通过后停旧进程并等待退出；在同一远端原子脚本中将现有 `src` 移至 `src.old`、将 `src.new` 移至 `src`；更新启动器并拉起新 agent 轮询 `_wait_ready`；若启动或健康检查失败，自动将 `src` 移回 `src.failed`、`src.old` 恢复为 `src` 并尽力重新拉起旧 agent（并在错误提示里标注已回滚）。
  - `status(root, alias)` 追加 `"local_build": local_build()`、`"drift": bool(payload.get("running") and payload.get("build") != local_build())` 及 `"running_jobs": int(payload.get("running_jobs") or 0)`。

### D3：`dispatch.py` detached 增量同步、`evaluator.py` 远端 VRAM 与无循环接线

- **同步单任务与批量任务（`src/ftflow/deploy/dispatch.py`）**：
  - `dispatch_train()`（`:390`）在 `_job_spec`（`:108-132`）中显式加入 `"exclusive_gpu": True`，与远端 agent 的 `gpu.lock` 双保险落实 R6。
  - 新增 `sync_remote_job(root: Path, job: jobs.Job, *, on_terminal: Callable[[Path, str], None] | None = None) -> dict[str, Any]` 与 `sync_remote_jobs(root: Path, *, on_terminal: Callable[[Path, str], None] | None = None) -> dict[str, int]`：
    - 仅处理 `job.kind == REMOTE_KIND`（`runner.KIND_TRAIN_REMOTE`）且 `job.status in ("running", "lost")` 的任务。
    - 每次同步前获取非阻塞文件锁 `locks.acquire(root, (f"remote_sync-{job.id}",))`；锁被占用（如 `daemon` 与 `web` 同时 tick）立即返回 `{"status": "skipped_locked"}` 不阻塞、不报错，保证 `run_dir` 文件零并发写冲突。
    - 从 `run_dir/telemetry_cursor.json` 读取 `{"log_offset": int, "vram_offset": int}`（缺失或损坏时安全重置为 `0`），调 `remote.job_telemetry(target, job.id, log_offset=..., vram_offset=...)`。
    - **失败宽限**：捕获 `FtwError` 调 `_record_offline(run)`（`:237-244`）；满 `LOST_AFTER_S = 60.0`（`:33`）时调 `_mark_lost`（`:247-250`）并保留 GPU 独占封锁，且当传入 `on_terminal` 时通知终态。
    - **字节精确追加与截断重置**：成功时调 `_touch_contact(run)`（`:218-223`）；日志写入 `root / job.log_path` 时采用二进制 `"ab"`（若 `log.truncated` 为真则改为 `"wb"` 截断重写并将 `log_offset` 置 `next_offset`）；`vram_samples.jsonl` 同样以 `"ab"` / `"wb"` 追加或重写。
    - **原子写 `vram.json` 与游标**：当载荷含有效 `vram` 对象时，通过临时文件 + `fsync` + `os.replace` 原子写入 `run_dir / vram.json`（避免 `evaluator.py` / `api/common.py` 读到半截 JSON）；同样原子写 `run_dir / telemetry_cursor.json`。
    - **终态自动回收与回调**：若远端 `job.status` 已退出 `"running"`，调用 `_collect(...)`（`:176-207`）校验 SHA-256 并落库终态，随后在锁外调用 `on_terminal(root, job.id)`（若提供）。
- **无循环依赖与 `fitness_check.sh` 核验**：
  - 核查结论：`src/ftflow/supervisor/worker.py:26` 已经 `from ftflow.deploy import dispatch`；`src/ftflow/deploy/dispatch.py:13-26` 仅依赖 `ftflow`、`adapters.container`、`core.{jobs,locks,runner}`、`core.errors` 与 `deploy.remote`（无 `supervisor` / `api` 导入）；`scripts/fitness_check.sh:16-18` 仅禁止 `deploy -> supervisor`。
  - 因此 `daemon.py` 直接 `from ftflow.deploy import dispatch` **无循环依赖且符合 `fitness_check.sh`**；终态通知通过回调参数 `on_terminal=service.notify_job_terminal` 传入，`dispatch.py` 零 `supervisor` 导入。
- **接线 `daemon.py` 与 `api/app.py`**：
  - `src/ftflow/supervisor/daemon.py:402-415` 在 `service.reap(root)` 之后、`monitor.poll(root)` 之前调用 `dispatch.sync_remote_jobs(root, on_terminal=service.notify_job_terminal)`（外包 `try/except Exception` 记 stderr，不拖垮 daemon 主循环）。
  - `src/ftflow/api/app.py:293-307` 的 `_pipeline_loop` 在 `pipelines.advance_pipelines` 前通过 `await asyncio.to_thread(dispatch.sync_remote_jobs, root, on_terminal=service.notify_job_terminal)` 触发同口径同步（外包 `try/except Exception` 记 warning，不拖垮 Web 进程）。
  - `src/ftflow/api/routes_projects.py:579-608` 的 `stream_log` 无需任何改动，因本地 `log_path` 被增量追加且截断时触发 `previous > 0 and position == 0` 提示分支，天然兼容现有 SSE 流。
- **`evaluator.py:_vram_pair` 远端别名修复（`:435-449`）**：
  - 保持 `supervisor/monitor/evaluator.py` 零 `deploy` 导入：在 `_vram_pair` 内若 `job.run_dir` 存在，先读 `run_dir / "vram.json"` 取峰值；再用纯标准库 `json` 尝试读取 `run_dir / "remote.json"` 的 `"alias"`（缺失、损坏或非字符串时回退 `"local"`；若 `"alias"` 合法且与 `hardware.TARGET_RE` 兼容则调用 `load_cached(alias)`）。该做法与 `api/common.py:528-544` 口径一致。

### D4：`src/ftflow/api/routes_targets.py` 安全边界与契约

- **新增端点**：
  1. `POST /api/targets/parse`（纯计算解析，无写盘、无需 `Idempotency-Key`）：请求体 `TargetParseRequest(command: str = Field(min_length=1, max_length=1024))`，调用 `remote.parse_ssh_command(payload.command)`，返回 `200 {"host", "user", "port", "key"}`；非法输入返回 `422` Problem（`code=EXIT_CONFIG`）。
  2. `POST /api/targets/{alias}/bootstrap-key`（一次性密码引导，**禁止**写入 `jobs.db` 幂等缓存以免留存凭据请求指纹）：请求体 `TargetBootstrapKeyRequest(password: SecretStr = Field(min_length=1, max_length=1024), accept_new_host_key: bool = False)`。调用 `remote.bootstrap_public_key(root, alias, payload.password.get_secret_value(), accept_new_host_key=payload.accept_new_host_key)`；异常映射走 `target_failure`（指纹未确认/变更退 `502` 带对应 `ERROR_HOST_KEY_*` type 与 `code=18`；不可达退 `502` `code=13`）。`password` 为 `SecretStr` 且 `api/app.py:345-353` 的 `validation_exception_handler` 仅拼接 `loc` 与 `msg`（不含 `input`），确保密码永不进入响应体、日志或异常堆栈；成功返回 `200 {"alias", "bootstrapped": True, "fingerprint": ..., "cli": f"ftflow target test {alias}"}`（不回显 `key` 或 `password`）。
- **扩展既有端点**：
  - `GET /api/targets`（`:71-78`）：继续调用 `_public_target`（`:59-63`）剥离 `"key"`，同时附带 `"local_build": remote.local_build()`；每行可选附带缓存 `"hardware"` 摘要（经 `hardware.load_cached(alias)` 读取，无缓存为 `None`）及 `"drift": bool(row.get("build") and row.get("build") != local_build)`（注：实际在线运行漂移以 `/status` 为准，列表项标明缓存态）。
  - `POST /api/targets/{alias}/test`（`:98-110`）与 `GET /api/targets/{alias}/status`（`:112-119`）：透传 `remote.probe`（含 `containers`/`disk_free_gb`/`hardware`）与 `remote.status`（含 `local_build`/`drift`/`running_jobs`），统一走 `scrub_obj(root, ...)`。
  - `POST /api/targets/{alias}/deploy`（`:121-139`）：`TargetDeployRequest` 新增 `confirm_with_running_jobs: bool = False`。在 `_target_lock(alias)` 内且调用 `remote.deploy` 之前：若 `not payload.confirm_with_running_jobs` 且 `remote.status(root, alias)` 报告 `running_jobs > 0`（对不存在/未安装/未运行状态安全跳过，避免阻断首次部署），立即返回 HTTP `409` Problem（`code=EXIT_APPROVAL` = `6`，`type="urn:ftflow:error:approval-required"`，附 `running_jobs` 计数提示用户确认），绝不静默中断正在运行的远端训练（R1/R4）。
- **`Idempotency-Key` 合同（与既有测试对齐）**：
  - `tests/test_api_targets.py`（除 `:126`、`:250` 的 deploy 外）与 `tests/test_error_codes_contract.py:183, 192` 均省略 `Idempotency-Key`。
  - **锁定口径**：既有写路由 `POST /api/targets`、`DELETE /api/targets/{alias}`、`POST /api/targets/{alias}/deploy` 采用 **optional-honored**（调用方传入 `Idempotency-Key` 时校验长度并通过 `idempotent_lookup` / `jobs.idempotency_claim` / `bind` 防重放，同键异体返 `409`；未传时维持现有行为不破旧测试）。`POST /api/targets/{alias}/test` 属只读探测、`POST /api/targets/parse` 属纯函数解析、`POST /api/targets/{alias}/bootstrap-key` 含瞬态口令均豁免持久化幂等记录。

### D5：前端「算力与云卡」一级视图、`TargetsPanel.tsx` 与静态红线

- **导航与图标**：
  - `web/src/components/Icons.tsx` 新增 `ServerIcon`（沿用 `IconBase`，无硬编码色值）。
  - `web/src/components/TopBar.tsx:19, 39-63` 的 `ActiveView` 新增 `"targets"`，`NAV_ITEMS` 新增第 7 项 `{ id: "targets", label: "算力与云卡" }`（既有 6 项名称逐字保留，`check_m1b_onboarding.mjs:340-342` 继续通过），`renderNavIcon` 增加 `case "targets": return <ServerIcon size={14} />;`。
- **零依赖纯函数层 `web/src/lib/m3a_helpers.ts`**：
  - 零 `import` / `export ... from`，仅使用 Node 22 原生可擦除 TypeScript 语法。
  - 提供：`validateAlias`、`validatePort`、`looksLikeSshCommand`、`classifyTargetFailure`（基于 Problem `type` 与 `code` 区分待确认指纹 `18`、指纹已变更 `18`、需确认运行中任务升级 `6`、不可达 `13`）、`formatTargetHardwareCard`、`shouldShowDriftBanner`、`isPasswordBootstrapAllowed`（仅在无 `key` 且主机指纹已确认或用户勾选首次确认时开放密码提交）。
- **API 客户端 `web/src/lib/api.ts`**：
  - 仅使用 `import type` 引入类型，保持运行时无多余循环依赖。
  - 新增类型：`ParsedSshCommand`、`TargetContainers`、`TargetHardwareSummary`、`TargetBootstrapResult`、`TargetDeployOptions`；扩展 `Target`（可选 `hardware?`、`drift?`、`local_build?`）、`TargetProbe`（可选 `containers?`、`disk_free_gb?`、`hardware?`）、`TargetStatus`（可选 `local_build?`、`drift?`、`running_jobs?`）。
  - 新增函数：`parseTargetSshCommand(token, command)`、`bootstrapTargetKey(token, alias, payload)`；扩展 `deployTarget` 接受可选 `confirmWithRunningJobs?: boolean`（传 `confirm_with_running_jobs`）。
- **组件 `web/src/components/TargetsPanel.tsx`（全部函数 `<= 50` 行、参数 `<= 5`）**：
  - 覆盖完整向导流：粘贴 SSH 命令自动解析填表 → 登记 → 测试与可视化指纹确认卡（待确认 vs 指纹变更绝不自动重试）→ 认证方式二选一（一次性密码注入公钥并立即清空输入框 state / 本地密钥文件路径）→ 硬件卡片（GPU 型号、显存、CUDA、可用磁盘、`podman`/`docker` 双引擎就绪徽章）→ agent 状态与代码漂移横幅（检测到 `drift` 或 `running_jobs > 0` 时展示内联确认再升级）→ 目标列表行内二次确认删除。
  - 严守静态卫生：零 `window.confirm`/`alert`/`prompt`、零 `#hex`/`rgb()`/`rgba()`/`hsl()`（含注释）、零 TS `any`、零 `dangerouslySetInnerHTML`、零 `<a href>`、零 `new EventSource`、零裸 `✓`/`✗`。
- **`web/src/App.tsx` 与 `web/src/styles.css`**：
  - `App.tsx` 在 `renderActiveView()`（`:2438-2504`）新增 `case "targets":` 挂载 `<TargetsPanel />`；移除 `renderRemoteTargetsCard()`（`:1316-1436`）及仅服务它的冗杂表单状态，将 `:1936`、`:1979`、`:2249` 三处重复挂载替换为单个导航按钮（`"去算力与云卡配置"` `<button type="button" onClick={() => setView("targets")}>`），保留 `<details className="card dev-tools">`（`:1930-1938`）、全部 `#step-1..5` 锚点、`useEffect([selected])` -> `useEffect([view])` -> `pendingDeepLink` 顺序及全部既有 JSX 自闭合计数。
  - `web/src/styles.css` 仅在末尾（`:6203` 之后）追加仅使用 CSS 主题变量的 `.cloud-m3a-*` 样式类，零裸色值。
  - 新增第 12 项自检脚本 `web/scripts/check_m3a_cloud.mjs`（运行时测试 `m3a_helpers.ts` 纯函数、扫描 `TargetsPanel.tsx`/`TopBar.tsx`/`Icons.tsx`/`App.tsx` 卫生与挂载、`styles.css` 类覆盖与 `api.ts` 契约）。

### D6：测试策略与诚实边界

- **离线自动化测试（无真实外网或 GPU）**：
  - `tests/test_agent_service.py`：覆盖 `build_hash` 含 `core/vram.py` 变化、`GET /health` 的 `build` 与 `running_jobs`、`run_dir` 持久化与越界/符号链接拒绝、非阻塞 `gpu.lock` 并发 `409` (`code=17`, `blocking_job_id`)、`/log?offset=&max_bytes=` 截断重置与 `/telemetry` 全字段往返。
  - `tests/test_remote.py`：覆盖 `parse_ssh_command` 正反例（元字符、`-o ProxyCommand`、`-L`/`-R`、换行、越界端口、空 host/user）、`_capture_host_key_entry` 认证失败退 `255` 仍返回指纹、无公钥行仍退 `13`、`bootstrap_public_key` 假 PTY 验证（先钉指纹、密码脱敏不入异常/日志/argv、`BatchMode=yes` 校验）、`probe` 双容器与 `hardware` 兼容、`agent_call` 查询白名单、`deploy` `src.new` 暂存校验与失败回滚、`status` 的 `drift`/`running_jobs`。
  - `tests/test_remote_telemetry.py`（新建）+ `tests/test_monitor.py` + `tests/test_daemon.py`：覆盖 `sync_remote_job` 并发 `remote_sync-{id}` 锁跳过、字节增量 `"ab"` 追加、截断重置游标、原子 `vram.json`、`60s` 失联标 `lost`、终态 `_collect` + `on_terminal` 回调、`evaluator._vram_pair` 读 `remote.json` 别名与 `daemon.py`/`api/app.py` 接线。
  - `tests/test_api_targets.py`：覆盖 `/targets/parse`、`/targets/{alias}/bootstrap-key`（`SecretStr` 不回显、指纹错误映射、422 不回显口令）、`GET /targets`（无 `key`、含 `hardware`/`local_build`/`drift`）、`/targets/{alias}/deploy` 在 `running_jobs > 0` 且未确认时返 `409` `code=6`、可选 `Idempotency-Key` 幂等与同键异体 `409`。
  - 前端门禁：`pnpm -C web build` + 全部 **12 项** `web/scripts/check_*.mjs`（含新增 `check_m3a_cloud.mjs`）。
- **诚实边界与未验证声明**：
  - 本里程碑全部单测在无 GPU 的 Linux VM 离线执行；**真实 AutoDL / RunPod 云卡 SSH 密码引导、真实 `nvidia-smi` 显存曲线、`cuda:0` 训练期实时遥测 screenshots 以及 `AGENTS.md §1.3`「detached 远端实时信号流」的真机闭环**，必须在接入真实 GPU 云主机后另行验收并更新 `AGENTS.md §1.3`。
  - M3-B（`REQ-CLOUD-002` 动态 CUDA/双引擎/托管隔离 venv 决策与 `REQ-CLOUD-004` 云端导出回传清理）不在本 ADR 范围。

## 被否方案

- **引入 `paramiko` 或 `sshpass` 处理密码登录**：违反零新依赖冻结约束（`uv.lock` 保持 35 包），且 `sshpass` 存在进程列表/环境泄露密码风险；改为复用系统 OpenSSH + stdlib `pty` 一次性注入公钥并退回 `BatchMode=yes` / `ControlMaster`。
- **使用系统 `keyring` 长期缓存云卡 SSH 密码**：AutoDL/RunPod 临时实例口令生命周期短且引入新依赖与凭据托管面；改为仅内存瞬态注入公钥后立即丢弃密码（`SecretStr`），远端通道仍只留平台 `id_ed25519` 私钥路径（`0o600`）。
- **由远端 agent 主动推送遥测到控制面入站端口**：需要暴露控制面公网端口或维护反向隧道，穿透 NAT 风险高且违背控制面单向经 SSH 管控的边界；改为沿用 `ControlMaster` 复用信道由控制面按 `5s` 周期增量拉取 `/jobs/<id>/telemetry`。
- **重写 `routes_projects.py:stream_log` 直接代理远端 HTTP**：破坏「先落盘后投影」与统一 SSE 契约，断连会丢事件；改为 `dispatch.sync_remote_job` 追加写入本地 `log_path`，复用既有 `stream_log` 与 `monitor.poll`。
- **在 `deploy/remote.py` 中直接 `scp` 覆盖运行中的 `src/`**：升级中途断网或版本不符会损坏在跑任务；改为 `src.new` 暂存 + `--version` 握手 + `src -> src.old` 原子切换与失败回滚。
- **修改 `core/spec.py` / `tests/golden/project_schema.json` 或 `AGENTS.md`**：云卡接入与遥测属于传输与控制面编排，不需变更 Canonical Spec；`AGENTS.md` 仅余 209 字节余量，必须冻结零改动。
- **在 `evaluator.py` 直接 `import ftflow.deploy`**：虽不触发 `fitness_check.sh` 告警，但会令监控评估器耦合 SSH 部署模块；改为用纯标准库读取 `run_dir/remote.json` 的 `alias` 后调 `load_cached(alias)`。

## 后果、风险与回滚

- **正面后果**：打通云卡粘贴命令接入、密码机首次指纹确认与一键公钥引导、远端 `gpu.lock` 独占保护、agent `src.new` 原子升级与运行中确认门、以及 detached 训练实时日志/显存/告警与自动回收；维持 `uv.lock` 35 包、Canonical Spec、`core/vram.py` 与 `AGENTS.md` 零改动。
- **风险与缓解**：
  1. **SSH 命令注入与路径穿越**：`parse_ssh_command` 用严格白名单拦截控制字符、元字符、`-o ProxyCommand`/`-L`/`-R` 等危险选项；`agent_call` 严格限定 query 键集合与纯数字值；`agent/service.py` 的 `telemetry` 强制校验 `run_dir` 归属 `workdir` 且拒绝符号链接链。
  2. **密码泄露风险**：`SecretStr` 防序列化回显、`validation_exception_handler` 不输出 `input`、`bootstrap_public_key` 对异常/stdout/stderr 执行密码字符串擦除、永不落盘与进 `jobs.db` 幂等表。
  3. **PTY 环境差异**：部分容器/无头平台或未来 Windows M4 环境可能不支持 `pty.fork`；已在 D2 注释记录 `SSH_ASKPASS` 回退路线，Linux/macOS 默认走 stdlib `pty`。
  4. **升级回滚窗口与在跑任务**：`deploy()` 在 `running_jobs > 0` 且未传 `confirm_with_running_jobs=True` 时返 HTTP `409` `code=6`；即便确认升级，先在 `src.new` 完成 `--version` 握手再停旧切换，失败回滚 `src.old`。
  5. **并发拉取写损坏**：`remote_sync-{job_id}` 非阻塞 flock 避免 `daemon` 与 `web` 同时写入同一任务日志/游标；`vram.json` 与 `telemetry_cursor.json` 全走原子替换。
  6. **前端既有守卫**：保持 `TopBar.tsx` 原 6 个导航文字不变、保持 `App.tsx` 的 `useState<ActiveView>("home")`、`<details className="card dev-tools">`、`#step-1..5` 锚点、`pendingDeepLink` 顺序与全部 JSX 自闭合计数不变。
- **回滚**：按 Tasks 1–6 独立提交，任一任务可单独 `git revert`；无数据库 DDL 变更，无新依赖；回滚 Task 4/5/6 不影响既有远端记录 `state/remotes.json`。

## 验收判据（GWT）

1. **`REQ-CLOUD-001`（SSH 解析、指纹抓取修复与公钥引导）**：Given 一段 `ssh -p 31234 root@connect.example.com` 或含 `;`/`-o ProxyCommand`/`-L`/换行的恶意串，When 调用 `POST /api/targets/parse`、`POST /api/targets/{alias}/test` 与 `POST /api/targets/{alias}/bootstrap-key`，Then 合法串正确拆解而恶意串返 `422`（`code=2`）；认证退 `255` 但 `tmp_known` 有公钥时仍返回 `code=18` 与 `SHA256:` 指纹（无公钥行仍退 `13`）；公钥引导先钉指纹、密码绝不出现在 argv/env/盘/日志/响应/异常、复用或生成 `0600` `id_ed25519` 并通过 `BatchMode=yes` 验证。
2. **`REQ-CLOUD-001`（`probe` 扩展、导航与云卡向导）**：Given 已免密连通目标机，When 打开顶栏第 7 项「算力与云卡」并执行测试，Then `probe` 返回原字段并追加 `containers: {podman, docker}`、`disk_free_gb` 与可选 `hardware` 摘要；`GET /api/targets` 不含 `key`；`TargetsPanel.tsx` 覆盖粘贴解析、指纹确认、认证方式切换、硬件/容器卡片、内联删除确认且通过 `check_m3a_cloud.mjs` 与全部既有 11 项 `check_*.mjs`。
3. **`REQ-CLOUD-003`（agent 底座、GPU 互斥锁与原子升级）**：Given `agent/service.py` 纯标准库运行，When 修改 `core/vram.py`、`POST /jobs` 并发起第二 GPU 任务或调用 `deploy()` 升级，Then `build_hash` 发生变化、`GET /health` 返回 `build` 与 `running_jobs`、第二个 `exclusive_gpu=True` 任务获 HTTP `409`（`code=17` + `blocking_job_id`）、`running_jobs > 0` 且未确认时 `POST /api/targets/{alias}/deploy` 返 HTTP `409`（`code=6`）、`deploy` 经 `src.new` 校验后原子切换并在失败时回滚 `src.old`。
4. **`REQ-CLOUD-003`（detached 增量遥测与远端 VRAM 评估）**：Given 远端 detached 任务运行中及随后进入终态，When `daemon.py` / `api/app.py` 周期触发 `dispatch.sync_remote_jobs`，Then 获 `remote_sync-{job_id}` 非阻塞锁、经 `GET /jobs/<id>/telemetry` 增量 `"ab"` 追加本地日志与 `vram_samples.jsonl`（`truncated=true` 时重置偏移 `0`）、原子替换 `vram.json`、`evaluator._vram_pair` 读 `remote.json` 的 `alias` 调用 `load_cached(alias)`、`stream_log` 持续推送新增日志、连续失联满 `60s` 标 `lost`、远端退出后自动 `_collect()` 校验 SHA-256 并触发 `on_terminal`。
5. **门禁与边界约束**：Given 无改动冻结文件（含 `AGENTS.md` `388 行 / 32,559 字节`、`uv.lock` 35 包），When 执行后端 gate（`uv run pytest -q`、`uv run ruff check .`、`uv run mypy`、`bash scripts/fitness_check.sh`）与前端 gate（`pnpm -C web build` + 全部 12 项 `web/scripts/check_*.mjs`），Then 全部通过（除已知 VM 基线外）；真实云卡真机 smoke 与 `AGENTS.md §1.3` 闭合列为真机待验项。
