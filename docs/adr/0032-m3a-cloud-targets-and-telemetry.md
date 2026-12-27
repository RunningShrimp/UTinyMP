REQ: REQ-CLOUD-001, REQ-CLOUD-003

# ADR-0032 M3-A 自租云卡接入向导、一次性公钥引导、原子升级与 detached 实时遥测

- 状态：Accepted (M3-A)（2026-12-27）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/agent/service.py`、`src/ftflow/deploy/{remote,dispatch}.py`、`src/ftflow/cli/main.py`（仅 `:2119` `target test` 透传 `with_hardware=True`）、`src/ftflow/supervisor/{daemon.py,monitor/evaluator.py}`、`src/ftflow/api/{app,routes_targets}.py`、`tests/{test_agent_service,test_remote,test_api_targets,test_monitor,test_daemon,test_api_monitoring}.py`（按任务扩展，可新增 `tests/test_remote_telemetry.py`）、`web/src/lib/{m3a_helpers,api}.ts`（`m3a_helpers.ts` 新建）、`web/src/components/{Icons,TopBar,TargetsPanel}.tsx`（`TargetsPanel.tsx` 新建）、`web/src/{App.tsx,styles.css}`、`web/scripts/check_m3a_cloud.mjs`（新建）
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
    RM-->>U: "host / port / user / key (拦截元字符)"
    U->>API: "POST /api/targets (登记主机记录)"
    U->>API: "POST /api/targets/{alias}/test (accept_new_host_key=false)"
    API->>RM: "ensure_host_key -> _capture_host_key_entry"
    RM->>SSH: "ssh -o UserKnownHostsFile=tmp_known -o StrictHostKeyChecking=accept-new -o HashKnownHosts=no"
    SSH->>H: "SSH 握手 (认证退出 255 前已写入 tmp_known)"
    RM-->>U: "退出 18 + HOST_KEY_CONFIRM_PREFIX + SHA256 指纹 (不写入 known_hosts)"
    U->>API: "POST /api/targets/{alias}/bootstrap-key (accept_new_host_key=true + SecretStr 密码)"
    API->>RM: "bootstrap_public_key (目标锁 + 异常/结果脱敏)"
    RM->>RM: "先钉 ~/.ftflow/known_hosts 并校验/生成 ~/.ftflow/id_ed25519 (0600, 拒绝 symlink)"
    RM->>SSH: "pty.openpty + Popen 单次密码状态机注入公钥 (硬化 SSH 选项)"
    SSH->>H: "umask 077 + grep -qxF -- + 尾换行保护追加 authorized_keys (0600)"
    RM->>SSH: "BatchMode=yes 使用候选 key 验证免密连通"
    RM-->>API: "验证通过后原子写入 remotes.json 的 key 并丢弃密码引用"
    API-->>U: "200 (经 scrub_obj 清洗，不回显 key 或密码)"
    U->>API: "POST /api/targets/{alias}/test"
    API->>RM: "probe(root, alias, with_hardware=True)"
    RM->>H: "hardware.collect_remote() + 双容器探测"
    RM-->>API: "探针与可选 hardware 摘要 (stale/unknown 置 None 不写缓存)"
    API-->>U: "200 GPU / 显存 / CUDA / 磁盘 / podman 与 docker 就绪卡片"
```

*图 1：云卡粘贴 SSH 解析、首次主机指纹确认（认证失败退出 `255` 仍先读 `tmp_known` 且 `-o HashKnownHosts=no`）、`pty.openpty` 一次性公钥引导（先验 `BatchMode=yes` 再落盘 `key`）与免密探测时序（触发：`REQ-CLOUD-001` / `ADR-0032` / `AGENTS.md §2.4 #5`）。*

```mermaid
flowchart LR
    A["daemon.py 主循环 与 api/app.py _pipeline_loop"] --> B["dispatch.sync_remote_jobs(root, on_terminal=service.notify_job_terminal)"]
    B --> C{"非阻塞 flock remote_sync-{job_id}"}
    C -- "锁冲突跳过" --> Z["等待下一轮 5s 周期"]
    C -- "获锁" --> D["remote.job_telemetry (ControlMaster 127.0.0.1 + agent.token)"]
    D --> E["GET /jobs/{id}/telemetry?log_offset=N&vram_offset=M&max_bytes=K"]
    E -- "连续失败满 60s" --> L["_mark_lost (保持 GPU 独占锁)"]
    E -- "正常返回" --> F["ab 模式追加日志与 vram_samples.jsonl (UTF-8 与行边界截断; truncated 重置 0)"]
    F --> G["临时文件 + os.replace 原子写 run_dir/vram.json 与 telemetry_cursor.json"]
    G --> H["evaluator._vram_pair 远端读 remote.json alias (无效返 None 不回退 local)"]
    H --> I["monitor.poll 告警 + routes_projects.stream_log SSE 增量推流"]
    E -- "远端进入终态" --> P["先排空尾部日志积压 (有界循环 / fallback LOG_TAIL)"]
    P --> J["_collect() 先 .part 临时校验刷新 vram.json/vram_samples.jsonl 再 fetch_artifacts + on_terminal"]
    K["POST /api/targets/{alias}/deploy -> remote.deploy(..., confirm_with_running_jobs)"] --> M["running_jobs 门禁 + src.new 暂存校验 + 停旧 + 备份 launcher/unit + src/src.old 原子切换与回滚"]
```

*图 2：detached 远端任务周期增量拉取（`ControlMaster` + 字节/行边界游标 + 终态排空日志与 `.part` 刷新遥测 + `evaluator.py` 远端别名 VRAM 零 `local` 回退 + 现有 `stream_log` SSE）与 agent 原子升级回滚流（触发：`REQ-CLOUD-003` / `ADR-0032` / `AGENTS.md §1.3`）。*

### D1：`src/ftflow/agent/service.py` 远端 agent 底座（纯标准库）

- **纯标准库约束**：保持零第三方依赖（不引入 `pydantic`、`fastapi`、`paramiko`），仅依赖 Python 3.11+ 标准库与 `ftflow` 版本串；按文件路径加载 `core/vram.py`（`:219-232`），`src/ftflow/core/vram.py` 维持冻结零改动。
- **源码指纹覆盖 `core/vram.py`（`:124-137`）**：`build_hash(root)` 哈希 `sorted(root.rglob("*.py"))` 全部文件；若 `(root.parent / "core" / "vram.py")` 存在则追加相对键 `"../core/vram.py"` 与其 SHA-256 摘要（当单测传入仅含 `agent/` 的临时目录时，`core/vram.py` 不存在，现有 `tests/test_agent_service.py:42-50, 82` 断言保持通过）。
- **状态与健康检查（只读计数）**：
  - 抽取**纯只读** `_running_jobs_count(state_dir: Path) -> int`：**严禁调用 `list_jobs(state_dir)`**（避免在未鉴权 `GET /health` 中扫描/waitpid/回写 `jobs/*.json`）。改为在模块级 `threading.Lock` 保护下检查 `_PROCS`（`proc.poll() is None`）并只读遍历 `jobs/*.json`（统计 `status == "running"` 且 `_pid_alive(pid)` 的去重 `job_id`），跳过损坏文件且零磁盘写入。
  - `GET /health`（`:588-592`）在既有字段 `{version, python, executable, ok, pid, time}` 基础上新增 `"build": build_hash(Path(__file__).resolve().parents[0])` 与 `"running_jobs": _running_jobs_count(state_dir)`。
  - `status_payload(state_dir)`（`:140-152`）新增 `"running_jobs": _running_jobs_count(state_dir)`（未运行时为 `0`）。
- **持久化 `run_dir` 与跨重启存活的远端 GPU 非阻塞独占锁（`:259-306`）**：
  - 新增校验助手 `_safe_run_dir(workdir: Path, run_relative: str) -> Path | None`：拒绝绝对路径、`..` 逃逸、路径任一分段 `part.is_symlink()` 及解析后越出 `workdir.resolve()`，合法时返回相对 POSIX 路径并写入 `jobs/<id>.json` 的 `"run_dir"` 字段（未传或非法则不写或置 `None` 且跳过采样，保持 `tests/test_agent_service.py:184-207` 兼容）。
  - 模块级 `_STATE_LOCK = threading.Lock()` 保护 `_PROCS` 与 `_JOB_LOCK_FDS`（若有父侧暂存登记，确保仅关闭一次）。
  - 当 `spec.get("exclusive_gpu", True)` 为真时（默认 `True`；显式 `False` 仅供无 GPU/测试任务跳过），**必须在以 `"wb"` 打开 `log_path` 之前**对 `<state_dir>/locks/gpu.lock` 执行非阻塞 `fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)`（确保被拒的 `409` 绝不截断既有日志文件）。竞争失败时关闭 `lock_fd` 并抛专用 `GpuBusyError(blocking_job_id)`（若 `gpu.owner` 尚未写入完成或不可读，默认 `blocking_job_id = ""`），`_Handler.do_POST` 返回 HTTP `409` JSON `{"error": ..., "code": 17, "blocking_job_id": ...}`。
  - **通过 `pass_fds` 保持锁跨越 agent 重启/升级**：拉起子进程时调用 `subprocess.Popen(..., close_fds=True, start_new_session=True, pass_fds=(lock_fd,))`，使内核将该 `gpu.lock` 的生命周期绑定到被包裹子进程自身（对齐 `src/ftflow/core/locks.py:53-55` 与 `src/ftflow/supervisor/worker.py:59`），即便 agent 收到 SIGTERM、重启或原地升级，运行中的 GPU 任务仍持续持有独占锁（R6/R1）。
  - `Popen` 成功后立即以临时文件 + `os.replace` 原子写入 `<state_dir>/locks/gpu.owner`（载荷 `{"job_id": job_id, "pid": process.pid}`），随后关闭父进程持有的 `lock_fd` 副本（`Popen` 失败时亦立即关闭 `lock_fd` 且不写 `gpu.owner`）。`serve()` 的 `finally` 块**不得**在子进程存活时清理 `gpu.owner`；仅当观测到对应子进程已退出且 `gpu.owner` 指向同一 `job_id`/`pid` 时才清理该文件。
- **UTF-8 / JSONL 边界截断与聚合遥测端点**：
  - 在 `agent/service.py` 内镜像纯标准库 `_trim_incomplete_utf8`（对齐 `src/ftflow/core/logs.py:17-40`）。`read_log_chunk` / `read_file_chunk` 在 `len(data) == max_bytes and start + len(data) < size` 时裁剪末尾不完整的多字节 UTF-8 序列，并设 `next_offset = start + len(trimmed)`。
  - 对 `vram_samples.jsonl` 分块，当 `start + len(trimmed) < size`（或未以 `b"\n"` 结尾）时额外回退到最后一个 `b"\n"`，保证不输出残缺 JSON 行；若单行本身超出 `max_bytes`（块内无 `b"\n"`），不输出半行 JSON，返回空 `text`、`next_offset = start` 并附 `"line_too_long": True` 交由调用方告警或扩大上限。
  - `read_log_chunk(state_dir: Path, job_id: str, *, offset: int = 0, max_bytes: int = LOG_TAIL_LIMIT) -> dict[str, Any]`：按字节 `seek(offset)` 读取至多 `max_bytes`（限幅 **`1..LOG_TAIL_LIMIT`**，禁止 `0` 以免 `next_offset == offset` 停滞），返回 `{"text", "next_offset", "size", "truncated"}`。当 `size < offset` 时判定日志截断/轮转，置 `"truncated": True` 并从偏移 `0` 重读返回。
  - `GET /jobs/<id>/log`（`:611-614`）：带 `offset` 参数时返回 `{"log": chunk["text"], **chunk}`；仅带 `?tail=N` 时保持原响应 `{"log": str}` 不变以兼容 `tests/test_agent_service.py:330-331` 与 `tests/test_remote.py:819-836`。
  - 新增 `GET /jobs/<id>/telemetry?log_offset=N&vram_offset=M&max_bytes=K`（受 Bearer token 鉴权保护，`_query_int` 将 `max_bytes` 限幅为 **`1..LOG_TAIL_LIMIT`**）：返回 `{"job": status, "log": log_chunk, "vram": vram_dict_or_none, "vram_samples": samples_chunk}`。读取 `vram.json`、`vram_samples.jsonl` 及 `log_path` 前，必须以 `workdir.resolve()` 做归属校验并**逐段校验 `not part.is_symlink()`**（覆盖 `workdir` 下每一级父目录与叶子文件自身）。因冻结文件 `src/ftflow/core/vram.py:141-143` 非原子写入 `vram.json`，读取 `vram.json` 须限制大小 `<= 65536` 字节并包裹 `try/except (OSError, json.JSONDecodeError)`，异常或超限返回 `None`；缺失文件返回 `vram: None` / 空 `samples_chunk`（`size=0, next_offset=0, truncated=false`）。

### D2：`src/ftflow/deploy/remote.py` SSH 解析、指纹修复、一次性公钥引导与原子升级

- **`parse_ssh_command` 与 `add_remote` / `TargetAddRequest` 一致的注入防护**：
  - `parse_ssh_command(raw: str) -> dict[str, Any]` 仅接受标准 SSH 命令形态（可选 `ssh` 前缀）：`-p <port>`、可选 `-i <key_path>`（只做路径格式校验与 `expanduser`，不读文件内容、不透传任意选项）以及 `<user>@<host>`；**拒绝重复 `-p` 或 `-i` 标志**。
  - **三处同口径校验（`parse_ssh_command`、`add_remote`、`TargetAddRequest`）**：
    - `user` 严格匹配 `^[A-Za-z0-9_][A-Za-z0-9._-]{0,31}$`（禁止 `-` 开头以防 SSH 选项注入）。
    - `host` 必须以 `[A-Za-z0-9]` 开头、长度 `1..253`、不含空白/控制字符，仅允许字母数字及 `.-:`，明确**仅接受无方括号 IPv6 字面量**（如 `2001:db8::1`，拒绝 `[::1]`）。
    - `key`（若提供）拒绝前导 `-`、控制字符、`\x00` 以及 `".." in Path(key).parts`。
  - `parse_ssh_command` 另严格拒绝（抛 `FtwError(..., code=EXIT_CONFIG)`）：换行/回车/控制字符（`ord(ch) < 0x20 or ord(ch) == 0x7f`）、shell 元字符（`;`、`|`、`&`、`$`、`` ` ``、`<`、`>`、`'`、`"`、`\`、`(`、`)`、`{`、`}`、`[`、`]`）、任意未允许选项（如 `-o ProxyCommand`、`-o`、`-L`、`-R`、`-D`、`-J`、`-F`、`--`）、空或全空白 `user`/`host`、以及超出 `1..65535` 的端口。
  - 返回 `{"host": str, "user": str, "port": int, "key": str | None}`。
- **修复 `_capture_host_key_entry`（`:162-178`）与 `-o HashKnownHosts=no`**：
  - 在 `_ssh_options`（`:350-373`）至少当 `accept_new or known_hosts is not None` 时追加 `-o HashKnownHosts=no`，避免 Debian/Ubuntu 默认 `HashKnownHosts yes` 将 `tmp_known` 主机名哈希化后使 `_host_key_line` 找不到公钥行。
  - 调整 `_capture_host_key_entry` 顺序：先调用 `_run(ssh_argv(target, "true", accept_new=True, known_hosts=tmp_known))`，**立即**读取 `tmp_known` 中的 `line = _host_key_line(host, port, tmp_known)`。
  - 若 `line` 非空且 `fingerprint_of(line)` 非空，即使 `completed.returncode != 0`（如仅密码登录主机在 `BatchMode=yes` 下返回 `255 Permission denied`），仍正常返回 `(fingerprint, line)`，供上层展示并人工确认指纹。
  - 若 `tmp_known` 无公钥行（如网络拒绝连接、超时、DNS 失败）且 `completed.returncode != 0`，则沿用原路径按 `_failure_code(message)` 抛 `FtwError`（维持退出码 `13` 与 `tests/test_remote.py:137-166` 行为）。
- **一次性公钥引导 `bootstrap_public_key(root, alias, password, *, accept_new_host_key=False)`**：
  - **步骤 1（先钉指纹，绝不使用 `StrictHostKeyChecking=no`）**：先调用 `ensure_host_key(root, alias, accept_new=accept_new_host_key)`。未确认且未传 `accept_new_host_key=True` 时抛退出码 `18`（`HOST_KEY_CONFIRM_PREFIX`），绝不触碰 `~/.ftflow/known_hosts`。
  - **步骤 2（硬化生成或复用平台专用密钥对）**：在 `_ensure_platform_keypair` 中对 `~/.ftflow` 执行 `mkdir(mode=0o700)` 与 `chmod 0o700`；**拒绝 `~/.ftflow`、`id_ed25519`、`id_ed25519.pub` 任一路径为符号链接**；若私钥存在而 `.pub` 缺失，使用 `ssh-keygen -y -f` 导出 `.pub` 并设 `0o644`；若私钥缺失，在 `0o077` umask 下运行 `ssh-keygen -t ed25519 -N "" -C ftflow -f ~/.ftflow/id_ed25519`，确保私钥 `0o600`、公钥 `0o644`。
  - **步骤 3（stdlib `pty.openpty()` + `Popen` 单次状态机注入公钥，零明文留痕）**：
    - 严禁调用进程级 fork 派生 PTY（在多线程 uvicorn/FastAPI worker 中极易死锁）。统一使用 `master_fd, slave_fd = pty.openpty()` 与 `subprocess.Popen(..., stdin=slave_fd, stdout=slave_fd, stderr=slave_fd, start_new_session=True, close_fds=True)`：父进程立即关闭 `slave_fd`，在 `finally` 中关闭 `master_fd`，超时或中止时 `os.killpg` 并 `wait` 回收子进程。注释说明非 PTY 环境或未来 Windows 端口可采用临时 `SSH_ASKPASS` 助手脚本回退。
    - 硬化 SSH 引导选项：`-o BatchMode=no`、`-o NumberOfPasswordPrompts=1`、`-o GSSAPIAuthentication=no`、`-o HostbasedAuthentication=no`、`-o KbdInteractiveAuthentication=yes`、`-o PubkeyAuthentication=no`、`-o PreferredAuthentications=password,keyboard-interactive`、`-o ForwardAgent=no`、`-o ClearAllForwardings=yes`、`-o IdentitiesOnly=yes`、`-o ConnectTimeout=8`、`-o ControlMaster=no`、`-o StrictHostKeyChecking=yes`、`-o UserKnownHostsFile=<~/.ftflow/known_hosts>`。
    - 严格单次发送 PTY 提示状态机：匹配密码/口令提示时**最多写入一次** `password + "\n"`；若匹配到 `(yes/no)` / 指纹提示、OTP/2FA 提示或**第二次**密码提示，立即 fail-closed 中止并终止子进程组。
    - 公钥注入校验：先以单行 OpenSSH 公钥正则 `^(?:ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521)|sk-ssh-ed25519@openssh\.com|sk-ecdsa-sha2-nistp256@openssh\.com) [A-Za-z0-9+/=]+(?: [^\r\n]*)?$` 校验（零 `\r`/`\n`/`\x00`），以 `PUB={shlex.quote(pubkey)};` 传入，远端执行优先级安全的 POSIX 脚本：
      ```sh
      umask 077 && mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh" && touch "$HOME/.ssh/authorized_keys" && chmod 600 "$HOME/.ssh/authorized_keys" && { grep -qxF -- "$PUB" "$HOME/.ssh/authorized_keys" || { [ -s "$HOME/.ssh/authorized_keys" ] && [ -n "$(tail -c1 "$HOME/.ssh/authorized_keys")" ] && printf '\n' >> "$HOME/.ssh/authorized_keys"; printf '%s\n' "$PUB" >> "$HOME/.ssh/authorized_keys"; }; }
      ```
    - **密码绝不进入 `argv`、环境变量、磁盘文件、日志或异常文本**；对捕获输出与异常执行 `_scrub_secret(text, password)`（将非空密码替换为 `"***"`），并在函数退出时丢弃局部引用（注明 Python `str` 不可变，无法原地覆写内存）。
  - **步骤 4（先验免密再落盘 `key`）**：先以候选字典 `{**target, "key": str(priv_path)}` 调用 `BatchMode=yes` 的 `ssh ... true` 验证免密连通；**仅当验证通过后**才将 `str(priv_path)` 原子持久化到 `remotes.json` 对应记录的 `"key"` 字段（`0o600`）；验证失败则抛 `FtwError(..., code=EXIT_REMOTE_UNREACHABLE)`（附擦除密码后的摘要）且**不污染** `remotes.json`。
  - **注记 `key_path` 安全**：`remotes.json`（`0o600`）仅存路径，API 响应经 `_public_target`（`routes_targets.py:59-63`）剥离 `"key"`。
- **向后兼容扩展 `probe(root, alias, *, with_hardware: bool = False)`（`:460-492`）**：
  - 保留全部既有键 `{alias, host, system, python, gpu, agent_dir_exists, checked_at}`；同时兼容解析旧 4 字段输出（`Linux|Python 3.12.3|/usr/bin/nvidia-smi|yes`）与带 `containers`/`disk_free_gb` 的扩展输出（保持 `tests/test_remote.py:107-121` 通过）。
  - 仅当 `with_hardware=True`（由 `routes_targets.py:targets_test` 与 CLI `target test` 传入）时才调用 `hardware.collect_remote(alias, root)`，避免污染 `lab.json` 及在 `src/ftflow/deploy/orchestrate.py:199` / `src/ftflow/deploy/remote.py:1431` 引入额外 SSH 往返；因 `src/ftflow/core/hardware.py:281-290` 内部捕获 `FtwError` 并返回兜底 `HardwareProfile(accelerator="cpu", arch="unknown", stale=True)`，仅当未抛 `FtwError` 且 `not (profile.stale or profile.arch == "unknown")` 时才调用 `hardware.save_cache(profile)`，在 `except FtwError:` 或 `profile.stale or profile.arch == "unknown"` 时跳过写缓存并置 `"hardware": None`（不阻断连通测试）。
- **`agent_call` 查询白名单与 `job_telemetry`（`:957, 1010-1024`）**：
  - 将 `:957` 的 query 校验由 `r"tail=[0-9]{1,9}"` 改为参数级严格白名单解析：拆解 `&` 分段后仅允许 `{tail, offset, log_offset, vram_offset, max_bytes}` 且每个键至多出现一次、值严格匹配 `^[0-9]{1,9}$`。既有违规用例 `"/jobs/job-1/log?tail=10&x=1"`（`tests/test_remote.py:838-851`）仍抛 `EXIT_CONFIG`。
  - 新增 `job_telemetry(target: dict[str, Any], job_id: str, *, log_offset: int = 0, vram_offset: int = 0, max_bytes: int = 200_000) -> dict[str, Any]`，调用 `GET /jobs/{job_id}/telemetry?log_offset={...}&vram_offset={...}&max_bytes={...}`。
- **`deploy()` 运行期确认门、原子暂存切换回滚与 `status()` 三路径漂移字段（`:689-770, 862-888`）**：
  - 引入 `@dataclass(frozen=True) class DeployOptions`（`python`, `port`, `force`, `unit`, `confirm_with_running_jobs: bool = False`）与 `class RunningJobsError(FtwError)`（`code=EXIT_APPROVAL`，携带 `running_jobs: int`）。`deploy(root: Path, alias: str, options: DeployOptions | None = None, **legacy_kwargs: Any)` 保持参数 `<= 5`（兼容 `src/ftflow/cli/main.py:2141` 与 `tests/test_api_targets.py:108-134` 的 `fake_deploy(root, alias, **kwargs)` / `assert seen["unit"] == "systemd"` 锁，且拒绝未知关键字）。
  - **运行中任务确认门下沉至 `remote.deploy()`（同时保护 CLI 与 Web）**：执行 pre-check 时调用 `status(root, alias)`；若 `status()` 抛 `FtwError`（如 `13` 不可达或 `18` 指纹错误），**fail-closed 直接上抛**，绝不盲目覆盖部署；若已返回 `running_jobs > 0` 且 `not opts.confirm_with_running_jobs`，抛 `RunningJobsError(..., running_jobs=count, code=EXIT_APPROVAL)`（未安装/未运行返回 `running_jobs == 0` 正常放行）。
  - 若已运行、版本/代码指纹/unit 全一致且 `not opts.force`，走 `unchanged` 快路径，**不写入远端目录**。
  - 真正安装/升级时（避免 POSIX `mv src src.old` 嵌套 bug 并兼顾首次安装）：
    1. 暂存前：`rm -rf "$AGENT_ROOT/src.new" && mkdir -p "$AGENT_ROOT/src.new" "$AGENT_ROOT/bin"`，将平台包 `scp` 至 `$AGENT_ROOT/src.new/`，以 `PYTHONPATH="$AGENT_ROOT/src.new"` 校验 `--version`；失败则删除 `src.new` 中止，**在跑旧进程不受影响**。
    2. 停旧进程并等待退出；覆盖启动器前按存在性备份既有 `$AGENT_LAUNCHER`（`remote.py:532`）与 systemd unit（`$UNIT_PATH`，`remote.py:569`）：`{ [ ! -f "$AGENT_LAUNCHER" ] || mv "$AGENT_LAUNCHER" "$AGENT_LAUNCHER.old"; }`（当 `mode == "systemd"` 时同时执行 `{ [ ! -f "$UNIT_PATH" ] || mv "$UNIT_PATH" "$UNIT_PATH.old"; }`，兼顾首次安装无旧文件）。
    3. 原子切换：`rm -rf "$AGENT_ROOT/src.old" && { [ ! -d "$AGENT_ROOT/src" ] || mv "$AGENT_ROOT/src" "$AGENT_ROOT/src.old"; } && mv "$AGENT_ROOT/src.new" "$AGENT_ROOT/src"`。
    4. 写入启动器（与 unit）并拉起新 agent 轮询 `_wait_ready`；若失败，执行回滚：`rm -rf "$AGENT_ROOT/src.failed" && { [ ! -d "$AGENT_ROOT/src" ] || mv "$AGENT_ROOT/src" "$AGENT_ROOT/src.failed"; } && { [ ! -d "$AGENT_ROOT/src.old" ] || mv "$AGENT_ROOT/src.old" "$AGENT_ROOT/src"; }`，并按存在性恢复 `{ [ ! -f "$AGENT_LAUNCHER.old" ] || mv "$AGENT_LAUNCHER.old" "$AGENT_LAUNCHER"; }`（`mode == "systemd"` 时同步执行 `{ [ ! -f "$UNIT_PATH.old" ] || mv "$UNIT_PATH.old" "$UNIT_PATH"; }`）后尽力重启旧 agent（在错误提示中标注已回滚）。
  - `status(root, alias)`（`:862-888`）在**全部三条返回路径**（`:872` systemd 未活动、`:880` 未安装、`:888` 正常运行）均附带 `"local_build": local_build()`、`"drift"`（未运行时为 `False`，运行时为 `payload.get("build") != local_build()`）及 `"running_jobs"`（未运行时为 `0`）。

### D3：`dispatch.py` detached 增量同步、`evaluator.py` 远端 VRAM 与无循环接线

- **同步单任务与批量任务（`src/ftflow/deploy/dispatch.py`）**：
  - `dispatch_train()`（`:390`）在 `_job_spec`（`:108-132`）中显式加入 `"exclusive_gpu": True`，与远端 agent 的 `gpu.lock` 双保险落实 R6。
  - 新增 `sync_remote_job(root: Path, job: jobs.Job, *, on_terminal: Callable[[Path, str], None] | None = None) -> dict[str, Any]` 与 `sync_remote_jobs(root: Path, *, on_terminal: Callable[[Path, str], None] | None = None) -> dict[str, int]`：
    - 仅处理 `job.kind == REMOTE_KIND`（`runner.KIND_TRAIN_REMOTE`）且 `job.status in ("running", "lost")` 的任务。
    - 写入任何文件前先校验 `job.log_path` 与 `job.run_dir` resolve 后严格归属工作区 `root`（拒绝路径穿越与越界 symlink）。
    - 每次同步前获取非阻塞文件锁 `locks.acquire(root, (f"remote_sync-{job.id}",))`；锁被占用（如 `daemon` 与 `web` 同时 tick）立即返回 `{"status": "skipped_locked"}`，保证 `run_dir` 文件零并发写冲突。
    - 若 `run is None`（运行上下文缺失），在 `offline >= LOST_AFTER_S` 时安全跳过 `_mark_lost` 的 `run_dir` 写入（仅更新 `jobs.mark_lost` 与触发 `on_terminal`），防止空引用异常。
    - 从 `run_dir/telemetry_cursor.json` 读取 `{"log_offset": int, "vram_offset": int}`（缺失或损坏时重置为 `0`），调 `remote.job_telemetry(target, job.id, log_offset=..., vram_offset=...)`。
    - **失败宽限**：捕获 `FtwError` 调 `_record_offline(run)`（`:237-244`）；满 `LOST_AFTER_S = 60.0`（`:33`）时调 `_mark_lost`（`:247-250`）并保留 GPU 独占封锁，且当传入 `on_terminal` 时通知终态。
    - **字节精确追加、截断重置与崩溃重复窗口**：成功时调 `_touch_contact(run)`（`:218-223`）；日志写入 `root / job.log_path` 与 `vram_samples.jsonl` 采用二进制 `"ab"`（若 `truncated` 为真则改 `"wb"` 重写并将偏移置 `next_offset`）。**设计注记**：`"ab"` 追加与 `telemetry_cursor.json` 的 `os.replace` 非跨文件事务；若两步间进程崩溃，下一轮会按旧游标重拉最后一段（最多出现尾部重复窗口，但不会丢字节；截断场景可通过 `"wb"` 自愈）。
    - **原子写 `vram.json` 与游标**：当载荷含有效 `vram` 对象时，通过临时文件 + `fsync` + `os.replace` 原子写入 `run_dir / vram.json`（避免 `evaluator.py` / `api/common.py` 读到半截 JSON）；同样原子写 `run_dir / telemetry_cursor.json`。
    - **终态排空日志与 `.part` 遥测预刷新（防 `conflict` 退出 18）**：
      1. 当远端 `job.status != "running"` 且 `log["next_offset"] < log["size"]` 时，在调用 `_collect()` / `write_error_report()` / `on_terminal` **之前**执行有界循环排空尾部日志分块（例如最多 32 块；若仍未追平则回退调用 `remote.job_log(target, job.id, LOG_TAIL)`）。
      2. 在 `_collect()`（`:176-207`）调用 `remote.fetch_artifacts()` **之前**，**仅**对两项运行期实时缓存文件（`vram.json`、`vram_samples.jsonl`）执行 `.part` 临时文件下载 + manifest SHA-256 校验 + 原子 `os.replace` 覆盖本地副本，防止远端与本地增量副本字节差异触发 `fetch_artifacts()` 的 `"conflict"`（`EXIT_REMOTE_VERIFY = 18`）；adapters、weights 与其余产物仍严格保留 `"conflict"` 拒绝策略。
      3. 校验通过落库终态后，在锁外调用 `on_terminal(root, job.id)`（若提供）。
- **无循环依赖与 `fitness_check.sh` 核验**：
  - `src/ftflow/supervisor/worker.py:26` 已存在 `from ftflow.deploy import dispatch`；`src/ftflow/deploy/dispatch.py:13-26` 无 `supervisor` / `api` 导入；`scripts/fitness_check.sh:16-18` 仅禁止 `deploy -> supervisor`。
  - `daemon.py` 直接 `from ftflow.deploy import dispatch` **无循环依赖且通过 `fitness_check.sh`**；终态通知通过 `on_terminal=service.notify_job_terminal` 回调注入。
- **接线 `daemon.py` 与 `api/app.py`**：
  - `src/ftflow/supervisor/daemon.py:402-415` 在 `service.reap(root)` 之后、`monitor.poll(root)` 之前调用 `dispatch.sync_remote_jobs(root, on_terminal=service.notify_job_terminal)`（外包 `try/except Exception` 记 stderr，不拖垮 daemon 主循环）。
  - `src/ftflow/api/app.py:293-307` 的 `_pipeline_loop` 在 `pipelines.advance_pipelines` 前通过 `await asyncio.to_thread(dispatch.sync_remote_jobs, root, on_terminal=service.notify_job_terminal)` 触发同口径同步（外包 `try/except Exception` 记 warning，不拖垮 Web 进程）。
  - `src/ftflow/api/routes_projects.py:579-608` 的 `stream_log` 无需改动，因本地 `log_path` 被增量追加且截断时触发 `previous > 0 and position == 0` 提示分支，天然兼容现有 SSE 流。
- **`evaluator.py:_vram_pair` 远端别名修复（`:435-449`，对齐 `api/common.py:518-525`）**：
  - 保持 `supervisor/monitor/evaluator.py` 零 `deploy` 导入：抽取 `_job_target_alias(root: Path, job: jobs.Job) -> str | None`。若 `job.kind.endswith(".remote")`，用纯标准库 `json` 读取 `run_dir / "remote.json"` 的 `"alias"`（校验匹配 `^[A-Za-z0-9._-]+$` 且拒绝 `"."` / `".."`），缺失、损坏或非法时返回 `None`（`_vram_pair` 返回 `(peak, None)`，**绝不回退 `"local"`**！）；**仅**对非远端任务返回 `"local"`。

### D4：`src/ftflow/api/routes_targets.py` 安全边界与契约

- **输入模型校验与注入防护**：
  - `TargetAddRequest`（`:34-41`）：与 D2 保持完全同口径——`user` 改为 `^[A-Za-z0-9_][A-Za-z0-9._-]{0,31}$`，`host` 校验以 `[A-Za-z0-9]` 开头、无空白/控制字符且仅允许无方括号 IPv6 字面量，`key` 拒绝前导 `-`、控制字符、`\x00` 与 `".." in Path(key).parts`。
  - `TargetParseRequest`：`command: str = Field(min_length=1, max_length=1024)`。
  - `TargetBootstrapKeyRequest`：`password: SecretStr = Field(min_length=1, max_length=1024)`，附加 Pydantic field validator 拒绝空串与 `\r` / `\n` / `\x00`（**错误消息绝不插值密码值**）；`accept_new_host_key: bool = False`。
- **新增端点**：
  1. `POST /api/targets/parse`（纯计算解析，无写盘、无需 `Idempotency-Key`）：调用 `remote.parse_ssh_command(payload.command)`，返回 `200 {"host", "user", "port", "key"}`；非法输入返回 `422` Problem（`code=EXIT_CONFIG`）。
  2. `POST /api/targets/{alias}/bootstrap-key`（一次性密码引导，**禁止**写入 `jobs.db` 幂等缓存以免留存凭据请求指纹）：
     - 全程在 `with _target_lock(alias):` 内串行执行（防止与并发 `deploy`/`bootstrap` 冲突）。
     - 捕获 `FtwError` 时先对 `exc.message` 与 `exc.hint` 执行 `remote._scrub_secret(..., secret)` 再交给 `target_failure`（指纹未确认/变更退 `502` 带对应 `ERROR_HOST_KEY_*` type 与 `code=18`；不可达退 `502` `code=13`）。
     - 捕获非预期 `Exception` 时**禁止调用 `logger.exception` 或打印 traceback/密码**，直接返回 HTTP `500` Problem Details。
     - `200` 响应经 `scrub_obj(root, result)` 清洗后返回 `{"alias", "bootstrapped": True, "fingerprint", "cli": f"ftflow target test {alias}"}`（不回显 `key` 或 `password`）；`api/app.py:345-353` 的 `validation_exception_handler` 仅拼接 `loc` 与 `msg`（不含 `input`），确保密码永不进入日志、响应或异常堆栈。
- **扩展既有端点**：
  - `GET /api/targets`（`:71-78`）：继续调用 `_public_target`（`:59-63`）剥离 `"key"`，同时附带 `"local_build": remote.local_build()`；每行经 `try/except FtwError` 包裹 `hardware.load_cached(alias)` 读取可选缓存 `"hardware"` 摘要（损坏或无缓存时降级 `None`，不阻断列表）及 `"drift": bool(row.get("build") and row.get("build") != local_build)`（在线运行漂移以 `/status` 为准）。
  - `POST /api/targets/{alias}/test`（`:98-110`）调用 `remote.probe(root, alias, with_hardware=True)`（`remote.probe` 默认仍为 `with_hardware: bool = False`；Task 4 仅更新 `tests/test_api_targets.py:73, 100, 219` 的 3 处 `def` 桩签名及 `:58, 169` 的 2 处 `lambda root, alias:` 桩以接收 `with_hardware: bool = False` 或 `**_`，既有断言逐字保留且通过）；与 `GET /api/targets/{alias}/status`（`:112-119`）均经 `scrub_obj(root, ...)` 透传扩展字段。
  - `POST /api/targets/{alias}/deploy`（`:121-139`）：`TargetDeployRequest` 新增 `confirm_with_running_jobs: bool = False`。在 `_target_lock(alias)` 内调用 `remote.deploy(...)`（保留既有 `python`/`port`/`force`/`unit` 关键字并在 `confirm_with_running_jobs=True` 时透传，确保 `tests/test_api_targets.py:108-134` 不修改即可通过）；运行中任务拦截统一由 `remote.deploy()` 执行并在 `status()` 抛 `13`/`18` 时 fail-closed 返回 `target_failure`。由于 `problem_response()`（`api/common.py:238-253`）无 `running_jobs` 关键字参数，捕获 `remote.RunningJobsError`（`code=EXIT_APPROVAL` = `6`）时直接用 `problem_body(...)` 显式写入 `body["running_jobs"] = exc.running_jobs` 后返回 HTTP `409` `JSONResponse`（`type="urn:ftflow:error:approval-required"`）。
- **`Idempotency-Key` 合同（与既有测试对齐）**：
  - `tests/test_api_targets.py`（除 `:126`、`:250` 的 deploy 外）与 `tests/test_error_codes_contract.py:183, 192` 均省略 `Idempotency-Key`。
  - **锁定口径**：既有写路由 `POST /api/targets`、`DELETE /api/targets/{alias}`、`POST /api/targets/{alias}/deploy` 采用 **optional-honored**（省略头保持既有行为）。传入 `Idempotency-Key` 时校验长度并通过 `idempotent_lookup` / `jobs.idempotency_claim` 绑定以下精确 `scope`：
    - `target:add:{alias}`
    - `target:remove:{alias}`
    - `target:deploy:{alias}`
  - 同键异体返回 `409`；重放响应复用同一 JSON 对象结构（不含 `job_id` 字段）；当 `deploy` 因 `409`（`code=6`）或 `502` 失败时必须调用 `jobs.idempotency_release(root, scope, key)` 释放占位键以便用户确认后重试。`POST /api/targets/{alias}/test`、`POST /api/targets/parse`、`POST /api/targets/{alias}/bootstrap-key` 均豁免持久化幂等记录。

### D5：前端「算力与云卡」一级视图、`TargetsPanel.tsx` 与静态红线

- **导航与图标**：
  - `web/src/components/Icons.tsx` 新增 `ServerIcon`（沿用 `IconBase`，无硬编码色值）。
  - `web/src/components/TopBar.tsx:19, 39-63` 的 `ActiveView` 新增 `"targets"`，`NAV_ITEMS` 新增第 7 项 `{ id: "targets", label: "算力与云卡" }`（既有 6 项名称逐字保留，`check_m1b_onboarding.mjs:340-342` 继续通过），`renderNavIcon` 增加 `case "targets": return <ServerIcon size={14} />;`。
- **零依赖纯函数层 `web/src/lib/m3a_helpers.ts`**：
  - 零 `import` / `export ... from`，仅使用 Node 22 原生可擦除 TypeScript 语法。
  - 提供：`validateAlias`、`validatePort`、`looksLikeSshCommand`、`classifyTargetFailure`（基于 Problem `type` 与 `code` 区分待确认指纹 `18`、指纹已变更 `18`、需确认运行中任务升级 `6`、不可达 `13`）、`formatTargetHardwareSummary`、`shouldShowDriftBanner`、`isPasswordBootstrapAllowed`（仅在无 `key` 且主机指纹已确认或用户勾选首次确认时开放密码提交）。
- **API 客户端 `web/src/lib/api.ts`**：
  - 仅使用 `import type` 引入类型，保持运行时无多余循环依赖。
  - 新增类型：`ParsedSshCommand`、`TargetContainers`、`TargetHardwareSummary`、`TargetBootstrapResult`、`TargetDeployOptions`；扩展 `Target`（可选 `hardware?`、`drift?`、`local_build?`）、`TargetProbe`（可选 `containers?`、`disk_free_gb?`、`hardware?`）、`TargetStatus`（可选 `local_build?`、`drift?`、`running_jobs?`）。
  - 新增函数：`parseTargetSshCommand(token, command)`、`bootstrapTargetKey(token, alias, payload)`；扩展 `deployTarget` 的 `TargetDeployOptions` 参数保持可选且向后兼容（`confirmWithRunningJobs?: boolean` 映射为 `confirm_with_running_jobs`），确保 Task 5 期间尚未移除 `renderRemoteTargetsCard()`（`web/src/App.tsx:1284`）时编译通过。
- **组件 `web/src/components/TargetsPanel.tsx`（全部函数 `<= 50` 行、参数 `<= 5`）**：
  - 覆盖完整向导流：粘贴 SSH 命令自动解析填表 → 登记 → 测试与可视化指纹确认卡（待确认 vs 指纹变更绝不自动重试）→ 认证方式二选一（一次性密码注入公钥并立即清空输入框 state / 本地密钥文件路径）→ 硬件卡片（GPU 型号、显存、CUDA、可用磁盘、`podman`/`docker` 双引擎就绪徽章）→ agent 状态与代码漂移横幅（检测到 `drift` 或 `running_jobs > 0` 时展示内联确认再升级）→ 目标列表行内二次确认删除。
  - 严守静态卫生：零 `window.confirm`/`alert`/`prompt`、零 `#hex`/`rgb()`/`rgba()`/`hsl()`（含注释）、零 TS `any`、零 `dangerouslySetInnerHTML`、零 `<a href>`、零 `new EventSource`、零裸 `✓`/`✗`。
- **`web/src/App.tsx` 与 `web/src/styles.css`**：
  - `App.tsx` 在 `renderActiveView()`（`:2438-2504`）新增 `case "targets":` 挂载 `<TargetsPanel />`；移除 `renderRemoteTargetsCard()`（`:1316-1436`）及仅服务它的冗杂表单状态，将 `:1936`、`:1979`、`:2249` 三处重复挂载替换为单个导航按钮（`"去算力与云卡配置"` `<button type="button" onClick={() => setView("targets")}>`），保留 `<details className="card dev-tools">`（`:1930-1938`）、全部 `#step-1..5` 锚点、`useEffect([selected])` -> `useEffect([view])` -> `pendingDeepLink` 顺序及全部既有 JSX 自闭合计数。
  - `web/src/styles.css`（当前共 `6202` 行）仅在文件末尾（`:6202` 之后）追加仅使用 CSS 主题变量的 `.cloud-m3a-*` 样式类，零裸色值。
  - 新增第 12 项自检脚本 `web/scripts/check_m3a_cloud.mjs`（运行时测试 `m3a_helpers.ts` 纯函数；扫描 `TargetsPanel.tsx`/`TopBar.tsx`/`Icons.tsx` 的零 `<a href>` 与卫生红线，**不扫描 `App.tsx` 既有 `:2006` `<a href={`#step-${item.number}`}>`**；校验 `App.tsx` 挂载、零 `renderRemoteTargetsCard`、`styles.css` 类覆盖与 `api.ts` 契约）。

### D6：测试策略与诚实边界

- **离线自动化测试（无真实外网或 GPU）**：
  - `tests/test_agent_service.py`：覆盖 `build_hash` 含 `core/vram.py` 变化、只读 `GET /health` 的 `build` 与 `running_jobs`、`run_dir` 持久化与逐段 symlink 拒绝、锁先于截断日志获取、非阻塞 `gpu.lock` 并发 `409` (`code=17`, `blocking_job_id`) 且经 `pass_fds` 跨越 agent 重启、`/log?offset=&max_bytes=` 限幅 `1..LOG_TAIL_LIMIT` 与 UTF-8 边界截断重置、`/telemetry` `vram.json` 损坏容错与 `vram_samples.jsonl` 行边界截断。
  - `tests/test_remote.py`：覆盖 `parse_ssh_command` / `add_remote` 正反例（前导 `-`、元字符、`-o ProxyCommand`、`-L`/`-R`、重复 `-p`/`-i`、无方括号 IPv6、换行、越界端口、空 host/user）、`_capture_host_key_entry` 认证退 `255` 仍返回指纹且含 `-o HashKnownHosts=no`、无公钥行仍退 `13`、`bootstrap_public_key` 假 `pty.openpty` + `Popen` 验证（先钉指纹、单次提示状态机、拒绝 symlink、先验 `BatchMode=yes` 再写 `key`、密码脱敏不入 argv/env/盘/异常）、`probe` 旧 4 字段兼容与 `with_hardware=True` 门控（含 `except FtwError:` 与 `profile.stale or profile.arch == "unknown"` 跳过 `save_cache` 置 `None`）、`agent_call` 查询白名单、`deploy` `DeployOptions` / `RunningJobsError` 门禁 / `src.new` 暂存校验与 `src.old` + launcher/unit（`[ ! -f ... ] || mv ...`）失败回滚、`status` 三路径 `drift`/`running_jobs`。
  - `tests/test_remote_telemetry.py`（新建）+ `tests/test_monitor.py` + `tests/test_daemon.py`：覆盖 `sync_remote_job` 并发 `remote_sync-{id}` 锁跳过、路径归属校验、字节增量 `"ab"` 追加、截断重置游标、原子 `vram.json`、`60s` 失联标 `lost`（含 `run is None` 守卫）、终态前排空尾部日志与 `_collect()` 仅对 `vram.json`/`vram_samples.jsonl` 做 `.part` SHA-256 刷新防 `conflict` + `on_terminal` 回调、`evaluator._vram_pair` 对远端缺失/损坏 `remote.json` 返回 `(peak, None)`（绝不回退 `"local"`）与 `daemon.py`/`api/app.py` 接线。
  - `tests/test_api_targets.py`：仅更新 `:73, 100, 219`（及 `:58, 169` lambda 桩）接受 `with_hardware: bool = False` / `**_`，保留全部既有断言不变；新增覆盖 `/targets/parse`、`TargetAddRequest` 注入拦截、`/targets/{alias}/bootstrap-key`（`_target_lock`、`SecretStr` 不回显、控制字符 422、异常无 traceback 日志、指纹错误映射）、`GET /targets`（无 `key`、`hardware` `FtwError` 容错、`local_build`/`drift`）、`/targets/{alias}/deploy` 经 `remote.deploy()` 拦截 `running_jobs > 0` 返 `409` `code=6` + `running_jobs` 字段、可选 `Idempotency-Key` 精确 scope 重放/`409`/失败释放。
  - 前端门禁：`pnpm -C web build` + 全部 **12 项** `web/scripts/check_*.mjs`（含新增 `check_m3a_cloud.mjs`）。
- **诚实边界与未验证声明**：
  - 本里程碑全部单测在无 GPU 的 Linux VM 离线执行；**真实 AutoDL / RunPod 云卡 SSH 密码引导、真实 `nvidia-smi` 显存曲线、`cuda:0` 训练期实时遥测 screenshots 以及 `AGENTS.md §1.3`「detached 远端实时信号流」的真机闭环**，必须在接入真实 GPU 云主机后另行验收并更新 `AGENTS.md §1.3`。
  - M3-B（`REQ-CLOUD-002` 动态 CUDA/双引擎/托管隔离 venv 决策与 `REQ-CLOUD-004` 云端导出回传清理）不在本 ADR 范围。

## 被否方案

- **引入 `paramiko` 或 `sshpass` 处理密码登录**：违反零新依赖冻结约束（`uv.lock` 保持 35 包），且 `sshpass` 存在进程列表/环境泄露密码风险；改为复用系统 OpenSSH + stdlib `pty.openpty()`/`Popen` 一次性注入公钥并退回 `BatchMode=yes` / `ControlMaster`。
- **使用系统 `keyring` 长期缓存云卡 SSH 密码**：AutoDL/RunPod 临时实例口令生命周期短且引入新依赖与凭据托管面；改为仅内存瞬态注入公钥后立即丢弃局部引用（注明 Python `str` 不可变，无法原地覆写内存），远端通道仍只留平台 `id_ed25519` 私钥路径（`0o600`）。
- **由远端 agent 主动推送遥测到控制面入站端口**：需要暴露控制面公网端口或维护反向隧道，穿透 NAT 风险高且违背控制面单向经 SSH 管控的边界；改为沿用 `ControlMaster` 复用信道由控制面按 `5s` 周期增量拉取 `/jobs/<id>/telemetry`。
- **重写 `routes_projects.py:stream_log` 直接代理远端 HTTP**：破坏「先落盘后投影」与统一 SSE 契约，断连会丢事件；改为 `dispatch.sync_remote_job` 追加写入本地 `log_path`，复用既有 `stream_log` 与 `monitor.poll`。
- **在 `deploy/remote.py` 中直接 `scp` 覆盖运行中的 `src/`**：升级中途断网或版本不符会损坏在跑任务；改为 `src.new` 暂存 + `--version` 握手 + `src -> src.old` 与 launcher/unit 备份原子切换与失败回滚。
- **修改 `core/spec.py` / `tests/golden/project_schema.json` 或 `AGENTS.md`**：云卡接入与遥测属于传输与控制面编排，不需变更 Canonical Spec；`AGENTS.md` 仅余 209 字节余量，必须冻结零改动。
- **在 `evaluator.py` 直接 `import ftflow.deploy` 或远端缺 `remote.json` 回退 `"local"`**：前者耦合 SSH 部署模块，后者在远端缺元数据时误用本机显存容量（与 `api/common.py:518-525` 冲突）；改为用纯标准库读取 `run_dir/remote.json` 的 `alias`，远端解析失败返回 `None`。

## 后果、风险与回滚

- **正面后果**：打通云卡粘贴命令接入、密码机首次指纹确认与一键公钥引导、跨重启存活的远端 `gpu.lock` 独占保护、agent `src.new` 原子升级与运行中确认门、以及 detached 训练实时日志/显存/告警与自动回收；维持 `uv.lock` 35 包、Canonical Spec、`core/vram.py` 与 `AGENTS.md` 零改动。
- **风险与缓解**：
  1. **SSH 命令注入与路径穿越**：`parse_ssh_command`、`add_remote`、`TargetAddRequest` 同口径拦截前导 `-`、`user`/`host`/`key` 非法字符、控制字符、元字符、`-o ProxyCommand`/`-L`/`-R` 与重复标志；`agent_call` 严格限定 query 键集合与纯数字值；`agent/service.py` 对 `workdir` 下每一级目录与叶子文件执行 `not part.is_symlink()`。
  2. **密码泄露风险**：`SecretStr` + 控制字符 validator（消息不插值密码）+ `validation_exception_handler` 不输出 `input` + `bootstrap_public_key` 与 `routes_targets` 对输出/异常/`exc.message`/`exc.hint` 执行 `_scrub_secret`、意外异常禁止 `logger.exception`、永不落盘与进 `jobs.db` 幂等表。
  3. **PTY 环境差异**：部分容器/无头平台或未来 Windows M4 环境可能不支持 `pty.openpty()`；已在 D2 注释记录 `SSH_ASKPASS` 回退路线，Linux/macOS 默认走 stdlib `pty.openpty()` + `subprocess.Popen`（避免多线程下 fork 死锁）。
  4. **升级回滚窗口与在跑任务**：`remote.deploy()` 在 `running_jobs > 0` 且未传 `confirm_with_running_jobs=True` 时抛 `RunningJobsError`（HTTP `409` `code=6` + `running_jobs`）；`status()` 异常时 fail-closed；先在 `src.new` 完成 `--version` 握手再停旧切换，失败回滚 `src.old` 与 launcher/unit 备份。
  5. **并发拉取写损坏与崩溃重放窗口**：`remote_sync-{job_id}` 非阻塞 flock 避免 `daemon` 与 `web` 同时写入同一任务日志/游标；`vram.json` 与 `telemetry_cursor.json` 全走原子替换；终态 `_collect()` 先对两项遥测文件做 `.part` 校验替换防止 `conflict`（`18`）；`"ab"` 与游标原子写间的崩溃重复窗口已在 D3 明确记录。
  6. **前端既有守卫**：保持 `TopBar.tsx` 原 6 个导航文字不变、保持 `App.tsx` 的 `useState<ActiveView>("home")`、`<details className="card dev-tools">`、`#step-1..5` 锚点、`pendingDeepLink` 顺序与全部 JSX 自闭合计数不变；`check_m3a_cloud.mjs` 仅对新增/修改导航组件扫描零 `<a href>`。
- **回滚**：按 Tasks 1–6 独立提交，任一任务可单独 `git revert`；无数据库 DDL 变更，无新依赖；回滚 Task 4/5/6 不影响既有远端记录 `state/remotes.json`。

## 验收判据（GWT）

1. **`REQ-CLOUD-001`（SSH 解析、指纹抓取修复与公钥引导）**：Given 一段 `ssh -p 31234 root@connect.example.com` 或含前导 `-`/`;`/`-o ProxyCommand`/`-L`/重复 `-p`/换行的恶意串，When 调用 `POST /api/targets/parse`、`POST /api/targets`、`POST /api/targets/{alias}/test` 与 `POST /api/targets/{alias}/bootstrap-key`，Then 合法串正确拆解而恶意串返 `422`（`code=2`）；认证退 `255` 但 `tmp_known` 有公钥时仍返回 `code=18` 与 `SHA256:` 指纹（`-o HashKnownHosts=no`，无公钥行仍退 `13`）；公钥引导先钉指纹、采用 `pty.openpty()` + `Popen` 单次提示状态机、拒绝 symlink、密码绝不出现在 argv/env/盘/日志/响应/异常、先通过 `BatchMode=yes` 验证再原子写入 `0600` `id_ed25519` 路径。
2. **`REQ-CLOUD-001`（`probe` 扩展、导航与云卡向导）**：Given 已免密连通目标机，When 打开顶栏第 7 项「算力与云卡」并执行测试，Then `probe(with_hardware=True)` 兼容旧 4 字段并追加 `containers: {podman, docker}`、`disk_free_gb` 与可选 `hardware` 摘要（`except FtwError:` 或 `profile.stale or profile.arch == "unknown"` 时跳过写缓存并置 `None`）；`GET /api/targets` 不含 `key`；`TargetsPanel.tsx` 覆盖粘贴解析、指纹确认、认证方式切换、硬件/容器卡片、内联删除确认且通过 `check_m3a_cloud.mjs` 与全部既有 11 项 `check_*.mjs`。
3. **`REQ-CLOUD-003`（agent 底座、GPU 互斥锁与原子升级）**：Given `agent/service.py` 纯标准库运行，When 修改 `core/vram.py`、`POST /jobs` 并发起第二 GPU 任务或调用 `deploy()` 升级，Then `build_hash` 发生变化、`GET /health` 只读返回 `build` 与 `running_jobs`、锁先于打开 `log_path` 获取且经 `pass_fds` 跨 agent 重启存活、第二个 `exclusive_gpu=True` 任务获 HTTP `409`（`code=17` + `blocking_job_id`）、`running_jobs > 0` 且未确认时 `remote.deploy()` 与 `POST /api/targets/{alias}/deploy` 返 HTTP `409`（`code=6` + `running_jobs`）、`status()` 异常 fail-closed、`deploy` 经 `src.new` 校验后原子切换并在失败时回滚 `src.old` 与 launcher/unit 备份。
4. **`REQ-CLOUD-003`（detached 增量遥测与远端 VRAM 评估）**：Given 远端 detached 任务运行中及随后进入终态，When `daemon.py` / `api/app.py` 周期触发 `dispatch.sync_remote_jobs`，Then 获 `remote_sync-{job_id}` 非阻塞锁、经 `GET /jobs/<id>/telemetry` 增量 `"ab"` 追加本地日志与 `vram_samples.jsonl`（UTF-8/行边界截断，`truncated=true` 时重置偏移 `0`）、原子替换 `vram.json`、`evaluator._vram_pair` 读 `remote.json` 合法 `alias` 或在远端无效时返回 `(peak, None)`（绝不回退 `"local"`）、`stream_log` 持续推送新增日志、连续失联满 `60s` 标 `lost`、远端退出后先排空尾部日志再在 `_collect()` 刷新两项遥测缓存文件并校验全部产物 SHA-256 及触发 `on_terminal`。
5. **门禁与边界约束**：Given 无改动冻结文件（含 `AGENTS.md` `388 行 / 32,559 字节`、`uv.lock` 35 包），When 执行后端 gate（`uv run pytest -q`、`uv run ruff check .`、`uv run mypy`、`bash scripts/fitness_check.sh`）与前端 gate（`pnpm -C web build` + 全部 12 项 `web/scripts/check_*.mjs`），Then 全部通过（除已知 VM 基线外）；真实云卡真机 smoke 与 `AGENTS.md §1.3` 闭合列为真机待验项。
