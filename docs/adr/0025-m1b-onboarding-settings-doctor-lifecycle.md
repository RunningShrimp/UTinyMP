REQ: REQ-ONB-001, REQ-ONB-002, REQ-ONB-003, REQ-ONB-004, REQ-ONB-005

# ADR-0025 M1-B 新手引导、设置中心、环境体检与项目生命周期底座

- 状态：已接受（2026-12-26）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/core/settings.py`（新建）、`src/ftflow/core/lifecycle.py`（新建）、`src/ftflow/core/tutorial.py`（新建）、`src/ftflow/core/assets/tutorial/raw.jsonl`（新建）、`src/ftflow/core/{spec,paths,workspace,overview,models,doctor,jobs,chat,importer,runner,export,registry}.py`、`src/ftflow/agent/planner.py`、`src/ftflow/runtime/distill.py`、`src/ftflow/adapters/container.py`、`src/ftflow/deploy/remote.py`、`src/ftflow/supervisor/worker.py`、`src/ftflow/api/{common,app,routes_chat,routes_projects,routes_settings,routes_doctor,routes_lifecycle}.py`（后三者新建）、`src/ftflow/cli/main.py`、`tests/golden/project_schema.json`、`web/index.html`、`web/src/{styles.css,App.tsx}`、`web/src/lib/{api.ts,m1b_helpers.ts}`（后者新建）、`web/src/components/{Icons,HomeView,TopBar,Sidebar,SettingsPanel,DoctorPanel,ProjectManageModal}.tsx`（新建）、`web/src/components/{NewProjectModal,DataReports}.tsx`、`web/scripts/check_m1b_onboarding.mjs`（新建）、`docs/design/architecture.md`、`docs/spec/prd-v0.2.md`、`AGENTS.md`
- 相关：`docs/spec/prd-v1.0.md`（`REQ-ONB-001~005`、`NFR-01`、`OQ-07`）、`docs/adr/0014-chat-session-store-and-sse.md`、`docs/adr/0015-spec-task-brief-extension.md`、`docs/adr/0016-planner-llm-provider.md`、`docs/adr/0021-unified-error-codes-and-exec-events.md`、`docs/adr/0022-web-novice-onboarding-and-playground.md`、`docs/adr/0023-model-weight-export-and-env-doctor.md`、`docs/adr/0024-m1a-runtime-and-ui-hardening.md`；`docs/design-system/ftflow-console/MASTER.md`（见决策 6 覆盖声明）；`AGENTS.md` §0.2、§0.3、§1.1、§2.1、§2.3、§2.4、§2.6（R1/R4/R6/R7/R12）、§3.1–§3.6、§4 #2、§6.0、§6.3、§6.7 #6

## 背景

M1-A（ADR-0024）清零了 7 项运行时与 UI 关键断点后，面向新手零 CLI 上手的 M1-B 基座仍存在以下结构性缺口：

1. **凭据与运行偏好散落环境变量（`REQ-ONB-003`）**：对话规划器（`src/ftflow/agent/planner.py:955`）、蒸馏教师与评委（`src/ftflow/runtime/distill.py:333,894,1695`）及模型缓存根（`src/ftflow/core/models.py:69`、`src/ftflow/core/doctor.py:240`、`src/ftflow/cli/main.py:2381`）缺乏统一的工作区级配置与受限权限机密存储；`planner.py:783` 的 `_http_complete` 仅支持 OpenAI `/chat/completions` 且未覆盖 Anthropic `/v1/messages`；`web/src/App.tsx:2044-2049` 在顶栏无条件渲染明文 `placeholder="token（可选）"` 输入框，混淆控制面鉴权 Token 与 LLM 密钥；`distill.py:1144-1145` 在评委调用 `_judge_trace` 时默认注入教师 `api_key_env`，且 `distill.py:1155,1161,1185` 未对错误原文脱敏；`supervisor/worker.py:149-163` 直接把子进程 fd 接到 `log`，绕过流式脱敏。
2. **环境体检仅暴露于 CLI（`REQ-ONB-004`）**：`src/ftflow/core/doctor.py` 已实现 L1 只读检查与 R1/R4/R7 修复，但缺少 Web API；`doctor._running_jobs`（`doctor.py:369-377`）受限于 `JOBS_SCAN_LIMIT = 200`；远端检查回调 `_doctor_remote_checker` 滞留在 `src/ftflow/cli/main.py:1993-2106`，Web 路由无法复用；`doctor.apply_fixes`（`doctor.py:423-430`）已占满 5 个参数，无法直接追加 `remote_check_fn` 与 `approved_by`。
3. **缺少中文显示名与完整生命周期管理（`REQ-ONB-005`）**：`Metadata`（`src/ftflow/core/spec.py:32-36`）仅含受限于 `^[a-z][a-z0-9-]{1,38}$` 的 `name`；缺少显示名重命名、工程配置克隆、磁盘统计、受保护的 checkpoint 清理及二阶段回收站删除；`jobs`（`src/ftflow/core/jobs.py:41-58`）与 `conversations`（`src/ftflow/core/chat.py:343-357`）缺乏归档列，同 slug 重建可能静默继承历史任务与会话记录；`src/ftflow/api/common.py:327-331` 的 `project_names()` 未显式排除点前缀目录（如 `.tmp-*`）。
4. **首屏缺引导与教程示例（`REQ-ONB-001`）**：`examples/tutorial/raw.jsonl`（20 行、4,520 字节）仅存在于仓库示例目录，打包后不可通过 `importlib.resources` 读取，Web 首页无法一键创建带示例数据的完整项目。
5. **前端深色默认、外链字体与 `App.tsx` 膨胀（`REQ-ONB-002`）**：`web/index.html:10-15` 外链 Google Fonts 违反 `NFR-01` 离线与国内可用性要求；`web/src/styles.css` 默认深色且在 `:root` 之外存在 9 处硬编码 `rgba(...)`（6 处暗色底/阴影与 3 处浅色调 tint）、`.topbar`（行 78）未换行、`.layout`（行 194-198）在行 197 硬编码 `min-height: calc(100vh - 45px)` 且 `.badge.ok`（行 331）存在多余 `margin-left: 8px`；`web/src/App.tsx`（2,146 行）仍按 4 步 `选型 → 数据 → 训练 → 评测` 呈现，与自然顺序 `准备数据 → 选型配置 → 训练监控 → 评测验证 → 导出使用` 不符。
6. **文档口径陈旧（`OQ-07`）**：`src/ftflow/cli/main.py:113,277,1456` 仍写「M0 骨架」「只读 API」，`docs/design/architecture.md`、`docs/spec/prd-v0.2.md` 与 `AGENTS.md §1.1` 存在过时表述；`AGENTS.md` 当前 386 行 / 32,668 字节，距 32 KiB（32,768 字节）预算仅余 100 字节余量。

## 决策

```mermaid
flowchart TB
    subgraph Web["Web 控制面 (web/src/)"]
        UI["HomeView / TopBar / Sidebar / SettingsPanel / DoctorPanel / ProjectManageModal"]
    end
    subgraph API["FastAPI 路由层 (src/ftflow/api/)"]
        RS["routes_settings.py"]
        RD["routes_doctor.py"]
        RL["routes_lifecycle.py"]
        RC["routes_chat.py / routes_projects.py"]
    end
    subgraph Core["领域核心 (src/ftflow/core/)"]
        SET["settings.py (叶模块: settings.json + 0600 secrets.json)"]
        DOC["doctor.py (FixOptions + active_jobs)"]
        LIF["lifecycle.py (trash / restore / purge / clone / clean)"]
        TUT["tutorial.py (importlib.resources raw.jsonl)"]
        SPEC["spec.py (Metadata.display_name)"]
        MOD["models.py (effective_cache_root + pull env/scrub)"]
        DB["jobs.py / chat.py (archived_at + trash_id)"]
        RUN["runner.py (StreamOptions + scrub secrets)"]
    end
    subgraph Outer["执行与远端层"]
        PLN["agent/planner.py (LlmEndpoint, OpenAI + Anthropic)"]
        DIS["runtime/distill.py (teacher + judge auth/proto + scrub)"]
        CNT["adapters/container.py (forward_env 仅传变量名)"]
        REM["deploy/remote.py (doctor_remote_checker)"]
        WRK["supervisor/worker.py (Popen 逐行脱敏 + 子进程 env)"]
    end

    UI --> RS & RD & RL & RC
    RS --> SET
    RD --> DOC
    RD -. "explicit remote_check_fn" .-> REM
    RL --> LIF & TUT
    RC --> PLN & SPEC
    LIF --> DB & SPEC
    DOC --> DB & SET
    MOD --> SET
    PLN --> SET
    DIS --> SET
    RUN --> CNT & SET
    WRK --> SET & RUN
```

*图 1：M1-B 设置中心、环境体检与项目生命周期分层边界（触发：`REQ-ONB-001~005` / `ADR-0025`）。注：`src/ftflow/deploy/remote.py:28` 既有 `from ftflow.agent.service import build_hash` 为存量合法依赖（`scripts/fitness_check.sh` 仅禁止 `core` 反向依赖及 `deploy → supervisor`）。*

### 决策 1：设置中心与 `0600` 本地机密库（`REQ-ONB-003`）

- **叶模块与拆文件持久化（`src/ftflow/core/settings.py`）**：
  - **严格保持叶模块**：`core/settings.py` 仅 import `core/errors.py` 与 `core/paths.py`（及标准库 / Pydantic），绝不反向 import `models.py`、`doctor.py`、`runner.py` 等同层模块，杜绝循环依赖。
  - `<workspace>/state/settings.json`：非敏感偏好，含 `chat_llm`、`distill_teacher`、`eval_judge`（各自 `provider` / `base_url` / `model`）、`hub`（`hf_mirror` / `modelscope_domain`）及 `cache_root`（空表示回退 `<workspace>/cache`）。
  - `<workspace>/state/secrets.json`：敏感凭据（`chat_llm_api_key`、`distill_teacher_api_key`、`eval_judge_api_key`、`hf_token`、`modelscope_token`）。写入必须走原子协议：`tempfile.mkstemp(dir=state_dir)` → 写入 UTF-8 JSON → `flush` + `os.fsync` → `os.chmod(tmp_path, 0o600)` → `os.replace(tmp_path, secrets_path)`，并在读取/校验时确保权限收敛为 `0600`（非 `0600` 时在 `public_settings_view` 输出 `secrets_mode_warning`）。
  - `effective_cache_root(root)` 必须**零副作用**（绝不在未初始化目录建目录）。工作区 `state/` 已列于仓库 `.gitignore`（`/state/`）。
- **读写与三态更新语义**：
  - `GET /api/settings` **绝不返回明文密钥**，仅返回 `has_<field>: bool` 与掩码预览（如 `sk-****abcd`，短于 8 字符仅返回 `****`），同时透出 `effective_cache_root` 与 `secrets_mode_warning`。
  - `PUT /api/settings` 字段语义：① 省略或 `null` → 保持原值不变；② 空字符串 `""` 或显式 `clear_<field>: true` → 清空该项；③ 非空字符串 → 校验后更新（拒绝控制字符、换行与非 `http/https` URL）。
- **热重载、双协议与 `<= 5` 参数收敛（`planner.py`）**：
  - `AppContext`（`src/ftflow/api/common.py:153-162`）新增 `chat_backend_explicit: bool = False`；`create_app`（`src/ftflow/api/app.py:238-243`）新增可选第 5 参数 `chat_backend: planner.ChatBackend | None = None`（严守 `<= 5` 参数）。
  - `routes_chat.py` 每回合通过 `_resolve_chat_backend(ctx)` 解析：当 `ctx.chat_backend_explicit` 为真时返回显式注入的 backend；否则调用 `planner.build_backend_for_workspace(ctx.root)`。
  - `planner.build_backend_for_workspace(root)` 优先读取工作区 `chat_llm` 配置（`provider` + `model` + `base_url` 齐全时启用，密钥经闭包 `secret_getter` 从 `secrets.json` 按需读取，**禁止写入 `os.environ`**）；未配置时回退调用 `planner.build_backend_from_env()`，完整保留既有测试对 `planner.build_backend_from_env` 的 monkeypatch 语义。
  - `src/ftflow/cli/main.py:2766` 的 `_chat_runtime(root)` 同步改为调用 `planner.build_backend_for_workspace(root)`，实现 CLI 与 Web 共享配置。
  - **收口 `LlmChatBackend` 与 `_http_complete`**：新增冻结数据类 `LlmEndpoint(provider, model, base_url=None, api_key_env=None, secret_getter=None)` 与 `LlmBackendConfig(endpoint, timeout_s=LLM_TIMEOUT_S, fallback=None, caller=None)`，将新辅助函数与 `_http_complete(endpoint, prompt, timeout_s)` 控制在 `<= 5` 参数内（旧 `LlmChatBackend.__init__` 位置/关键字调用保持兼容，或由 `from_config(cfg)` 工厂装配）；支持 OpenAI 兼容 `/chat/completions`（`Authorization: Bearer <key>`）与 Anthropic `/v1/messages`（`x-api-key: <key>`、`anthropic-version: 2023-06-01`、顶层 `system` 字段、解析 `content[0].text`）。
- **零密钥泄漏不变量（容器、`runner.py`、`worker.py`、`models.py`）**：
  - **严禁**把 `-e HF_TOKEN=<val>` 或 `-e MODELSCOPE_API_TOKEN=<val>` 拼入 `argv`、`cmd.json`、`jobs.db` 或日志。
  - `ContainerTrainOptions`（`src/ftflow/adapters/container.py:187-194`）新增 `forward_env: tuple[str, ...] = ()` 与 `extra_env: tuple[tuple[str, str], ...] = ()`；密钥变量名仅以 `["-e", "HF_TOKEN"]` / `["-e", "MODELSCOPE_API_TOKEN"]`（**仅变量名**）透传，非敏感镜像变量（如 `HF_ENDPOINT`、`MODELSCOPE_ENDPOINT`）可经 `extra_env` 传入；真实密钥值只注入子进程 `env` 字典。
  - 统一脱敏函数 `settings.scrub_secrets(text, extra_values=())` 擦除已知密钥原文（长度 `>= 4`）及正则模式 `Bearer\s+\S+`、`sk-[A-Za-z0-9_-]{8,}`、`hf_[A-Za-z0-9]{8,}`，覆盖 `runner._stream_to_log`、`runner.write_error_report`、`worker.py`、`models.py:pull`、`distill.py`、`api/common.py:scrub`/`scrub_obj` 与 `POST /api/settings/test`。
  - **`core/runner.py` 细节约束**：
    - `_stream_to_log`（`runner.py:1107-1116` 原为 7 参数）收口为 `StreamOptions(fds=(), append=False, header="", env=None, secrets=())`（总参数数 **5**）。`options.env` 必须**合并到 `os.environ.copy()` 上**（绝不整表替换导致丢失 `PATH`）；`header`、`OSError` `message` 与每一行 `line` 在写入 `log_file.write(...)` 和 `_append_tail(...)` **之前**都必须经 `scrub_secrets` 脱敏。
    - `resume_job`（`runner.py:1401`）同样传入合并了工作区 hub 凭据的 `StreamOptions.env` 与 `StreamOptions.secrets`。
    - `write_error_report`（`runner.py:908`）对非工作区目录必须容错守卫 `workspace_root(project_dir)`（捕获 `FtwError` 时仅用正则脱敏，保护 `tests/test_diagnose.py:171,205` 及调用点 `deploy/dispatch.py:202,400`、`core/sweep.py:259`）。
  - **`supervisor/worker.py` 细节约束**：
    - `service.py:_spawn_worker`（行 266）**不**经 CLI 参数或 `jobs.db` 传递密钥；`worker.py` 在子进程内按需读取工作区 `secrets.json` 构造 `merged_env`。
    - `_run_child`（`worker.py:149-163`）从 `subprocess.run(..., stdout=log)` 改为 `subprocess.Popen(..., stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", pass_fds=_lock_fds(), env=merged_env)`，**逐行经 `scrub_secrets(line, secret_values)` 脱敏后再写入 `log`**（杜绝子进程直写 fd 绕过脱敏）；保持 `_write_diagnosis`（行 166，6 参数）原样不动。
    - 同步脱敏 `job.command`（`worker.py:597`）、`FtwError` 文案（`worker.py:609`）与 `traceback.format_exc()`（`worker.py:612`）。
  - **`core/models.py:pull` 细节约束**：
    - `pull(model_id, source, cache_root, *, root: Path | None = None)`（4 参数）在给出 `root` 时调用 `settings.hub_env_values(root)` 将 hub 密钥/镜像合并进 `os.environ.copy()` 传给 `subprocess.run`；在行 142 构造 `FtwError.hint` 前使用 `settings.scrub_secrets` 脱敏 `completed.stderr`/`stdout`。
- **控制面鉴权 Token 隔离**：
  - `GET /api/health`（`src/ftflow/api/routes_projects.py:151-154`）新增 `"auth_required": ctx.guarded`（既有 `tests/test_api.py:25-30,178-186` 向后兼容）。
  - 移除 `web/src/App.tsx:2044-2049` 顶栏无条件明文 `placeholder="token（可选）"` 输入框；归入「设置中心 → 控制面安全」（`type="password"`），仅在 `auth_required === true` 或接口返回 `401` 时弹出掩码解锁提示。
- **`distill.py` 教师与评委彻底隔离及脱敏**：
  - `VerifyConfig`（`distill.py:192-203`）扩展独立评委字段：`judge_provider: str | None = None`、`judge_api_key_env: str | None = None`、`judge_secret_key: str | None = None`（仅存内存/闭包来源，绝不写日志或报告）。
  - `_post_json`（`distill.py:1127-1145`）新增 `use_teacher_auth: bool = True`，且在注入教师 `Authorization` 前做大小写不敏感守卫：`if use_teacher_auth and ctx.cfg.api_key_env and not any(k.lower() in {"authorization", "x-api-key"} for k in headers):`——彻底阻断教师密钥误发给评委端点。
  - `_judge_trace`（`distill.py:1695-1718`）传 `use_teacher_auth=False` 并按评委自身 `provider` 装配 OpenAI `/chat/completions` 或 Anthropic `/v1/messages`（复用 `_anthropic_payload` / `_anthropic_response`，`distill.py:1224-1255`）与对应认证头。
  - `distill.py:1155,1161,1185` 的超时、网络与 HTTP `>=400` 响应尾错误串必须经 `scrub_secrets` 脱敏。
  - `EXECUTABLE_ENV_WHITELIST`（`distill.py:78-90`）**严格保持原样**，绝不向种子可执行校验脚本透传任何密钥或 Token。
- **缓存根目录统一**：
  - `settings.effective_cache_root(root)` 在 `settings.json` 填写合法 `cache_root` 时返回其展开后的绝对路径，否则回退 `root / WORKSPACE_CACHE_DIR`。
  - `src/ftflow/core/models.py:platform_cache`、`src/ftflow/core/doctor.py:_check_model_cache` 与 `src/ftflow/cli/main.py:2381`（`_cmd_pull`）全部接入 `effective_cache_root(root)`。

### 决策 2：Web 环境体检 API 与 R1/R4/R7 守卫硬化（`REQ-ONB-004`）

- **移除 200 行任务扫描上限**：在 `src/ftflow/core/jobs.py` 新增只读 `active_jobs(root) -> list[Job]`（`WHERE status IN ('running', 'lost') AND archived_at IS NULL`，库不存在直返 `[]`）。`doctor._running_jobs(root)`（`doctor.py:369-377`）在 `jobs.list_jobs is _DEFAULT_LIST_JOBS` 时走 `jobs.active_jobs(root)`；**保留 `doctor.JOBS_SCAN_LIMIT = 200`** 用于兼容测试 monkeypatch 了 `jobs.list_jobs` 时的回退分支。
- **共享远端体检回调**：将 `src/ftflow/cli/main.py:1993-2106` 的 `_doctor_remote_checker` 迁至 `src/ftflow/deploy/remote.py:doctor_remote_checker(root, alias)`（不引入 `supervisor`/`api`）。`cli/main.py:3061` 注册该回调；Web 路由 `routes_doctor.py` **显式传入** `remote_check_fn=remote.doctor_remote_checker`，**不在 `api/app.py:create_app()` 内修改全局 `_REMOTE_CHECKER`**，保护 `tests/test_doctor.py:62,85` 的 `register_remote_checker(None)` 用例。
- **自定义 `cache_root` 修复边界（工作区内 vs 工作区外）**：
  - 工作区内自定义 `cache_root`（`resolved.is_relative_to(root_resolved)`）：纳入 `_check_model_cache` 与 `plan_fixes` 白名单，可经 R4 确认后自动 `mkdir`/`chmod`。
  - 工作区外自定义 `cache_root`（如 `/mnt/nvme/ftflow-cache`）：`_check_model_cache` 只读探测可写性并如实报错/告警，将 `auto_fixable` 设为 `False`，绝不越界 `mkdir`/`chmod`。
- **`FixOptions` 收口参数（`AGENTS.md §4 #2`）**：新增冻结数据类 `FixOptions(yes: bool = False, actor: str = "human", approved_by: str | None = None, target: str = "", remote_check_fn: RemoteChecker | None = None)`，`apply_fixes(root, checks, *, options: FixOptions | None = None)` 收敛至 3 参数（同步更新全仓 4 处调用点：`cli/main.py:2150` 与 `tests/test_doctor.py:113,128,147`）。`approved_by` 缺省回退 `f"{opts.actor}:--yes"`（保持 `tests/test_doctor.py:165` 通过），Web 端传 `approved_by="web:confirmed"`。**修复后复查（`doctor.py:457`）必须透传 `remote_check_fn=opts.remote_check_fn`**：`after = run_checks(root, target=opts.target, remote_check_fn=opts.remote_check_fn)`。
- **HTTP 接口**：
  - `GET /api/doctor?target=<alias>`：严格只读，对 `target` 执行正则白名单校验（`^[A-Za-z0-9._-]{1,64}$`），响应经 `scrub_obj(root, ...)` 压成相对路径。
  - `POST /api/doctor/fix`：强制 `Idempotency-Key`，请求体 `{confirm: bool, target?: str}`。存在 `running`/`lost` 任务 → 退码 17 → HTTP `409`（R1/R7）；`confirm` 为假且有待修项 → 退码 6 → HTTP `409`（R4，`urn:ftflow:error:approval-required`）；执行后追加 `agent/audit/doctor.jsonl`。

### 决策 3：Spec `display_name` 与 Golden Schema 同步（`REQ-ONB-005`）

- 在 `src/ftflow/core/spec.py:32-36` 的 `Metadata` 增加 `display_name: str | None = Field(default=None, max_length=80)`，保持 `apiVersion = "ftflow/v1"`。
- 在 `spec._semantic_errors`（`spec.py:363`）校验：当 `display_name is not None` 时，必须非空白且不含 ASCII 控制字符（`ord(ch) < 0x20 or ord(ch) == 0x7f`），错误 `loc="/metadata/display_name"`。
- 同一提交重新生成 `tests/golden/project_schema.json`（匹配 `tests/test_spec_task_brief.py:139-156` 逐字节对比）。
- **冻结生成物模板**：**不修改** `templates/project/*`，确保 `paths.template_hash()`（`src/ftflow/core/paths.py:40-52`）逐位不变；`{{NAME}}` 保持 slug，因此重命名 `display_name` 产生零代码漂移、零再生成 diff。
- `overview._spec_summary()`（`src/ftflow/core/overview.py:26-42`）与 `api/common.py:project_summary()`（`src/ftflow/api/common.py:353-364`）同步返回 `display_name`，并在同一提交更新 `tests/test_api.py:43` 的精确键集合断言。
- 修复 `api/common.py:project_names()`（行 327-331），显式跳过 `.` 开头的临时/隐藏目录（`not path.parent.name.startswith(".")`）。

### 决策 4：项目生命周期、二阶段回收站与同 Slug 复用隔离（`REQ-ONB-005`）

```mermaid
stateDiagram-v2
    [*] --> Active: "create / tutorial / clone"
    Active --> Active: "rename display_name / clean checkpoints"
    Active --> Trashed: "DELETE /api/projects/{name} (R4 confirm + dual locks + no active jobs)"
    note right of Trashed: "os.replace 至 state/trash/{trash_id}/ + DB 标 archived_at & trash_id"
    Trashed --> Active: "POST /api/trash/{trash_id}/restore (dual locks + 原 slug 空闲)"
    Trashed --> Purged: "DELETE /api/trash/{trash_id} (R4 confirm)"
    note right of Purged: "删除 project 与可移 sidecars；DB 置 trash_id=NULL（留 archived_at）；精准清幂等键"
    Purged --> [*]
    Active --> Active: "同 slug 新建只可见 archived_at IS NULL 的新记录"
```

*图 2：项目二阶段回收站与数据库归档隔离状态机（触发：`REQ-ONB-005` / `ADR-0025`）*

- **SQLite 归档迁移与索引顺序（零枚举破坏）**：
  - `src/ftflow/core/jobs.py`（`JOBS_SCHEMA` 与 `_ensure_columns`）：为 `jobs` 表新增可空列 `archived_at TEXT`、`trash_id TEXT`。`_ensure_columns(connection)` **先于**任何引用 `archived_at` 的索引创建执行。新增 `active_project_jobs(root, project)`（查 `status IN ('queued', 'running', 'lost') AND archived_at IS NULL`，库不存在直返 `[]`）、`active_jobs(root)`、`archive_project_jobs`、`restore_project_jobs`、`mark_project_jobs_purged`、`clear_project_idempotency`。
  - `src/ftflow/core/chat.py`（`CONVERSATIONS_SCHEMA` + **新增 `_ensure_columns(connection)`** + `idx_conversations_project` 索引）：为 `conversations` 表新增可空列 `archived_at TEXT`、`trash_id TEXT`。**必须先执行 `_ensure_columns(connection)` 再创建 `idx_conversations_project` 或任何引用 `archived_at` 的索引**（防止老库原地升级报 `no such column`）。新增 `archive_project_conversations`、`restore_project_conversations`、`mark_project_conversations_purged`。
  - **过滤口径**：`jobs` 的 `list_jobs`、`list_project_jobs`、`get_project_job`、`running_job`、`active_jobs`、`active_project_jobs` 过滤 `AND archived_at IS NULL`（**`jobs.get_job` 保持不过滤**，以便按 id 追溯终态/审计）；`chat` 的 **`get_conversation(root, cid)`**、`list_conversations` 与 `_conversation_by_job` 全部过滤 `AND archived_at IS NULL`。
  - **严格冻结会话契约**：`ConversationState`、`ConversationStage`、`ApprovalKind` 与 `routes_chat.py:_conversation_summary()` 的 7 个键（`id/title/state/stage/project/job_id/updated_at`）**严禁改动**（保护 `tests/test_chat_contract.py` 与 `tests/test_api_chat.py:353-355`）。
- **精准幂等键清理（`jobs.clear_project_idempotency`）**：
  - `idempotency` 表（`jobs.py:76-84`）无 `project` 列，**严禁**使用宽泛 `LIKE '%:{slug}%'`（会误删 `demo-2`）。
  - 精准匹配四类：① `scope == slug`、包含段 `f":{slug}:"`、或以后缀 `f":{slug}"` 结尾（Python/SQL 精确边界匹配，如 `run:demo:train`、`project:create:demo`、`eval:demo`、`plan:create:demo`、`data:search:demo`、`data:import:demo:<uid>`、`playground:start:demo`、`distill:demo`）；② `scope = 'project:create:auto' AND job_id = slug`；③ `scope IN (f"stop:{job_id}", f"heal:{job_id}")`，其中 `job_id` 来自本次 `trash_id` 归档的 `jobs.id` 集合；④ **显式排除**本次删除/purge 请求自身的 `(scope, key)`，保证当前请求幂等重放不中断。
- **重命名防自死锁（`rename_display_name` vs `spec.patch_spec`）**：
  - `spec.patch_spec()`（`src/ftflow/core/spec.py:403`）内部已申请非重入 `edit:<name>` 文件锁（`src/ftflow/core/locks.py:40-49` 的 `fcntl.flock` 在同进程新 fd 上会直接以 errno 35 / 退码 17 失败）。
  - 因此 **`lifecycle.rename_display_name` 严禁在调用 `spec.patch_spec()` 前预先获取 `edit:<slug>` 锁**，加锁职责完全委托给 `spec.patch_spec()`。
- **回收站物理布局、校验与回滚协议**：
  - 位置：`<workspace>/state/trash/<trash_id>/{meta.json,project/,sidecars/}`；`trash_id` 严格校验正则 `^trash-\d{8}-\d{6}-[0-9a-f]{6}$`（拒绝对路径与穿越）。
  - 全操作（`disk_usage`、`trash_project`、`restore_project`、`purge_trash`、`clone_project`、`clean_checkpoints`）在目标与祖先路径上**一律拒绝 symlink**（`not path.is_symlink()`）并校验 `path.resolve().is_relative_to(boundary)`。
  - **双锁 + R1/R6 + R4**：checkpoint 清理、移入回收站、恢复、彻底删除均获取双锁 `(runner.project_lock(name), f"edit:{name}")`；清理与移入回收站校验 `jobs.active_project_jobs(root, name)` 为空（非空退码 17 → HTTP `409`）；清理/移入/purge 校验 `confirm=True`（未确认退码 6 → HTTP `409`）并追加 `agent/audit/<slug>.jsonl`。
  - **部分失败回滚顺序**：
    - `trash_project`：顺序为「写 `meta.json` → 移 `project/` → 逐个移 `sidecars/` → 更新 `registry/projects.yaml` → 归档 `jobs.db` & `chat.db`」；任一步失败按逆序移回 sidecars 与 `project/` 并恢复 `registry` 条目，再删未完成的 `trash_dir`。
    - `restore_project`：获取双锁并校验 `not (root / "projects" / slug).exists()`（已占用退 `409`）→ 移回 `project/` → 移回 `sidecars/` → 恢复 `registry` → 取消归档 `jobs.db` & `chat.db` → 删除 `trash_dir`；任一步失败按逆序搬回 `trash_dir` 并保持 DB `archived_at` 状态不变。
- **Checkpoint 安全清理规则**：
  - 仅扫描 `project_dir.resolve()` 下的真实目录（拒绝 symlink），范围限定 5 类前缀：`artifacts/adapters/exp-*/`、`artifacts/checkpoints/`、`experiments/exp-*/`、`experiments/exp-*/adapter/`、`experiments/sweeps/*/exp-*/`。
  - 仅匹配 `re.fullmatch(r"checkpoint-\d+", entry.name)` 且 `entry.is_dir() and not entry.is_symlink()`；默认 `keep_latest_resumable=True`，直接复用 `runner._latest_checkpoint(project_dir, run_dir)`（`src/ftflow/core/runner.py:1268`）保护可恢复 `failed` 任务的最新断点（R8）；**绝不删除** `artifacts/adapters/exp-NNN/` 根目录或最终 adapter 权重文件。
- **可移 Sidecars 与只增审计边界**：
  - 移入回收站/恢复/彻底删除同步处理：`state/recommend/<slug>.json`、`agent/edits/<slug>/`、`agent/proposals/<slug>/`（与 `agent/proposals.py:58` 及 `agent/apply.py:95` 实际代码路径一致；注 `proposals.py:57` docstring 存在笔误）、`agent/snapshots/<slug>/`、`agent/uploads/<slug>/`、`agent/<slug>/plans/`，以及 `registry/projects.yaml` 中 `<slug>` 条目。
  - **永久只增不删不移动（`AGENTS.md §6.7 #6`）**：`agent/audit/<slug>.jsonl`、`agent/edits/<slug>.jsonl`、`state/signals/<job_id>.jsonl`。
  - purge 删除 `<trash_id>` 目录，把对应 `jobs` / `conversations` 行的 `trash_id` 置 `NULL`（保留 `archived_at` 非空），并按上述精确规则清理过期 `idempotency` 行。
- **工程克隆（Clone）与中文显示名自动 Slug**：
  - 将 `src/ftflow/core/export.py:62` 的 `_excluded(rel)` 公开为 `export.is_excluded(rel)` 供 `clone_project` 复用，排除数据集、产物、实验、报告、蒸馏缓存/轨迹与 `.git`；先克隆至临时目录 `.tmp-<new>-<pid>`，重写 `metadata.name`/`display_name`、`git init` + 首提 + `edits.baseline_init` 成功后原子 `os.replace` 为正式目录（失败清理临时目录）。
  - `derive_slug(display_name, existing)`：提取小写 ASCII 字母/数字/连字符；若中文等输入无可用 ASCII 字符，确定性回退 `f"proj-{hashlib.sha256(display_name.encode('utf-8')).hexdigest()[:8]}"`；遇冲突追加 `-2`/`-3` 后缀，截断保证严格匹配 `^[a-z][a-z0-9-]{1,38}$`。
  - `POST /api/projects`（`src/ftflow/api/routes_projects.py:59-67,187-243`）：`CreateProjectRequest.name: str | None = None`（要求 `name` 与 `display_name` 至少填其一）；自动派生 slug 时幂等 scope 使用稳定键 `"project:create:auto"`（**禁止**把带碰撞后缀的最终 slug 当作 scope），响应 `"cli"` 字段使用**解析后的真实 `slug`**（绝不输出 `ftflow new None`）。

### 决策 5：内置一键教程示例数据（`REQ-ONB-001`）

- 将 `examples/tutorial/raw.jsonl`（20 行、4,520 字节、SHA-256 `468a83ea16b7f70970f19fb6bb14eaec8d1c5f48514357700e92b8afc107fe61`）逐字节复制到 `src/ftflow/core/assets/tutorial/raw.jsonl`（**不放 `templates/project/`**，避免污染 `paths.template_hash()`；`pyproject.toml:32-33` 使用 hatchling `packages = ["src/ftflow"]`，自动随包分发）。
- 新增单测断言 `src/ftflow/core/assets/tutorial/raw.jsonl` 与 `examples/tutorial/raw.jsonl` 字节完全相等。
- `src/ftflow/core/importer.py:882-888` 的 `run_import(project_dir, source, fmt=None, *, mapping=None, origin: str | None = None)` 增加可选参数 `origin`（总参数数 **5**）：传值时写入 `entry["origin"] = origin` 且 `report["source"] = origin`；**同时更新 `_duplicate_report(source, known, *, origin: str | None = None)`（`importer.py:835`）**，确保重复导入路径也不泄露临时文件或 `site-packages` 路径。
- `src/ftflow/core/tutorial.py:create_tutorial_project(root)` 自动分配空闲 slug（`tutorial-cs`、`tutorial-cs-2`…）、以 `auto_method=True` 与中文显示名 `客服问答示例` 建项目、通过 `importlib.resources` 读取示例数据落临时文件并调 `run_import(..., origin="builtin://tutorial/raw.jsonl")`、生成初始 `profile.json`；任一步骤失败则清理本次创建的 `projects/<slug>/` **以及 `agent/edits/<slug>/`**（均校验 `is_relative_to(root.resolve())` 且非 symlink）。

### 决策 6：前端双主题、离线字体、内联 SVG 图标、模块化与回归保护（`REQ-ONB-001`, `REQ-ONB-002`）

- **规范覆盖留痕（`AGENTS.md §0.2 #1`）**：依据 `docs/spec/prd-v1.0.md` 的 `REQ-ONB-002` 与 `NFR-01`，本 ADR 明确覆盖 `docs/design-system/ftflow-console/MASTER.md` 中「深色默认（`#0F172A`）」与「Google Fonts 外链（IBM Plex Sans + JetBrains Mono）」两条规则，改为 **Light 亮色默认 + 亮/暗双主题可切换 + 纯本地系统字体栈**（断网无外链阻塞 `< 2s` 首屏渲染）。
- **零新增 npm 依赖**：`web/package.json` 与 `web/pnpm-lock.yaml` 保持零变更。
- **主题与样式修复**：
  - 移除 `web/index.html:10-15` 全部 Google Fonts `<link>` 标签；在 `<head>` 放入极简同步内联脚本读取 `localStorage["ftflow.theme"]`（缺省 `"light"`）设置 `document.documentElement.dataset.theme` 防闪屏（FOUC-free）。
  - `web/src/styles.css` **将 `:root` 的 `color-scheme` 显式改为 `light`**（默认值与 `[data-theme="light"]` 一致，WCAG 文本对比度 `>= 4.5:1`，压深 `--accent`、`--ok`、`--bad`、`--warn`、`--muted`），在 `[data-theme="dark"]` 覆写 `color-scheme: dark` 与暗色令牌；将 `:root` 之外的全部 9 处硬编码 `rgba(...)`（6 处暗色底/阴影行 667、1314、1326、1365、1558、1618 及 3 处浅色 tint 行 403、879、1657）替换为语义化 CSS 令牌。
  - 修复 `.topbar`（行 78）添加 `flex-wrap: wrap`；修复 `.layout`（行 194-198，当前行 197 硬编码 `min-height: calc(100vh - 45px)`）为自适应高度；移除行 331 多余重复的 `.badge.ok { margin-left: 8px; }`（主定义在行 253）。
- **内联图标与零依赖 helpers**：
  - 新建 `web/src/components/Icons.tsx` 提供 crisp 24×24 内联 SVG 图标（零外部图标库）。
  - 新建严格零 import 的 `web/src/lib/m1b_helpers.ts`（Node 22 原生 TS 擦除模式可直接加载，禁 `import`/非可擦除语法/无扩展名相对导入）；保持 `web/src/lib/api.ts:errorText()`（行 44-50）逐字不变（保护 `web/scripts/check_error_text.mjs`）。
- **三段式友好错误横幅**：`parseFriendlyError(error)` 将常见退出码/网络错误译为「发生了什么 / 下一步建议 / 可折叠技术详情（原文调用 `errorText()`）」。
- **`App.tsx` 模块化与自然 5 步流**：
  - 从 `App.tsx`（2,146 行）拆出 `HomeView`、`TopBar`、`Sidebar`、`SettingsPanel`、`DoctorPanel`、`ProjectManageModal` 与 `Icons`。
  - 简洁模式主线改为自然 5 步：`准备数据 → 选型配置 → 训练监控 → 评测验证 → 导出使用`；同步更新 `App.tsx:741,783,1726,1740,1751,1789,1831` 与 `web/src/components/DataReports.tsx:148` 中过时的 4 步编号文案。
- **`check_m1a_fixes.mjs` 保护与 `check_m1b_onboarding.mjs` 检查规则**：严禁破坏 `web/scripts/check_m1a_fixes.mjs` 断言的全部切片锚点与文本（`RecommendCard.tsx`、`PlaygroundPanel.tsx`、`EditConfirmCard.tsx`、`NewProjectModal.tsx`、`ChatView.tsx`）。Task 6 的 `web/scripts/check_m1b_onboarding.mjs` 校验暗色硬编码 `rgba(` 时须**先剥离 CSS 注释并排除 `:root`、`[data-theme="light"]`、`[data-theme="dark"]` 块**；同时**递归扫描整个 `web/src/` 目录**确保无 `placeholder="token（可选）"`。

### 决策 7：`OQ-07` 陈旧文档与 CLI help 清理

- 更新 `src/ftflow/cli/main.py` 行 113（「M0 骨架」）、行 277（「只读 API」）、行 1456（「只读 API」），使 CLI 输出与当前控制面读写能力一致。
- 更新 `docs/design/architecture.md`（基线状态与 M1-B 能力索引）与 `docs/spec/prd-v0.2.md`（标注已被 `prd-v1.0.md` 接棒的指针说明）。
- 更新 `AGENTS.md §1.1`（测试数、基线日期、M1-B 事实）：**硬预算门禁 `<= 400` 行且 `< 32,768` 字节**（当前 386 行 / 32,668 字节，仅余 100 字节余量）。具体压缩策略：精简 §1.1 行 63「远端派发」中已落入 `docs/guide/remote-real-data-run.md` 的冗长实现括号与 commit hash 赘述、精简行 52 与行 64 的重复说明文字（保留核心实测事实与 `§0.3` 留痕口径），腾出 `>= 300` 字节余量后再写入 M1-B 事实，并确认模糊词扫描零命中。

## 被否方案

- **把密钥写入 `os.environ` 或 `podman run -e HF_TOKEN=<val>`**：环境变量会被所有子进程继承，`argv` 会落盘 `jobs.db`、`cmd.json` 与错误日志，违反 `AGENTS.md §2.1 #1` 与 `REQ-ONB-003`。
- **`worker.py:_run_child` 继续直传 `stdout=log` 文件描述符**：子进程直写 fd 会完全绕过 Python 层密钥脱敏，必须改为 `PIPE` 逐行脱敏。
- **`lifecycle.rename_display_name` 预持 `edit:<slug>` 锁后调用 `spec.patch_spec()`**：`locks.py:40-49` 的非重入 `flock` 会同进程自死锁（errno 35 / 退码 17）。
- **用 `LIKE '%:{slug}%'` 清理 `idempotency` 表**：会误删 `demo-2` 等前缀重叠工程的幂等键，必须做精确边界匹配与已归档 `job_id` 关联。
- **把示例数据放入 `templates/project/`**：`paths.template_hash()` 会对整个 `templates/project/` 求哈希，导致所有存量工程出现假模板漂移。
- **在 `create_app()` 内全局调用 `doctor.register_remote_checker()`**：会污染进程内全局注册表并破坏 `tests/test_doctor.py` 中对未注册态的断言；Web 端应显式传递 `remote_check_fn`。
- **引入 `lucide-react` / Tailwind / 外部 Google Fonts**：违反零新增 npm 依赖约束与 `NFR-01` 离线首屏 `< 2s` 要求。
- **彻底删除时顺带 `DELETE FROM jobs` / 删除 `agent/audit/<slug>.jsonl`**：破坏审计只增不删底线（`AGENTS.md §6.7 #6`），且会丢失历史排障证据。
- **把回收站建在 `projects/.trash/`**：若任意代码遍历 `projects/*` 漏过滤点目录就会误暴露回收站项目，放在 `state/trash/<trash_id>/` 与 `projects/` 物理隔离且同盘原子 `os.replace`。
- **为 `doctor.apply_fixes` 或 `runner._stream_to_log` 继续追加裸参数**：突破 `AGENTS.md §4 #2` 的 `<= 5` 参数约束，故改用冻结选项 dataclass 收口。

## 后果与回滚

- **正面后果**：Web 与 CLI 共享无明文泄漏的设置/机密库与环境体检能力，新手可通过双起点首页、中文显示名与一键示例零 CLI 起步，项目支持安全的重命名、克隆、清理与二阶段回收站，前端实现亮色默认、双主题与断网无阻塞渲染。
- **兼容性影响**：
  - `tests/golden/project_schema.json` 因新增 `Metadata.display_name` 更新（向后兼容旧 YAML，字段可选）。
  - `templates/project/*` 零改动，`paths.template_hash()` 不变。
  - `pyproject.toml`、`uv.lock`、`web/package.json`、`web/pnpm-lock.yaml` 零变更。
  - `jobs.db` 与 `chat.db` 均通过 `_ensure_columns`（先于索引创建）原地增量加列（可空），老库免重建升级；`Conversation` / `_conversation_summary` 对外契约键集不变。
  - `GET /api/projects` 条目新增 `display_name`（同步改 `tests/test_api.py:43`）；`GET /api/health` 新增 `auth_required`（既有断言兼容）。
  - `doctor.apply_fixes`、`runner._stream_to_log` 与 `workspace.new_project` 收口选项 dataclass，全仓调用点同提交更新。
  - `core/settings.py` 严格保持叶模块，零循环依赖。
- **风险与约束**：
  - `AGENTS.md` 当前字节余量仅 100 字节，Task 7 须先按决策 7 压缩 §1.1 赘述并实测 `wc -lc AGENTS.md` 确认 `<= 400` 行且 `< 32,768` 字节。
  - 回收站恢复（restore）遇同 slug 已被新项目占用时必须 fail-closed 返回 HTTP `409`，不覆盖新项目。
- **回滚**：7 个独立任务按提交拆分，单任务回归可执行 `git revert <commit>`；数据库新增列均为可空，旧代码读新库不会崩溃（忽略多余列）。

## 验收判据（GWT）

1. **`REQ-ONB-001`**：Given 空工作区首次打开 Web，When 访问首页，Then 呈现「我有数据」「我只有想法」双起点卡片与「一键试用示例数据」按钮；When 点击一键试用示例，Then 创建中文显示名为 `客服问答示例` 的 `tutorial-cs` 项目，导入 `builtin://tutorial/raw.jsonl`（与 `examples/tutorial/raw.jsonl` 字节一致，含重复导入报告也不泄露临时/site-packages 路径）并产出 `profile.json`；失败时自动清理 `projects/<slug>/` 与 `agent/edits/<slug>/`；进入项目后步骤顺序为 `准备数据 → 选型配置 → 训练监控 → 评测验证 → 导出使用`。
2. **`REQ-ONB-002`**：Given 断网或屏蔽 Google Fonts，When 打开 Web 并切换亮/暗主题与简洁/开发者模式，Then `:root` 默认亮色渲染无外部字体请求、无 FOUC、文本对比度 `>= 4.5:1`，`App.tsx` 完成组件化拆分，全部 `check_*.mjs`（含 `check_m1a_fixes.mjs` 与 `check_m1b_onboarding.mjs`）退出码 0。
3. **`REQ-ONB-003`**：Given 无 LLM 环境变量启动 `ftflow web`，When 在设置中心保存 OpenAI 或 Anthropic 协议密钥及镜像/缓存目录，Then `state/secrets.json` 权限为 `0600`、`GET /api/settings` 不回显明文、`PUT /api/settings` 保存后对话下一回合立即热重载生效；启动本地/容器任务及 `resume_job` / `models.pull` 后 `jobs.db`、`cmd.json`、`error.json` 与日志均搜不到明文密钥（容器仅含 `-e HF_TOKEN` 等变量名，`worker._run_child` 经 `PIPE` 逐行脱敏）；顶栏及 `web/src/` 全目录无常驻明文 token 输入框，`GET /api/health` 含 `auth_required`；`distill.py` 教师与评委认证与协议各自独立隔离且错误串脱敏，`EXECUTABLE_ENV_WHITELIST` 未扩增。
4. **`REQ-ONB-004`**：Given 缺缓存目录的工作区，When 调 `GET /api/doctor` 与 `POST /api/doctor/fix`，Then 读接口零副作用且无本机绝对路径；无 `confirm` 退 `409`（码 6），存在第 201+ 条 `running`/`lost` 任务时同样退 `409`（码 17），确认后修复并写 `agent/audit/doctor.jsonl`（`approved_by="web:confirmed"`），`after` 复查透传 `remote_check_fn`；工作区内自定义 `cache_root` 可自动修复，外部 `cache_root` 不可自动修复（`auto_fixable=False`）。
5. **`REQ-ONB-005`**：Given 含中文显示名的闲置项目与有活跃任务的项目，When 执行重命名、克隆、checkpoint 清理与删除，Then 显示名变更无自死锁且零模板漂移；纯中文无 ASCII 显示名可确定性派生 `proj-<sha256[:8]>` 合法 slug；克隆复用 `export.is_excluded`、先落临时目录再原子改名并执行 `git init` 与 `baseline_init`；清理仅删真实非 symlink `checkpoint-<digits>` 并复用 `runner._latest_checkpoint` 保护可恢复 `failed` 最新断点；活跃项目禁止删除/清理（退 `409`/码 17）；闲置项目移入 `state/trash/<trash_id>/` 后可恢复或彻底删除（任一步失败按逆序回滚）；彻底删除后 `agent/audit/<slug>.jsonl`、`agent/edits/<slug>.jsonl`、`state/signals/<job_id>.jsonl` 仍完整留存，精准清理幂等键不误伤 `demo-2`，同 slug 新建项目查不到旧任务与旧会话。
6. **`OQ-07`**：Given 完成 Task 7 清理，When 检查 `ftflow --help`、`ftflow web --help`、`docs/design/architecture.md`、`docs/spec/prd-v0.2.md` 与 `AGENTS.md`，Then 不再残留「M0 骨架」「只读 API」过期口径，且 `AGENTS.md` `<= 400` 行、`< 32,768` 字节、模糊词扫描零命中。
