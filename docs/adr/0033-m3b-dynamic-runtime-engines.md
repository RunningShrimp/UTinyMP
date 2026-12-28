REQ: REQ-CLOUD-002

# ADR-0033 M3-B 双容器引擎抽象、动态 CUDA 选型与无嵌套容器托管隔离 venv 执行方案

- 状态：Accepted (M3-B)（2026-12-27）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/adapters/container.py`、`docker/ftflow-train-gpu.Dockerfile`、`src/ftflow/core/runtime_plan.py`（新建）、`src/ftflow/core/runner.py`、`src/ftflow/core/doctor.py`、`src/ftflow/supervisor/{service,worker}.py`、`src/ftflow/deploy/{remote,dispatch,orchestrate}.py`、`src/ftflow/agent/{tools,planner}.py`、`src/ftflow/api/{routes_targets,app}.py`、`src/ftflow/cli/main.py`（仅 `_chat_runtime` 注册 `EXEC_RUNTIME_PLAN` 回调）、`tests/{test_container,test_container_digest,test_runtime_plan,test_runtime_mode,test_doctor,test_supervisor_lifecycle,test_remote,test_dispatch,test_orchestrate,test_api_targets,test_agent_tools_chat}.py`（`test_runtime_plan.py` 新建）、`web/src/lib/{m3b_helpers,api}.ts`（`m3b_helpers.ts` 新建）、`web/src/components/TargetsPanel.tsx`、`web/src/styles.css`、`web/scripts/check_m3b_runtime.mjs`（新建）
- 冻结文件（相对 `0e1534d` 零改动）：`AGENTS.md`（`388 行 / 32,559 字节`，距 32 KiB 上限仅余 209 字节）、`pyproject.toml`、`uv.lock`（35 包）、`web/package.json`、`web/pnpm-lock.yaml`、`src/ftflow/core/spec.py`、`tests/golden/project_schema.json`、`templates/`（G1–G6 契约不变）、`src/ftflow/agent/service.py`（M3-A 冻结，见风险 #4）、`src/ftflow/core/{chat,vram,locks,jobs,logs,errors,workspace,selector,models,model_pull,model_export,llama_cpp,importer,data_workbench,settings,paths}.py`、`src/ftflow/api/{common,routes_chat,routes_data,routes_models,routes_export,routes_playground,routes_distill,routes_code,routes_settings,routes_lifecycle}.py`、`web/src/lib/{chat,m1a_helpers,m1b_helpers,m1c_helpers,m1d_helpers,m1e_helpers,m2a_helpers,m2b_helpers,m2c_helpers,m3a_helpers}.ts`、`web/src/components/{ChatView,ChatDataUploadCard,ChatActionCards,DataLabPanel,SynthDataWizard,PublicDatasetPanel,DataReports,ModelConfigPanel,ModelCatalogModal,ModelPullCard,PlaygroundPanel,ExportDeployPanel,DevExportCard,HomeView,LogsPanel,DoctorPanel,SettingsPanel,TopBar}.tsx`
- 相关：`docs/spec/prd-v1.0.md §6.8`（行 187：`REQ-CLOUD-002`）、`§12.1`（行 325）、`§12.2`（行 366）、`§13`（行 381：`OQ-08`、`OQ-09` 已归档）；`AGENTS.md` §0.1–§0.3、§1.1、§2.1–§2.6（R1/R3/R6/R11）、§3.1–§3.3、§3.6（G1–G6）、§4 #2–#5/#8/#11、§5.1–§5.2、§6.0；ADR-0002（CDI）、ADR-0012（GPU 映射）、ADR-0021（统一退出码）、ADR-0032（M3-A 云卡向导与遥测）

## 背景

核对 `0e1534d` 实测代码后，`REQ-CLOUD-002` 仍存在以下 6 类结构性断点：

1. **容器执行面硬编码 Podman 与 CDI**：
   - `src/ftflow/core/spec.py:169` 的 `RuntimeSpec.engine` 已预留 `Literal["podman", "docker"] = "podman"`，但 `src/ftflow/adapters/container.py:33-41` 仅实现 `podman()`，且 `image_exists`（`:44-51`）、`build_image`（`:69-80`）、`image_digest`（`:83-94`）、`gpu_args`（`:97-115`）、`run_args`（`:153-167`）、`build_command`（`:170-179`）、`train_command`（`:224-265`）全部写死 `podman` 子命令、`--userns=keep-id` 与 CDI `--device nvidia.com/gpu=...`。
   - `src/ftflow/adapters/container.py:69-80` 不支持传 `--build-arg`。
2. **GPU Dockerfile 写死单一 CUDA 13 与强制源码编译 `flash-attn`**：
   - `docker/ftflow-train-gpu.Dockerfile:8` 写死 `torch==2.15.0`（PyPI 默认 CUDA 13 用户态库），无法按目标机驱动最高 CUDA 版本切换到 `cu124` / `cu121` / `cu118` 索引。
   - `docker/ftflow-train-gpu.Dockerfile:19-20` 无条件执行 `pip install --no-cache-dir --no-build-isolation flash-attn==2.8.3`；`python:3.12-slim`（`:3`）缺 `nvcc`/`g++`/`ninja`，在无预编译 wheel 时直接构建失败。
3. **缺少目标环境探测与动态运行决策器**：
   - 仓库内尚无结构化 `TargetEnvironment`、`CudaWheelSpec`、`ExecutionPlan` 模型与 `decide_execution_plan` 函数；`src/ftflow/deploy/remote.py:121-129` 的 `PROBE_SCRIPT` 仅检查 `command -v podman/docker`，无法区分「CLI 在但 daemon 不可用」「处于无嵌套 Docker 的云卡容器实例（`/.dockerenv` 或 `/run/.containerenv`）」「已存在 `~/.ftflow/venv/bin/python`」与「驱动最高 CUDA 版本/算力」。
4. **控制面与守护进程假定 Podman**：
   - `src/ftflow/core/runner.py:92-112, 161-181` 的 `RuntimeSettings` 未读取 `project.runtime.engine`；`describe_build`（`:231-246`）、`describe_train`（`:279-294`）、`running_container_ids`（`:426-449`）直调 `container.podman()`。
   - `src/ftflow/supervisor/service.py:282-287` 的 `name_container` 仅匹配 `"podman"`，`_run_podman_stop`（`:497-516`）与 `_stop_container_gracefully`（`:519-548`）写死 `podman stop --timeout`（Docker 参数为 `--time`）。
   - `src/ftflow/supervisor/worker.py:71-101` 的 `_argv` 兜底分支未透传 `engine`。
   - `src/ftflow/core/doctor.py:203-222` 仍把 Docker 描述为「平台默认容器运行时为 podman」，未呈现驱动/CUDA 适配结论。
5. **远端构建、探卡、派发与预检硬编码 Podman 且无托管隔离 venv 分支**：
   - `src/ftflow/deploy/remote.py:2012-2214` 的 `remote_image_digest`、`build_remote_image`、`ensure_remote_image`、`_gpu_probe`、`gpu_plan`、`container_train_argv` 全部写死 `podman`，且不支持 `build_args` 与 Docker `--gpus` / `--user`。
   - `src/ftflow/deploy/dispatch.py:100-118, 370-436` 与 `src/ftflow/deploy/orchestrate.py:195-234` 只按静态 `settings.mode` 分支：面对 AutoDL/RunPod 等无嵌套 Docker 容器实例，无法切换至 `managed_venv` 并自动跳过 `IMAGE_DIGEST` 镜像校验或准备 `~/.ftflow/venv`。
6. **API、Agent 与 Web 缺少运行方案只读投影**：
   - `src/ftflow/api/routes_targets.py` 无 `GET /api/targets/{alias}/runtime-plan` 与 `GET /api/runtime/plan`；`src/ftflow/agent/tools.py` 无只读工具 `runtime.plan`；`web/src/components/TargetsPanel.tsx:905-969, 1160-1192` 未展示动态运行方案（执行模式、引擎、CUDA wheel 标签、是否首次引导隔离 venv 与决策原因）。

## 决策

```mermaid
sequenceDiagram
    participant U as "用户 / TargetsPanel / Agent"
    participant API as "FastAPI routes_targets"
    participant RP as "core.runtime_plan"
    participant RM as "deploy.remote"
    participant DP as "deploy.dispatch / orchestrate"
    participant H as "本地或远端目标机"

    U->>API: "GET /api/targets/{alias}/runtime-plan (或 /api/runtime/plan)"
    API->>RM: "probe_environment(root, alias) (单次 SSH 往返)"
    RM->>H: "ENV_PROBE_SCRIPT (OS/CUDA/daemon info/container markers/venv/disk)"
    H-->>RM: "管道分隔环境字段"
    RM-->>API: "TargetEnvironment"
    API->>RP: "decide_execution_plan(env, options)"
    RP-->>API: "ExecutionPlan (container / managed_venv / host)"
    API-->>U: "200 scrub_obj({environment, plan})"

    U->>DP: "preflight_deploy / dispatch_train"
    DP->>RM: "probe_environment(root, alias)"
    DP->>RP: "decide_execution_plan(env, options)"
    alt "plan.mode == container (docker / podman)"
        DP->>RM: "ensure_remote_image(target, img, digest, engine, build_args)"
        DP->>RM: "gpu_plan(target, img, gpu, engine)"
        DP->>RM: "container_train_argv(..., engine)"
    else "plan.mode == managed_venv"
        DP->>RM: "ensure_remote_managed_venv(target, plan) (仅 needs_venv_bootstrap=True)"
        DP->>DP: "使用 plan.python_executable + PATH_PREFIX 起 train/train.py"
    else "plan.mode == host"
        DP->>DP: "沿用宿主 Python + train/train.py"
    end
```

*图 1：环境探测（`probe_environment`）、`core.runtime_plan` 确定性选型、只读 API/Agent 投影与 `dispatch_train` / `orchestrate` 双引擎及托管隔离 venv 分支时序（触发：`REQ-CLOUD-002` / `ADR-0033` / `AGENTS.md §2.6 R3`）。*

```mermaid
flowchart TD
    S["输入: TargetEnvironment + PlanOptions"] --> C1{"accelerator == cuda 且 cuda_max_version < 11.8?"}
    C1 -- "是" --> F1["fail-closed: FtwError(EXIT_PREFLIGHT=10)"]
    C1 -- "否" --> C2{"requested_mode == host?"}
    C2 -- "是" --> H1["ExecutionPlan(mode=host)"]
    C2 -- "否" --> C3{"preferred 引擎 daemon 可用?"}
    C3 -- "是" --> D1["ExecutionPlan(mode=container, engine=preferred, fallback_used=false)"]
    C3 -- "否" --> C4{"备选引擎 (docker/podman) daemon 可用?"}
    C4 -- "是" --> D2["ExecutionPlan(mode=container, engine=other, fallback_used=true)"]
    C4 -- "否" --> C5{"requested_mode == container (显式锁定)?"}
    C5 -- "是" --> F2["fail-closed: FtwError(EXIT_NO_RUNTIME=16)"]
    C5 -- "否" --> C6{"os == Darwin 或 accelerator == mps?"}
    C6 -- "是" --> H2["ExecutionPlan(mode=host, fallback_used=true)"]
    C6 -- "否" --> C7{"in_container_instance 或 Linux 无可用容器 daemon"}
    C7 -- "managed_venv_exists == true" --> V1["ExecutionPlan(mode=managed_venv, needs_venv_bootstrap=false)"]
    C7 -- "managed_venv_exists == false" --> V2["ExecutionPlan(mode=managed_venv, needs_venv_bootstrap=true)"]
    D1 --> W["附带 select_cuda_wheel() 产出的 CudaWheelSpec 与 build_args"]
    D2 --> W
    V1 --> W2["若 accelerator == cuda 则附带 CudaWheelSpec"]
    V2 --> W2
```

*图 2：`decide_execution_plan` 全分支决策树：优先使用可用的容器引擎（支持 Podman/Docker 双向回退），显式 `mode="container"` 无 daemon 与 CUDA `< 11.8` 均 fail-closed，无嵌套 Docker 云卡实例转 `managed_venv`（复用或引导），macOS/MPS 转 `host`（触发：`REQ-CLOUD-002` / `ADR-0033` / `OQ-08`、`OQ-09`）。*

### D1：双容器引擎抽象与参数化 GPU Dockerfile（`container.py` + `ftflow-train-gpu.Dockerfile`）

- **类型与引擎探测（`src/ftflow/adapters/container.py`）**：
  - 定义 `ContainerEngine = Literal["podman", "docker"]`、`ENGINE_ORDER: tuple[ContainerEngine, ...] = ("podman", "docker")`。
  - 保留 `podman() -> str` 签名与退出码 `EXIT_NO_RUNTIME = 16`（向后兼容既有测试 monkeypatch）。
  - 新增 `docker() -> str`（调用 `shutil.which("docker")`，缺失抛 `FtwError(..., code=EXIT_NO_RUNTIME)`）。
  - 新增 `detect_engine(preferred: ContainerEngine | None = None) -> ContainerEngine`：
    - **兼容锁保障**：候选顺序以 `preferred` 为首（`None` 时默认 `("podman", "docker")`）；检测 `"podman"` 时**必须先调用 `podman()` 并捕获 `FtwError`**，而非绕过直调 `shutil.which("podman")`。如此在仅装 Docker 的 VM 上，`tests/test_runtime_mode.py:48, 73, 90, 142, 180` 与 `tests/test_settings.py:360, 734, 818` 通过 `monkeypatch.setattr(container, "podman", ...)` 仍命中 `"podman"`，而真实无 Podman 时自动回退到 `"docker"`。
  - 新增 `runtime_binary(engine: ContainerEngine | None = None) -> str`：未显式传入 `engine` 时先调用 `detect_engine()`，再分别调用 `podman()` 或 `docker()`。
- **引擎感知 CLI 标志矩阵**：
  - 公共：`build_command(..., engine=None)`、`train_command(..., engine=None)`、`image_exists(image=IMAGE, *, engine=None)`、`image_digest(image=IMAGE, *, engine=None)`、`build_image(image=IMAGE, *, engine=None, build_args=None)`、`stop_args(engine, name, grace_s)`。
  - **Podman**：`--userns=keep-id`；GPU 参数 `--device nvidia.com/gpu=<all|id>`（可选 `--cdi-spec-dir`）；`podman image exists <image>`；`podman image inspect --format "{{.Digest}}" <image>`；`podman stop --timeout <grace_s> <name>`。
  - **Docker**：`--user <uid>:<gid>`（仅 `hasattr(os, "getuid") and hasattr(os, "getgid")` 时附加，保持 Windows/M4 安全），且**置于 `--rm` 之后**（确保 `tests/test_container.py:24` `argv[1:3] == ["run", "--rm"]` 在仅装 Docker 的 VM 上通过）；GPU 参数 `--gpus all` 或 `--gpus device=<ids>`；`docker image inspect <image>` 退出码 `0` 判定存在；`docker image inspect --format "{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}" <image>` 取 digest（回退 `.Id`），并将裸 `sha256:...` 与 `repo@sha256:...` 规范化输出（提取 `@` 之后摘要或保留 `sha256:...`）；`docker stop --time <grace_s> <name>`。
  - **`image_exists` 与 `image_digest` 向后兼容**：`cli/main.py:2257-2258` 继续调用 `container.build_image()` 与 `container.image_digest(image)`（零改动），兼容 `tests/test_container_digest.py:95, 108, 122` 的零参/单参 lambda 桩。
- **`build_args` 严格白名单校验**：
  - `ALLOWED_BUILD_ARGS = frozenset({"TORCH_VERSION", "TORCH_INDEX_URL", "INSTALL_FLASH_ATTN"})`。
  - `ALLOWED_TORCH_INDEX_URLS` 仅放行 `""` 与 `https://download.pytorch.org/whl/{cu118,cu121,cu124,cu130}`。
  - `TORCH_VERSION` 须匹配 `^[0-9]+\.[0-9]+(?:\.[0-9]+)?(?:\+[a-z0-9]+)?$`；`INSTALL_FLASH_ATTN` 仅放行 `"0"` / `"1"`；所有键值禁止控制字符（`< 0x20` 或 `0x7F`）与 shell 元字符；违规抛 `FtwError(..., code=EXIT_CONFIG)`。
- **参数化 `docker/ftflow-train-gpu.Dockerfile`**：
  - 声明 `ARG TORCH_VERSION=2.15.0`、`ARG TORCH_INDEX_URL=""`、`ARG INSTALL_FLASH_ATTN=0`。
  - 仅当 `TORCH_INDEX_URL` 非空时拼接 `--index-url "$TORCH_INDEX_URL"` 安装 `torch==${TORCH_VERSION} torchvision torchaudio torchdata`。
  - 保留 `llamafactory==0.9.5 modelscope==1.40.2` 与 `bitsandbytes==0.51.0 liger-kernel==0.8.6`。
  - 仅当 `INSTALL_FLASH_ATTN=1` 时执行 `pip install --no-cache-dir --no-build-isolation --only-binary=flash-attn flash-attn==2.8.3`；默认 `0`（PyTorch 原生 `sdpa`），避免 `python:3.12-slim` 缺 `nvcc` 导致镜像构建失败。

### D2：纯领域动态运行选型器（`src/ftflow/core/runtime_plan.py`）

- **分层纯净性（`scripts/fitness_check.sh`）**：
  - 仅依赖 Python 标准库、`pydantic`、`ftflow.core.errors` 与 `ftflow.core.hardware`。
  - **零** `ftflow.{api,supervisor,runtime,agent,deploy,cli}` 与 `fastapi`/`sqlalchemy` 反向 import。
  - **零**引擎名字面量（字段统一命名 `engine_cli_present`，全文不出现双引号引擎名）。
- **核心模型（Pydantic v2 `Strict`）**：
  - `TargetEnvironment`：`os_name`、`arch`、`driver_version`、`cuda_max_version`、`gpu_name`、`gpu_count`、`compute_capability`、`podman_available`、`podman_working`、`docker_available`、`docker_working`、`in_container_instance`、`python_executable`、`python_version`、`torch_version`、`torch_cuda_version`、`engine_cli_present`、`managed_venv_exists`、`managed_venv_python`、`disk_free_gb`、`source: Literal["local", "remote"]`。
  - `CudaWheelSpec`：`cuda_tag`、`torch_version`、`torch_index_url`、`install_flash_attn: bool`、`attention_backend: Literal["sdpa", "flash_attn"]`。
  - `ExecutionPlan`：`mode: Literal["container", "managed_venv", "host"]`、`engine: Literal["podman", "docker"] | None`、`image: str | None`、`build_args: dict[str, str]`、`cuda_wheel: CudaWheelSpec | None`、`python_executable: str | None`、`needs_venv_bootstrap: bool`、`fallback_used: bool`、`reasons: list[str]`。
  - `@dataclass(frozen=True) class PlanOptions`（保持 `decide_execution_plan` 参数 `<= 5`）：`requested_mode: Literal["auto", "container", "host"] = "auto"`、`preferred_engine: Literal["podman", "docker"] = "podman"`、`image: str | None = None`、`gpu: str = "all"`、`allow_flash_attn: bool = False`。
- **CUDA Wheel 确定性映射（`select_cuda_wheel`）**：
  - 将 `cuda_max_version` 解析为 `(major, minor)`；缺失或 `accelerator != "cuda"` 返回 `None`。
  - `>= (13, 0)` → `CudaWheelSpec(cuda_tag="cu130", torch_version="2.15.0", torch_index_url="", install_flash_attn=False, attention_backend="sdpa")`（与 `docker/ftflow-train-gpu.Dockerfile:5-8` 已实测 PyPI 默认 CUDA 13 一致）。
  - `(12, 4)–(12, 9)` → `cuda_tag="cu124"`，`torch_index_url="https://download.pytorch.org/whl/cu124"`。
  - `(12, 1)–(12, 3)` → `cuda_tag="cu121"`，`torch_index_url="https://download.pytorch.org/whl/cu121"`。
  - `(11, 8)–(12, 0)` → `cuda_tag="cu118"`，`torch_index_url="https://download.pytorch.org/whl/cu118"`。
  - `< (11, 8)` → fail-closed 抛 `FtwError(..., code=EXIT_PREFLIGHT)`（退出码 `10`）。
  - **事实分级声明（`AGENTS.md §0.3`）**：`cu124`/`cu121`/`cu118` 对应的 `torch_version` 常量（不编造任何未验证 SHA-256 摘要）须在对应 CUDA 真实云卡上实测复核；默认 `attention_backend="sdpa"`（仅当显式 `allow_flash_attn=True` 且 `compute_capability >= 8.0` 时才置 `install_flash_attn=True`）。
- **本机探测（`collect_local_environment`）**：
  - 复用 `hardware.collect_local()` 获取 OS/arch/GPU/driver/CUDA/disk；以 `timeout=5` 探测 `podman info` / `docker info`（区分 `*_available` 与 `*_working`）；检查 `/.dockerenv` 与 `/run/.containerenv`；探测 `~/.ftflow/venv/bin/python` 与当前 Python 的 `torch` / `engine_cli_present`；所有子进程异常与缺失二进制在函数内捕获并输出缺省字段，不向上抛异常。
  - `decide_execution_plan(env, options=None) -> ExecutionPlan`：实现图 2 全部 6 个分支；`build_args` 仅在 `mode == "container"` 且 `cuda_wheel` 非空时填充（`TORCH_VERSION`、`TORCH_INDEX_URL`、`INSTALL_FLASH_ATTN`）。

### D3：控制面、体检与本地守护进程适配（`runner.py`、`doctor.py`、`supervisor/{service,worker}.py`）

- **`src/ftflow/core/runner.py`**：
  - `RuntimeSettings`（`:92-112`）新增 `engine: Literal["podman", "docker"] = "podman"` 与 `mode_explicit: bool = False`。
  - `runtime_settings(project_dir)`（`:161-181`）从冻结的 `project.runtime.engine` 读取 `engine`，并将 `"mode" in runtime.model_fields_set` 写入 `mode_explicit`。
  - `describe_build`（`:231-246`）、`describe_train`（`:279-294`）、`_train_argv`（`:641-657`）改用 `engine = container.detect_engine(settings.engine)` 与 `container.runtime_binary(engine)`，并向 `image_exists`、`build_command`、`train_command` 透传 `engine=engine`。
  - `running_container_ids()`（`:426-449`）依次探测可用的 `podman` 与 `docker`（各限 `PODMAN_TIMEOUT_S = 10`），合并 `name -> container_id` 字典（单一引擎不可用跳过，不影响另一引擎）。
- **`src/ftflow/supervisor/worker.py`**：
  - `_argv`（`:71-101`）的 `.container` 兜底分支使用 `engine = container.detect_engine(settings.engine)` 透传给 `container.train_command` / `container.build_command`。
- **`src/ftflow/supervisor/service.py`**：
  - `name_container(argv, job_id)`（`:282-287`）：识别 `Path(argv[0]).name` 含 `"podman"` 或 `"docker"` 且无 `"--name"` 时插入 `--name ftflow-<job_id>`（保持 `tests/test_daemon.py:177-187` 通过）。
  - 保留 `_run_podman_stop` 或抽 `_run_container_stop(binary, engine, job_id, grace_s)`：
    - **兼容锁保障**：`tests/test_supervisor_lifecycle.py:472, 492-509` 构造无 `argv` 的 `data.build.container` 任务并在 `PATH` 放入假 `podman`，断言输出 `podman stop --timeout 5 <name>`。
    - 引擎推导顺序：若 `job.argv` 非空且 `Path(job.argv[0]).name` 为 `podman`/`docker` 则用它，否则调用 `container.detect_engine(preferred)`（优先命中 `PATH` 中的 `podman`）。停止标志：`podman` 用 `--timeout`，`docker` 用 `--time`。
- **`src/ftflow/core/doctor.py`**：
  - `_check_container_runtime()`（`:203-222`）：分别报告 Podman 与 Docker（区分 CLI 存在与 daemon 可用），Docker 标记为一等支持引擎（不再写「平台默认容器运行时为 podman」）。
  - 新增只读检查项 `runtime_plan`（不破坏 `tests/test_doctor.py:41-51` 的 `expected_ids.issubset` 断言）：调用 `runtime_plan.collect_local_environment()` 与 `decide_execution_plan(...)`，若 CUDA `< 11.8` 报 `warn`/`error`（含退出码 `10` 提示），否则输出选定模式、引擎与 CUDA wheel 标签。

### D4：远端环境探测、双引擎远端构建与托管隔离 venv（`deploy/{remote,dispatch,orchestrate}.py`）

- **`remote.probe_environment(root, alias) -> TargetEnvironment`（保留 `PROBE_SCRIPT` 不变）**：
  - 既有 `PROBE_SCRIPT`（`:121-129`）与 `_parse_probe_output`（`:992-1016`）保持 4 字段与 7 字段兼容（`tests/test_remote.py:1935-1962` 零改动通过）。
  - 新增 `ENV_PROBE_SCRIPT`（单次 SSH 往返，字段以 `|` 分隔）采集：OS、arch、NVIDIA 驱动、最高 CUDA、`gpu_name`、`gpu_count`、`compute_capability`、`podman` CLI 与 `timeout 5 podman info`、`docker` CLI 与 `timeout 5 docker info`、容器实例标记（`/.dockerenv` / `/run/.containerenv`）、`python3` 路径与版本、`torch` 与 `torch.version.cuda`、引擎 CLI 存在性、`~/.ftflow/venv/bin/python` 存在性、`$HOME` 可用磁盘 GB。
  - 由 `_parse_env_probe(output)` 解析为 `TargetEnvironment(source="remote")`，单字段异常降级 `None`/`False` 并记入字段缺省，不炸掉整次探测。
- **远端容器命令参数化（全部默认 `engine: str = "podman"`，保留既有 `test_remote.py` 兼容）**：
  - 校验 `_validate_engine(engine)` 仅放行 `("podman", "docker")`，非法值抛 `FtwError(..., code=EXIT_CONFIG)`。
  - `remote_image_digest(target, image, *, engine="podman")`：Podman 用 `{{.Digest}}`，Docker 用 `{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}` 并规范化摘要。
  - `build_remote_image(target, image, *, engine="podman", build_args=None)`：经 `container.validate_build_args(build_args)` 校验后逐项 `shlex.quote` 拼接 `--build-arg KEY=VAL`，支持 `podman build` / `docker build`。
  - `ensure_remote_image(target, image, pinned_digest="", *, engine="podman", build_args=None)`。
  - `_gpu_probe(target, image, device_args, *, engine="podman")`：维持 3 位置参数签名兼容 `tests/test_remote.py:1132`。
  - `gpu_plan(target, image, gpu, *, engine="podman")`：Docker 优先探测 `--gpus all` / `--gpus device=<gpu>`，失败退 10；Podman 维持 CDI → 显式绑定回退。
  - `container_train_argv(target, job_id, recipe_relative, image, extra_args, *, engine="podman")`：使用 `engine` 为 `argv[0]`，并将 `container.run_args(mount, extra_args, engine=engine)` 传入（Docker 用 `--user` 且置于 `--rm` 后，无 `--userns=keep-id`）。
- **远端托管隔离 venv（`remote.ensure_remote_managed_venv(target, plan)`）**：
  - 当 `not plan.needs_venv_bootstrap` 且 `~/.ftflow/venv/bin/python` 可执行时直接返回路径，零安装操作。
  - 首次引导前校验 `disk_free_gb`（不足最低阈值 `MIN_MANAGED_VENV_DISK_GB = 10` 抛 `FtwError(..., code=EXIT_PREFLIGHT)`）与 `plan.cuda_wheel.torch_index_url` 白名单（与 D1 同源），全部依赖版本钉死：`llamafactory==0.9.5`、`bitsandbytes==0.51.0`、`modelscope==1.40.2` 及 `torch==<validated>`。
  - 执行 `python3 -m venv "$HOME/.ftflow/venv"` 并以 `"$HOME/.ftflow/venv/bin/pip" install --no-cache-dir` 安装（零未校验 shell 拼接，超时复用 `IMAGE_BUILD_TIMEOUT = 1800`）。
- **接线 `dispatch.py` 与 `orchestrate.py`**：
  - `dispatch.dispatch_train`（`:370-436`）：在持锁与并发检查之后（维持 `tests/test_dispatch.py:682-709` 顺序锁）调用 `remote.probe_environment(root, alias)` 与 `runtime_plan.decide_execution_plan(env, options)`，将 `plan.model_dump()` 写入 `run_dir/remote.json` 的 `"execution_plan"` 字段：
    - `plan.mode == "container"`：调 `ensure_remote_image(..., engine=plan.engine, build_args=plan.build_args)`、`gpu_plan(..., engine=plan.engine)`、`ensure_remote_cache`，`_remote_argv` 用 `plan.engine`。
    - `plan.mode == "managed_venv"`：调 `ensure_remote_managed_venv(target, plan)`，`_remote_argv` 用 `[plan.python_executable, "train/train.py", "--recipe", relative]`，`_job_spec` 的 `PATH_PREFIX` 取 `Path(plan.python_executable).parent`。
    - `plan.mode == "host"`：沿用宿主 Python。
  - `orchestrate.py`（`:195-234`）：**保留 `_check_hardware_remote(root, alias, project_dir)` 与 `_check_image(root, alias, project_dir)` 的 3 位置参数签名**（兼容 `tests/test_orchestrate.py:239, 242` 的 `lambda *_a:` 桩）。内部按 `ExecutionPlan` 判定：若 `plan.mode == "managed_venv"`，`_check_hardware_remote` 报告托管隔离 venv 模式并跳过容器探卡，`_check_image` 返回 `Check("IMAGE_DIGEST", True, "托管隔离 venv 模式不经镜像（n/a）")`。

### D5：API、Agent 只读工具与前端「动态运行方案」卡片

- **只读 REST 路由（`src/ftflow/api/routes_targets.py`）**：
  - 全部挂于既有 `routes_targets.build_router(ctx)`（免改动额外路由模块）：
    - `GET /api/targets/{alias}/runtime-plan?project=<optional>`：校验可选 `project` 参数（若提供则读 `project.runtime` 的 `mode`/`engine`/`image`/`gpu` 与 `mode_explicit`），调 `remote.probe_environment(root, alias)` + `runtime_plan.decide_execution_plan(...)`，经 `scrub_obj(root, ...)` 返回 `200 {"environment": ..., "plan": ...}`；`FtwError` 经 `target_failure` 映射。
    - `GET /api/runtime/plan?project=<optional>`：调用 `runtime_plan.collect_local_environment()` + `decide_execution_plan(...)`，经 `scrub_obj(root, ...)` 返回 `200 {"environment": ..., "plan": ...}`。
  - 两个端点均为只读 GET，无需 `Idempotency-Key`，不写入任何磁盘或 DB。
- **结构化只读 Agent 工具（`src/ftflow/agent/tools.py`、`planner.py`、`api/app.py`、`cli/main.py`）**：
  - 新增 `TOOL_RUNTIME_PLAN = "runtime.plan"`（`tier="L1"`）与 `EXEC_RUNTIME_PLAN = "runtime_plan"`，参数模型 `RuntimePlanParams(extra="forbid")`（`target: str = "local"`、`project: str | None = None`）。
  - 严守 `AGENTS.md §2.6 R3` 与分层门禁：`tools.py` 不 import `deploy` 或 `supervisor`，不拼 shell；远端探测通过 `executors.get(EXEC_RUNTIME_PLAN)` 回调注入（`api/app.py:435-436` 与 `cli/main.py:2728-2729` 同口径 `setdefault` 装配，本机目标未注入时直接调 `core.runtime_plan.collect_local_environment()`）。
  - `planner.py:1765-1784` 的 `Executors` 新增可选字段 `runtime_plan: Any = None`，仅在非 `None` 时写入 `as_mapping()`（保持既有 `test_chat_job_report.py:474-494` 行为不变）。
- **前端（`m3b_helpers.ts`、`api.ts`、`TargetsPanel.tsx`、`styles.css`、`check_m3b_runtime.mjs`）**：
  - `web/src/lib/m3b_helpers.ts`（新建）：零 `import` / `export ... from`，仅用 Node 22 原生可擦除 TS 语法；提供 `formatExecutionModeBadge(plan)`（`Docker` / `Podman` / `托管隔离 venv` / `本机宿主`）、`formatCudaWheelSummary(wheel)`、`shouldShowBootstrapNotice(plan)`、`formatPlanReasons(reasons)`、`planBadgeTone(plan)`。
  - `web/src/lib/api.ts`（在 target 区块 `:2385` 后追加）：仅用 `import type` 引入 `./m3b_helpers`；新增 `TargetEnvironment`、`CudaWheelSpec`、`ExecutionPlan`、`RuntimePlanResponse`、`fetchTargetRuntimePlan(token, alias, project?)`、`fetchLocalRuntimePlan(token, project?)`。
  - `web/src/components/TargetsPanel.tsx`：在 `ProbeReadinessCard` / `AgentStatusCard` 旁挂载 `<RuntimePlanCard />`（使用 `.cloud-m3b-*` 类），支持按需点击探测与目标测试成功后自动刷新，展示模式徽章、引擎、CUDA wheel 标签、首次引导提示与原因列表；全部函数 `<= 50` 行、`<= 5` 参数；零 `any`、零裸色值、零 `window.confirm`、零 `<a href>`、零裸 `✓`/`✗`。
  - `web/src/styles.css`（当前 EOF `6432`）：仅在末尾追加仅含 CSS 主题变量的 `.cloud-m3b-*` 类。**兼容锁**：`web/scripts/check_m3a_cloud.mjs:344-348` 会从首个 `.cloud-m3a-` 扫描至 `styles.css` 文件末尾禁止任何裸色值，因此 `.cloud-m3b-*` 区块同样严禁 `#hex`/`rgb()`/`rgba()`/`hsl()`/`hsla()`。
  - 新增第 13 项自检脚本 `web/scripts/check_m3b_runtime.mjs`（运行时验证 `m3b_helpers.ts`、零依赖约束、`api.ts` `import type` 与契约、`TargetsPanel.tsx` 卫生与 `.cloud-m3b-*` 类覆盖）。

### D6：测试策略与诚实边界

- **既有兼容性锁（已逐行核验于 `0e1534d`）**：
  1. `tests/test_container.py:22-28`：Docker-only VM 上 `build_command(tmp_path)` 须保持 `argv[1:3] == ["run", "--rm"]`（`--user` 放 `--rm` 后）。
  2. `tests/test_container_digest.py:27-31, 95, 108, 122`：`gpu_args("all")` 默认 `"podman"`；`cli/main.py:2257-2258` 维持无参 `build_image()` 与单参 `image_digest(image)`。
  3. `tests/test_runtime_mode.py:48, 73, 90, 142, 180` 与 `tests/test_settings.py:360, 734, 818`：monkeypatch `container.podman`，`detect_engine` 须先调 `podman()` 再回退 Docker。
  4. `tests/test_supervisor_lifecycle.py:492-509`：无 `argv` 的 `data.build.container` + `PATH` 假 `podman` 仍产出 `podman stop --timeout 5 <name>`。
  5. `tests/test_daemon.py:177-187`：`name_container` 保持 Podman 与非容器行为不变。
  6. `tests/test_doctor.py:41-51`：`expected_ids` 子集全过。
  7. `tests/test_remote.py:521-586, 589-649, 672-684, 1118-1136, 1205-1234, 1935-1962`：远端容器函数默认 `engine="podman"`，保留 `PROBE_SCRIPT` 4/7 字段格式。
  8. `tests/test_dispatch.py:62-80, 124-129`：`FakeRemote` 现有签名不含 `engine`/`build_args` 且未 mock `probe_environment`/`ensure_remote_managed_venv`；Task 4 须同步更新 `FakeRemote` 桩。
  9. `tests/test_orchestrate.py:238-243`：`lambda *_a:` 不收关键字参数，`_check_hardware_remote` / `_check_image` 保持 3 位置参数调用。
  10. `web/scripts/check_m3a_cloud.mjs:344-348`：从 `.cloud-m3a-` 至 `styles.css` EOF 全段禁裸色值。
- **诚实边界与未验证声明**：
  - 当前开发 VM 仅安装 `/usr/bin/docker`（`29.10.0`），无 `podman`、无 NVIDIA GPU。本里程碑全部自动化验证为离线单测 + Docker argv + 前端构建与 13 项 `.mjs` 自检。
  - 真实 NVIDIA Docker 宿主机（CUDA 12.x / 13.x `build_args` 与 `--gpus`）以及真实 AutoDL/RunPod 无嵌套 Docker 云卡实例（`managed_venv` 首次引导 + `cuda:0` QLoRA 冒烟）必须在接入真实 GPU 云主机后另行实测验收，并更新 `docs/spec/prd-v1.0.md` 与 `AGENTS.md §1.3`。
  - **已识别冻结文件局限**：`src/ftflow/agent/service.py:717-746`（M3-A 冻结）的 `_podman_container_name` 与 `_stop_podman_container` 当前仅识别 `podman`，不发送 `docker stop -t`。远端 Docker 容器任务在 `stop_job` 时仅向 Docker CLI 客户端进程组发信号，后续解冻 `agent/service.py` 时再补齐对称 `docker stop`（见风险 #4）。

## 被否方案

- **在 `core/runtime_plan.py` 中直接调用 `adapters/llamafactory` 或 `deploy/remote`**：前者违背 `scripts/fitness_check.sh` 引擎字面量检查，后者触发 `core -> deploy` 反向依赖违规；改为纯 Pydantic 模型 + 局部环境探测 + `deploy/remote.py` 实现远端探测与执行。
- **直接修改 `PROBE_SCRIPT`（`remote.py:121-129`）塞入 15+ 新字段**：破坏 `tests/test_remote.py:1935-1962` 的 4/7 字段锁并增加连通测试复杂度；改为独立 `ENV_PROBE_SCRIPT` 与 `probe_environment()`。
- **无条件在 Dockerfile 中安装 `flash-attn==2.8.3` 并回退源码编译**：`python:3.12-slim` 缺 `nvcc`/`g++`/`ninja`，导致离线或低 CUDA 镜像频繁构建失败；改为 `ARG INSTALL_FLASH_ATTN=0` 默认走 PyTorch 原生 `sdpa`，仅显式启用时使用 `--only-binary=flash-attn`。
- **允许任意 `TORCH_INDEX_URL` 字符串透传至 `--build-arg` 或 `pip install`**：存在供应链与命令注入风险；改为严格 HTTPS 官方 PyTorch 索引白名单 + `shlex.quote`。
- **修改 `core/spec.py` 新增 `managed_venv` 枚举值**：触发破坏性 schema 变更与 golden 快照更新，违背 A2 冻结与 G1–G6 契约；`RuntimeSpec.engine` 已预留 `"docker"`，`managed_venv` 仅作为运行时动态 `ExecutionPlan` 模式输出。
- **把 `GET /api/runtime/plan` 单独新建路由文件并修改多处冻结文件**：`api/routes_targets.py` 已归属目标与算力域，统一挂载避免扩大变更面。

## 后果、风险与回滚

- **正面后果**：支持 Podman/Docker 双容器引擎与无嵌套 Docker 云卡托管隔离 venv 三模式动态决策；消除单一 CUDA 13 与 `flash-attn` 源码编译阻断；维持 `core/spec.py`、`tests/golden/project_schema.json`、`templates/`、`AGENTS.md`、`uv.lock`（35 包）零改动。
- **风险与缓解**：
  1. **`build_args` 与 `pip` 参数注入**：`container.validate_build_args`、`runtime_plan` 白名单与 `remote.py` 的 `shlex.quote` 三重拦截非法键、非白名单索引 URL 与控制/元字符。
  2. **旧 CUDA `torch_version` 漂移**：仅 `cu130` 的 `2.15.0` 有本仓库既有实测依据；`cu124`/`cu121`/`cu118` 常量集中管理且不伪造 SHA-256 摘要，真机验收前标为待核验。
  3. **首次引导 `managed_venv` 磁盘不足或中断**：引导前检查 `MIN_MANAGED_VENV_DISK_GB = 10`；已存在 `~/.ftflow/venv/bin/python` 时置 `needs_venv_bootstrap=False` 跳过重装。
  4. **远端 agent 停 Docker 容器的冻结边界**：`src/ftflow/agent/service.py:717-746` 在 M3-B 期间维持冻结，暂不发 `docker stop -t`；若需防止远端 Docker 容器在 `stop_job` 后成为孤儿容器，应在后续独立提交中解冻 `agent/service.py` 扩展对称逻辑。
  5. **测试环境差异**：`detect_engine` 优先调用 `podman()` 保护现有 monkeypatch 用例，Docker `--user` 置于 `--rm` 后保护 `test_container.py:24`，`FakeRemote` 与 `styles.css` 均按上述兼容锁显式对齐。
- **回滚**：Tasks 1–6 按任务独立提交，任一任务可单独 `git revert`；无 DB DDL 与 Canonical Spec 变更；回滚后 `remote.json` 多余 `"execution_plan"` 键会被旧代码忽略。

## 验收判据（GWT）

1. **`REQ-CLOUD-002`（双容器引擎抽象与参数化 Dockerfile）**：Given 本机仅装 Docker 或测试 monkeypatch `container.podman`，When 调用 `detect_engine`、`build_command`、`train_command`、`image_exists`、`image_digest`、`build_image(..., build_args=...)`，Then Docker 生成 `--rm` 后 `--user uid:gid` 与 `--gpus`（Podman 生成 `--userns=keep-id` 与 CDI）；非法 `build_args` 键或非白名单 `TORCH_INDEX_URL` 抛 `EXIT_CONFIG = 2`；Dockerfile 默认 `INSTALL_FLASH_ATTN=0`（`sdpa`）且条件支持 `--index-url`；`test_container.py`、`test_container_digest.py`、`test_runtime_mode.py`、`test_settings.py` 全绿。
2. **`REQ-CLOUD-002`（纯领域动态选型器）**：Given 构造不同 `TargetEnvironment`（Docker daemon 可用、Podman 回退、无嵌套 Docker 实例含/不含 venv、macOS/MPS、CUDA `11.7`、显式 `mode="container"` 无 daemon），When 调用 `decide_execution_plan`，Then 输出对应 `ExecutionPlan` 或抛 `EXIT_PREFLIGHT = 10` / `EXIT_NO_RUNTIME = 16`；`scripts/fitness_check.sh` 退出码 `0`（`core/runtime_plan.py` 零反向依赖、零引擎字面量）。
3. **`REQ-CLOUD-002`（控制面、守护进程与远端双模式派发）**：Given `RuntimeSettings` 读 `engine="docker"` 或远端探测为 `managed_venv`，When 执行 `doctor.run_checks`、`service.stop_job`、`orchestrate.preflight_deploy` 与 `dispatch.dispatch_train`，Then `stop_job` 对 Docker 发 `--time` 而对既有无 `argv` Podman 用例保持 `--timeout 5`；远端 `managed_venv` 跳过 `IMAGE_DIGEST` 并仅在 `needs_venv_bootstrap=True` 时调用 `ensure_remote_managed_venv`；`remote.json` 持久化 `"execution_plan"`；`test_remote.py`、`test_dispatch.py`、`test_orchestrate.py`、`test_doctor.py`、`test_supervisor_lifecycle.py` 全绿。
4. **`REQ-CLOUD-002`（API、Agent 工具与 Web 卡片）**：Given 已启动控制面与 `TargetsPanel`，When 调用 `GET /api/targets/{alias}/runtime-plan`、`GET /api/runtime/plan` 或 Agent 只读工具 `runtime.plan`，Then 返回经 `scrub_obj` 清洗的 `{environment, plan}`（零 shell 执行、零私钥路径泄露）；Web 渲染「动态运行方案」卡片并通过 `pnpm -C web build` 与全部 13 项 `web/scripts/check_*.mjs`。
5. **门禁与冻结约束**：Given 冻结文件零改动（含 `AGENTS.md` `388 行 / 32,559 字节`、`uv.lock` 35 包、`core/spec.py`、`templates/`、`agent/service.py`），When 执行 `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` 与前端 13 项检查，Then 全部通过（除 `AGENTS.md §1.1` 记录的 VM 基线外）；真实 GPU 云主机端到端验证列为真机待验项。
