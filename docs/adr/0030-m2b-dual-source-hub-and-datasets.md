REQ: REQ-ECO-002, REQ-ECO-003

# ADR-0030 M2-B 双源模型进度下载与可扩展公开数据集工作台

- 状态：已接受（2026-12-27）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/core/{models,runner,jobs}.py`、`src/ftflow/core/model_pull.py`（新建）、`src/ftflow/runtime/model_pull_cli.py`（新建）、`src/ftflow/supervisor/{service,worker}.py`、`src/ftflow/supervisor/monitor/{evaluator,__init__}.py`、`src/ftflow/agent/{search,collect,tools}.py`、`src/ftflow/agent/dataset_hub.py`（新建）、`src/ftflow/api/{app,routes_data}.py`、`src/ftflow/api/routes_models.py`（新建）、`templates/project/{eval,serve/app}.py.tpl`、`tests/{test_pull,test_models_cache,test_eval,test_verify,test_agent_search,test_agent_collect,test_api_data}.py`（按任务更新/扩展，含新建 `tests/test_model_pull.py`、`tests/test_dataset_hub.py`、`tests/test_api_models.py`）、`web/src/{App.tsx,styles.css}`、`web/src/lib/{api,m2b_helpers}.ts`（后者新建）、`web/src/components/{ModelConfigPanel,ModelCatalogModal}.tsx`、`web/src/components/{ModelPullCard,PublicDatasetPanel}.tsx`（新建）、`web/scripts/check_m2b_hub.mjs`（新建）
- 冻结文件（相对 `413e8c2` 零改动）：`pyproject.toml`、`uv.lock`（35 包）、`web/package.json`、`web/pnpm-lock.yaml`、`src/ftflow/core/assets/tutorial/raw.jsonl`、`src/ftflow/core/spec.py`、`tests/golden/project_schema.json`、`src/ftflow/adapters/container.py`、`src/ftflow/core/settings.py`、`src/ftflow/core/importer.py`、`src/ftflow/core/data_workbench.py`、`src/ftflow/api/routes_projects.py`、`src/ftflow/api/routes_ops.py`、`web/src/lib/chat.ts`、`web/src/components/{DataLabPanel,SynthDataWizard,DataReports,PlaygroundPanel,ExportDeployPanel,DevExportCard,HomeView}.tsx`
- 相关：`docs/spec/prd-v1.0.md`（`REQ-ECO-002` 行 158/361、`REQ-ECO-003` 行 159/362、`§13 OQ-03` 归档）、`docs/adr/0029-m2a-two-stage-distill-and-budget.md`、`docs/adr/0026-m1c-data-workbench-and-visual-selector.md`、`docs/adr/0021-unified-error-codes-and-exec-events.md`；`AGENTS.md` §1.1、§2.1–§2.6（R1/R2/R3/R4/R5/R6/R12）、§3.1–§3.6（G1–G5）、§4 #2–#4、§4 #8、§5.1–§5.2、§6.0、§6.7

## 背景

M1-A~E 与 M2-A 已打通本地数据导入/工作台/选型/监控/评测/导出与两阶段 AI 合成蒸馏闭环，但面向 `REQ-ECO-002`（双模型源进度拉取）与 `REQ-ECO-003`（公开数据集检索、前 20 行预览与一键导入），在 `413e8c2` 实测核对中仍存在以下断点与安全/契约缺口：

1. **双源缓存布局与独立模板解析不一致**：
   - `src/ftflow/adapters/container.py:246-248` 已挂载 `MODELSCOPE_CACHE={CACHE_DIR}` 与 `HF_HOME={CACHE_DIR}/hf`，但 `src/ftflow/core/models.py:88-103` 的 `resolve_snapshot()` 对 `source="hf"` 只查 `_hf_cache() / f"models--{slug}" / "snapshots"`（未查工作区 `pull_cache / "hf" / "hub"`，也未像 ModelScope 那样走两趟 `require_config in (True, False)`）。
   - `models.py:128-151` 的 `is_model_cached()` 同样遗漏 `pull_cache / "hf" / "hub"`，且缺少供前端展示文件数/字节数/修订号/来源的只读 `model_cache_info()`。
   - `templates/project/eval.py.tpl:88-126` 与 `templates/project/serve/app.py.tpl:399-437` 均只解析 ModelScope 缓存与 4 个直放子目录，既不读取 `<ws>/state/settings.json` 中的 `cache_root`（工作区可自定义缓存盘），也不解析 `HF_HUB_CACHE` / `HF_HOME` / `~/.cache/huggingface/hub` 或 `<cache_root>/hf/hub/models--<slug>/snapshots`。
2. **模型拉取仅支持 ModelScope CLI 且无实时进度事件流**：
   - `src/ftflow/core/models.py:164-224` 的 `_require_modelscope_binary()` 与 `pull()` 仅支持 `source == "modelscope"` 且强依赖本机 `modelscope` 二进制，无 HuggingFace 拉取通路、无国内镜像与 Token 透传给流式 HTTP、无字节级进度/速率/ETA、无磁盘空间预检与原子交换（失败易留残缺目录）。
   - `src/ftflow/core/runner.py:40-50,193-226,412-431` 无 `KIND_MODEL_PULL` 任务类型；`src/ftflow/supervisor/service.py:224-241` 仅对 `(KIND_MODEL_EXPORT, KIND_DISTILL)` 放行 `run_dir=None`；`src/ftflow/supervisor/worker.py:617` 的 `NO_AUTO_RESTART_KINDS` 仅含 `(KIND_MODEL_EXPORT, KIND_DISTILL)`；`src/ftflow/core/jobs.py:562-594` 未登记 `"model_pull:"` / `"data:hub_import:"` 幂等前缀。
   - `src/ftflow/supervisor/monitor/evaluator.py:46-169` 仅有 9 个核心训练/终态信号（被 `tests/test_recovery.py:1503` 与 `tests/test_monitor.py:411` 严格锁定），缺少 `model.pull.progress` 进度信号模型与校验分支；API 层无 `GET /api/projects/{name}/models/cache` 与 `POST /api/projects/{name}/models/pull`。
   - 前端 `ModelConfigPanel.tsx` 与 `ModelCatalogModal.tsx` 仅显示静态「已缓存」标记，无拉取按钮、进度条、速率/ETA 与自动刷新缓存态能力。
3. **公开数据集仅限 CLI ModelScope 检索、缺 `DatasetHubAdapter` 抽象与 `OQ-03` 待归档**：
   - `src/ftflow/agent/search.py:52-62,298-357,362-429` 仅支持 `("local", "workspace", "modelscope")`，`modelscope` 检索仅靠解析未验证的 CLI 输出且元数据全标 `unknown`；`HF_NOTE`（`:59-62`）标注 HuggingFace 未接入。
   - `src/ftflow/agent/tools.py:279` 的 `DataSearchParams.source` 仅允许 `Literal["local", "workspace", "modelscope"]`。
   - 缺少可扩展 `DatasetHubAdapter` Protocol 与注册表以承接用户 2026-12-27 拍板（`OQ-03` 决策 A1：首批落地 `modelscope` 与 `hf`，为 `opendatalab` / `kaggle` 预留诚实的元数据插件槽，严禁伪造接口或数据）。
4. **`LICENSE_DENY` 未归一化、`collect.py` 存在加固项且缺前 20 行预览与一键导入**：
   - `src/ftflow/agent/search.py:70-74,128-139,398-401` 对 `license` 仅做 `strip().lower()` 后精确集合命中，遇到 `CC BY-NC 4.0`、`gplv3`、标点/空白变体或 list 型 SPDX 表达式会漏网；`collect.py:417-446,780-837` 未在 `plan_collect()` / `collect_sources()` 做 `LICENSE_DENY` fail-closed 拦截。
   - `src/ftflow/agent/collect.py:56` 的 `SOURCE_TYPES` 不含 `"hf"`；`:517-540` 的 `_collect_modelscope()` 未传 `timeout`、未合并 `settings.merged_hub_env`、未做密钥脱敏与体积上限；`:581-603` 的 `_read_cache()` 未校验 `cache.json` 内相对路径是否穿越或含符号链接。
   - `src/ftflow/api/routes_data.py` 无适配器目录、数据集前 20 行预览与一键导入接口；且既有契约锁 `tests/test_api_data.py:253-258` 断言 `source="huggingface"` 必须返回 `422`（因此统一规范值为 `"hf"`）。
   - 前端 `#step-1` 只有本地上传（`DataLabPanel`）与合成蒸馏（`SynthDataWizard`），缺少 `PublicDatasetPanel`。

## 决策

```mermaid
flowchart TD
    subgraph Web["Web 控制面 (web/src/)"]
        MPC["ModelPullCard.tsx (进度/速率/ETA/缓存态)"]
        MHP["lib/m2b_helpers.ts (纯函数格式化)"]
        API["lib/api.ts (models pull/cache + streamJobEvents)"]
    end
    subgraph APIPy["FastAPI 层 (src/ftflow/api/)"]
        RM["routes_models.py (GET cache / POST pull 202)"]
        RO["routes_ops.py (GET /jobs/{id}/events SSE)"]
        APP["app.py (装配 routes_models)"]
    end
    subgraph Core["领域核心 (src/ftflow/core/)"]
        MOD["models.py (统一双源解析/is_model_cached/info)"]
        MP["model_pull.py (httpx流式/SSRF/SHA256/原子换入)"]
        RUN["runner.py (KIND_MODEL_PULL + describe_model_pull)"]
        JOB["jobs.py (model_pull: 幂等作用域)"]
    end
    subgraph Sup["守护层 (src/ftflow/supervisor/)"]
        SVC["service.py (start_detached run_dir=None + --job-id)"]
        WRK["worker.py (NO_AUTO_RESTART + 解析stdout进度行)"]
        MON["monitor/evaluator.py (ModelPullProgressSignal)"]
    end
    subgraph Runtime["执行面 (src/ftflow/runtime/)"]
        CLI["model_pull_cli.py (节流输出 model-pull-progress)"]
    end
    subgraph Disk["工作区缓存与模板"]
        MS["cache/models/{Org}--{Name}/snapshots/{rev}"]
        HF["cache/hf/hub/models--{Org}--{Name}/snapshots/{rev}"]
        TPL["eval.py.tpl / serve/app.py.tpl (纯stdlib双源解析)"]
    end

    MPC --> API & MHP
    API --> RM
    API -. "fetch SSE" .-> RO
    APP --> RM
    RM --> MOD & RUN & JOB & SVC
    SVC -. "start_detached" .-> WRK
    WRK -. "PIPE stdout" .-> CLI
    CLI --> MP
    WRK --> MON
    MON -. "state/signals/{job_id}.jsonl" .-> RO
    MP --> MS & HF
    MOD --> MS & HF
    TPL --> MS & HF
```

*图 1：M2-B 双源模型拉取与 SSE 实时进度架构（触发：`REQ-ECO-002` / `ADR-0030`；`runtime/model_pull_cli.py` 经 `stdout` 节流输出 `[model-pull-progress] <json>` 由 `worker.py` 单写 `job.log_path` 与 `state/signals/{job_id}.jsonl`，零 `runtime` → `supervisor` 跨平面直连，严守 `AGENTS.md §3.1` 与 `scripts/fitness_check.sh`）*

```mermaid
flowchart TD
    subgraph Web["Web 控制面 (web/src/)"]
        PDP["PublicDatasetPanel.tsx (#step-1 检索/预览/导入)"]
        API["lib/api.ts (hub adapters/search/preview/import)"]
    end
    subgraph APIPy["FastAPI 层 (src/ftflow/api/)"]
        RD["routes_data.py (hub adapters / preview / import)"]
    end
    subgraph Agent["数据 Agent (src/ftflow/agent/)"]
        HUB["dataset_hub.py (DatasetHubAdapter 注册表 / 许可判定)"]
        MSAD["ModelScopeDatasetAdapter (REST检索/20行/下载)"]
        HFAD["HuggingFaceDatasetAdapter (datasets-server/原始流/Parquet分页)"]
        SLOT["planned slots: opendatalab / kaggle (available=False)"]
        SRCH["search.py (重导出 normalize_license + LICENSE_DENY)"]
        COL["collect.py (hf源 + LICENSE_DENY拦截 + cache防穿越)"]
    end
    subgraph Core["领域核心 (src/ftflow/core/)"]
        IMP["importer.py (run_import 快照与规范化)"]
        PRO["profile.py (soft 画像刷新)"]
        DWB["data_workbench.py (_run_phase2_rebuild + R2审计)"]
    end

    PDP --> API --> RD
    RD --> HUB & SRCH
    HUB --> MSAD & HFAD & SLOT
    SRCH --> HUB & COL
    COL --> HUB
    RD -. "1. 双锁 + _ensure_project_idle" .-> IMP
    IMP --> PRO
    RD -. "2. 解锁后 Phase 2" .-> DWB
```

*图 2：可扩展 `DatasetHubAdapter` 检索、前 20 行预览与一键导入时序/分层（触发：`REQ-ECO-003` / `ADR-0030`；`agent/` 严格无环 DAG：`dataset_hub.py` 不 import `search.py` 或 `collect.py`；下载前先预检 `_ensure_project_idle`，严禁在双锁内调用 `build_data.py` 以避免同进程 flock 死锁，导入与画像完成后先释放 `(project-{name}, edit:{name})` 再执行 Phase 2 重建与 R2 泄漏审计）*

### D1：统一双源缓存布局与独立模板解析（Zero New Deps）

- **零新增依赖**：`pyproject.toml` / `uv.lock`（35 包）与 `web/package.json` / `web/pnpm-lock.yaml` 全程冻结；复用既有 `httpx>=0.27`、`pyyaml>=6.0,<7`、`openpyxl==3.1.5` 与 Python 标准库（严禁引入 `huggingface_hub`、`pyarrow`、`datasets` 或新 npm 包）。
- **双源缓存路径与容器对齐**：
  - ModelScope：`<cache_root>/models/<Org>--<Name>/snapshots/<rev>`（与现有 `models.py:88-100` 一致）。
  - HuggingFace：`<cache_root>/hf/hub/models--<Org>--<Name>/snapshots/<rev>`（精确对齐 `src/ftflow/adapters/container.py:248` 的 `HF_HOME={CACHE_DIR}/hf`，无需改容器挂载）。
- **`src/ftflow/core/models.py` 扩展**：
  - 保持既有 `is_safe_hub_id`（`:114-122`）向后兼容，完整保护 `tests/test_models_cache.py:21-116`。
  - 新增严格校验器 `validate_strict_hub_id(hub_id: str) -> str`（1–2 段，每段匹配 `^[A-Za-z0-9][A-Za-z0-9._-]*$`，显式拒绝 `.`/`..`/`?`/`#`/`%`/`@`/`:`/空段/多余斜杠）与 `validate_revision(revision: str) -> str`（匹配 `^[A-Za-z0-9._-]{1,128}$` 且排除 `.`/`..`），供 `model_pull.py`、`dataset_hub.py`、`collect.py`、`routes_models.py` 与 `routes_data.py` 共用；拼接 URL 时逐段执行 `urllib.parse.quote(seg, safe="")`。
  - `resolve_snapshot(model_id, source, pull_cache=None)`（`:76-103`）：对 `source == "hf"` 同样执行两趟 `for require_config in (True, False)`，搜索顺序为 `[pull_cache / "hf" / "hub", _hf_cache()]`（当 `pull_cache` 非空时优先工作区缓存）。
  - `is_model_cached(root, model_id, *, hf_id=None)`（`:128-151`）：在探测 HF 缓存时同时检查 `pull_cache / "hf" / "hub"` 与 `_hf_cache()`，继续保持 `(FtwError, OSError)` 只读兜底返回 `False`、要求存在 `config.json` 与 `is_safe_hub_id` 校验（锁住 `tests/test_models_cache.py:21-116`）。
  - 新增只读 `model_cache_info(root, model_id, *, source="modelscope", hf_id=None) -> dict[str, Any]`：返回 `cached`、`source`、`path`、`revision`、`files`、`bytes`、`has_config`（吞 `OSError`/`FtwError`，绝不抛崩只读目录接口）。
- **`templates/project/eval.py.tpl:88-126` 与 `templates/project/serve/app.py.tpl:399-437` 同步更新**：
  - 纯标准库实现（零 `import ftflow`，严守 G1）。
  - 当 `ROOT.parent.name == "projects"` 时，调用 `_read_workspace_cache_root(ws_dir)` 只读 `<ws>/state/settings.json` 中的 `cache_root` 字段：拒绝 `ws_dir`、`ws_dir / "state"` 与 `ws_dir / "state" / "settings.json"` 任一为 `is_symlink()`；无条件检查 `".." in Path(configured).parts`（包含 `~` 开头路径）；相对 `cache_root` 必须经 `resolve()` 约束在 `ws_dir.resolve()` 之内；吞 `(OSError, json.JSONDecodeError, ValueError)`。
  - 精确搜索优先级（去重）：`[configured_cache, ws_dir / "cache", ...env caches]`，其中 ModelScope 探测 `<r>/models/<slug>/snapshots` + `MODELSCOPE_CACHE` + `Path.home() / ".cache" / "modelscope"`，HF 探测 `<r>/hf/hub/models--<slug>/snapshots` + `HF_HUB_CACHE` + `<HF_HOME>/hub` + `Path.home() / ".cache" / "huggingface" / "hub"`，保持两趟 `require_config in (True, False)` 优先级与全部 4 个直放子目录 `(("hub", "models"), ("hub",), ("models",), ())`（锁住 `tests/test_eval.py:677-682`）。
  - **G3 静态红线（`core/verify.py:82-88,301`、`tests/test_eval.py:627-635`）**：严禁在模板代码或注释中出现带前导斜杠的类似路径字面量（如 `/hf/hub/`、`/models/`），统一用 `Path(...) / "hf" / "hub"` 构造。

### D2：零依赖 `src/ftflow/core/model_pull.py` 流式拉取与安全防护

- **模块边界**：新建 `src/ftflow/core/model_pull.py`（叶级领域模块，不反向 import `api/supervisor/runtime/agent/deploy/cli`，严守 `scripts/fitness_check.sh`）；所有公开函数满足 `AGENTS.md §4 #2`（参数 ≤ 5、函数 ≤ 50 行，选项收口至 frozen dataclass `PullRequest` / `PullProgress`）。
- **REST API 与测试注入**：
  - 使用 `httpx` 访问 HuggingFace Hub API（`/api/models/{quoted_id}`、`/api/models/{quoted_id}/revision/{rev}` + `/resolve/{rev}/{path}`）与 ModelScope Hub API（`/api/v1/models/{quoted_id}/repo/files` + `/repo`）；暴露模块级可替换 `HTTP_TRANSPORT: httpx.BaseTransport | None = None` 供单测 `MockTransport` 离线拦截（零外网依赖）。
  - 调用 `models.validate_strict_hub_id` 拒绝非法 ID、按段执行 `urllib.parse.quote(seg, safe="")`，并在拼入 `/revision/{rev}` 或 `snapshots/{rev}` **之前**对用户输入与上游 API 返回的 `revision` 均执行 `models.validate_revision`（`^[A-Za-z0-9._-]{1,128}$`，排除 `.`/`..`）。
  - 读取 `settings.merged_hub_env(root)`（`settings.py:389-399`）获取 `hub.hf_mirror` / `hub.modelscope_domain`、`hf_token` / `modelscope_token`（`Authorization: Bearer <token>`）；因 `settings._validate_domain_or_url`（`settings.py:216-230,501-502`）允许裸域名，传入 `settings.validate_url`（`settings.py:199-214`）前若 `hub.modelscope_domain` 不含 `"://"` 则先补 `"https://"`；所有错误与日志先经 `settings.scrub_secrets` 脱敏再截断。
- **重定向、SSRF 与路径安全**：
  - 强制 `follow_redirects=False`，手动实现最多 `MAX_REDIRECT_HOPS = 5` 的跳转循环（提取为可被 `agent/dataset_hub.py` 复用的公共 helper）。
  - **归一化 origin 元组**：统一按 `(scheme.lower(), hostname.lower(), effective_port)`（默认 `http→80`、`https→443`）比较 origin，同时用于**跨源跳转剥离 `Authorization`** 与 **mirror SSRF 豁免**（确保 `http://127.0.0.1:8080` 绝不豁免 `http://127.0.0.1:9999`）。
  - **跳转目标 SSRF 拒绝**：拒绝非 `http/https`、userinfo、回环/私网/链路本地/保留/组播/未指定 IP（含 IPv4-mapped IPv6 与 DNS 解析结果）；**仅豁免用户显式写入 `settings.json` 的 mirror origin（`hub.hf_mirror`、`hub.modelscope_domain`）**，绝不豁免仅来自环境变量的 `HF_ENDPOINT` / `MODELSCOPE_ENDPOINT`。
  - **相对文件路径严校**：逐个文件拒绝绝对路径、`..` 段、反斜杠 `\`、`\x00` 控制字符及写入前目标/父目录存在符号链接（调用 `paths.assert_no_symlink_chain`）。
- **流式落盘、完整性校验与原子替换**：
  - 下载前调用 `shutil.disk_usage` 检查可用空间（已知总大小时要求剩余空间 ≥ `total_bytes + 最小安全余量`），不足即 fail-closed 退 `EXIT_SOURCE`。
  - 按 `CHUNK_BYTES = 65536`（64 KiB）流式写入缓存根内同文件系统临时暂存目录 `.staging-<id>-<rand>`；逐文件校验声明大小及可选 SHA-256 / LFS OID（仅当上游返回真实摘要时比对，绝不伪造摘要）；校验目标集合含 `config.json`（缺失即清理暂存目录并退 `EXIT_SOURCE`）。
  - 全文件验证通过后用 `os.replace` / 原子目录交换迁入 `<cache_root>/models/<Org>--<Name>/snapshots/<rev>` 或 `<cache_root>/hf/hub/models--<Org>--<Name>/snapshots/<rev>`；失败或异常时清理暂存目录且不破坏已有旧快照。
- **进度回调与 CLI 兼容**：
  - `on_progress` 回调携带：`bytes_done`、`bytes_total`（未知为 `None`）、`percent`（`0..100` 或 `None`）、`speed_bps`、`eta_s`（未知为 `None`）、`files_done`、`files_total`、`current_file`。
  - **向后兼容保留**：在 `models.pull(model_id, source, cache_root, *, root=None, on_progress=None)` 中，当 `source == "modelscope"` 且 `on_progress is None` 且 `shutil.which("modelscope")` 非空时，保留现有 CLI 子进程路径（零扰动保护 `tests/test_pull.py:46-88,106-116,133-150,168-183`）；当 `source == "hf"`、传入 `on_progress` 或本机未装 `modelscope` CLI 时走 `core/model_pull.py` 流式通道。因此 `tests/test_pull.py:96-104`（无 CLI 退 4）与 `:118-130`（仅支持 modelscope）在 Task 1 中按新契约显式更新为离线 `MockTransport` 用例（零真实联网）。

### D3：`KIND_MODEL_PULL` 任务、`model.pull.progress` 信号、Worker 与 API

- **`src/ftflow/core/runner.py` 扩展**：
  - 新增常量 `KIND_MODEL_PULL = "model.pull"`（不以 `train.`/`eval.`/`export.`/`model.export` 开头也不以 `.container` 结尾，故 `is_gpu_kind` 返回 `False`，`lock_resources` 仅持 `project_lock(project)`，不占 GPU 锁，符合 R6）。
  - `TIMEOUT_BY_KIND` 增补 `KIND_MODEL_PULL: models.DOWNLOAD_TIMEOUT_S`（3600s；注意 `worker.py` 当前不对 `TIMEOUT_BY_KIND` 强制墙钟超时，实际 I/O 超时由 `model_pull.py` 的 `httpx` 单次请求超时控制）。
  - 新增 `describe_model_pull(root, project_dir, req)`（参数收口 ≤ 5）生成 `[sys.executable, "-m", "ftflow.runtime.model_pull_cli", str(root), project_dir.name, "--model-id", ..., "--source", ...]`（可带 `--revision`）。
  - `describe_for_kind(project_dir, kind)`（`:412-431`）注册 `KIND_MODEL_PULL` 支路：当 `project_dir.parent.name == "projects"` 时推导 `root = project_dir.parent.parent`（否则抛 `FtwError`），再从 Spec 读取当前默认模型重新构建。
- **`src/ftflow/core/jobs.py:562-594` 幂等作用域**：
  - `_EXACT_PROJECT_SCOPE_PREFIXES` 增补 `"model_pull:"` 与 `"data:hub_import:"`，确保工程删除/清理时精准回收对应幂等键。
- **`src/ftflow/supervisor/service.py:224-241` 与 `worker.py:617`**：
  - `service.start_detached()` 将 `if kind in (runner.KIND_MODEL_EXPORT, runner.KIND_DISTILL, runner.KIND_MODEL_PULL):` 统一置 `run_dir=None`（不浪费 `experiments/exp-NNN`），并仿照 `model_export_cli`（`:225-230`）在含 `"ftflow.runtime.model_pull_cli"` 且缺 `"--job-id"` 时自动追加 `["--job-id", job_id]`。
  - `worker.py:617` 将 `runner.KIND_MODEL_PULL` 加入 `NO_AUTO_RESTART_KINDS`（防止 Token 失效、404、磁盘不足或断网触发静默重启循环）。
- **`src/ftflow/supervisor/monitor/evaluator.py` 与 `model_pull_cli.py`（严守依赖方向、信封防伪造与既有锁）**：
  - **关键既有测试锁发现**：`tests/test_recovery.py:1503` 断言 `len(monitor.ALL_SIGNAL_EVENTS) == 9`，`tests/test_monitor.py:411` 断言 `seen_events == set(monitor.ALL_SIGNAL_EVENTS)`。因此将 `EVENT_MODEL_PULL_PROGRESS: Final = "model.pull.progress"` 与 `ModelPullProgressSignal(_DedupOptionalSignal)` 定义于 `evaluator.py`（`bytes_total` 与 `eta_s` 加 `ge=0`，允许 `None`；`current_file` 约束 `max_length=256`）并注册进独立的 `AUX_SIGNAL_MODELS`（`ALL_JOB_SIGNAL_MODELS = {**SIGNAL_MODELS, **AUX_SIGNAL_MODELS}`），**同时更新 `evaluator.py:175-177`（`validate_signal`）与 `:332`（`append_signal`）校验 `ALL_JOB_SIGNAL_MODELS`**，而**保持 `SIGNAL_MODELS` 与 `ALL_SIGNAL_EVENTS` 严格冻结为 ADR-0021 的 9 个核心训练/终态事件**（并在 `monitor/__init__.py` 导出 `EVENT_MODEL_PULL_PROGRESS`、`ModelPullProgressSignal`、`ALL_JOB_SIGNAL_MODELS`）。`routes_ops.py:93-100` 的 `_collect_job_signals` 原样投影 `state/signals/{job_id}.jsonl` 中所有事件，无需修改 `routes_ops.py`。
  - `src/ftflow/runtime/model_pull_cli.py`（新建）：复用 M2-A `distill_cli.py:31-38` 单写无跨平面直连模式——调用 `core/model_pull.py`，按 `>= 0.5s`（对齐 `routes_ops.py:94,128` 与 `api/common.py:80` `LOG_POLL_SECONDS = 0.5` 轮询节拍）、`>= 1%`、文件切换边界或最终 `100%` 节流（跳过 `(bytes_done, files_done, current_file)` 未变化的 tick），对 `speed_bps`/`eta_s`/`percent` 执行 `math.isfinite` 校验并使用 `json.dumps(..., allow_nan=False)` 向 `sys.stdout` 输出脱敏单行 `[model-pull-progress] <json>`（意外异常与 `EXIT_RUNTIME=9` 收敛为非重试 `EXIT_SOURCE=4`）。
  - `worker.py:165-193,658,691`：由 `_run_with_restart`（`:658,691`）向 `_run_child` 传入 `signal_ctx=(root, job)`（保持参数可选以兼容旧测试）；`_run_child` 匹配 `[model-pull-progress] ` 前缀时：(a) **先**调用 `ws_settings.scrub_secrets` 脱敏**再** `json.loads`；(b) **白名单提取**仅限 `ModelPullProgressSignal` 载荷字段（显式丢弃 `seq`/`event`/`at`/`job_id`/`project`/`dedup_key`，严防子进程 stdout 覆盖 `evaluator.py:310` 信封字段）；(c) 截断/约束 `current_file` 长度 `<= 256`；(d) 以 `except (ValueError, OSError, FtwError)` 包裹 `monitor.append_signal`（信号写入失败绝不终止有效下载）；仅在 `files_done` 变化或 `percent == 100` 时落摘要行到 `job.log_path`，错误行与最终行照常脱敏写日志。
- **新建 `src/ftflow/api/routes_models.py` 并挂载 `src/ftflow/api/app.py:400-414`**：
  - `GET /api/projects/{name}/models/cache`：只读查询指定 `model_id` / `source`（缺省取工程 Spec 当前模型）及可选目录的缓存状态（调 `models.model_cache_info`；对 hub 来源校验安全 ID），输出脱敏 JSON。
  - `POST /api/projects/{name}/models/pull`：支持 `Idempotency-Key`（作用域 `f"model_pull:{name}"`，失败在 `except FtwError` / `except BaseException` 均显式调 `jobs.idempotency_release`）；对**生效的 `source`**（请求覆盖值 OR `project.yaml` `model.source`）执行严格白名单 `{"modelscope", "hf"}` 校验，**同时拒绝 `"local"` 与 `"http"` 并返回 HTTP `422`**；调用 `models.validate_strict_hub_id` 校验 `model_id`、调用 `models.validate_revision` 校验可选 `revision`（非法均返回 `422`）；正常返回 HTTP `202` + `{job_id, status, kind, sse_url}`，由 `service.start_detached(root, name, runner.KIND_MODEL_PULL, command, argv=argv)` 启动。

### D4：可扩展 `DatasetHubAdapter` Protocol 与 `OQ-03` 拍板归档

- **`OQ-03` 裁决（2026-12-27 用户拍板 A1）**：首批实现并启用 `modelscope` 与 `hf` 两个公开数据集平台；抽象统一 `DatasetHubAdapter` Protocol 与注册表，为 `opendatalab` 与 `kaggle` 预留元数据槽位（`available=False`），**零虚构接口、零虚构样本、零隐式外呼**。同期归档 `docs/spec/prd-v1.0.md` §13 `OQ-03`。
- **新建 `src/ftflow/agent/dataset_hub.py`（严格无环 DAG 叶子）**：
  - **禁止 `dataset_hub.py` import `search.py` 或 `collect.py`**；由 `dataset_hub.py` 统一定义并拥有 `LICENSE_DENY`、`LICENSE_ALLOW`、`LICENSE_UNKNOWN`、`normalize_license` 与 `is_denied_license`，再由 `search.py` 重导出、`collect.py` 直接 import（依赖方向：`dataset_hub.py` → `core/*`；`collect.py` → `dataset_hub.py`；`search.py` → `collect.py`、`dataset_hub.py`）。
  - 定义 `DatasetHubAdapter(Protocol)`（统一 `id`、`display_name`、`available`、`requires_token`、`note` 属性与 `search(query, options)`、`preview(dataset_id, options)`、`download(dataset_id, dest_dir, options)` 方法；选项用 frozen dataclass 保持 ≤ 5 参数）。
  - 所有远程请求统一调用 `models.validate_strict_hub_id` + `urllib.parse.quote(seg, safe="")` + 用户/上游 `models.validate_revision`，并复用 `core/model_pull.py` 的 `follow_redirects=False`、5 跳上限、裸 `hub.modelscope_domain` 补 `"https://"`、`(scheme.lower(), hostname.lower(), effective_port)` 跨源剥离 `Authorization` 与仅豁免 `settings.json` mirror origin（非 env-only `HF_ENDPOINT`/`MODELSCOPE_ENDPOINT`） helper。
  - 注册表包含 4 项：
    1. `ModelScopeDatasetAdapter`（`id="modelscope"`, `available=True`）：走 ModelScope REST API（注入 `HTTP_TRANSPORT`、`merged_hub_env`）完成检索、最多 20 行有界流式预览与安全下载。
    2. `HuggingFaceDatasetAdapter`（`id="hf"`, `available=True`）：检索走 `/api/datasets`；前 20 行预览优先走 datasets-server `/splits` + `/first-rows`（遇不支持或超时回退原始文件有界流式读取）；下载支持 JSONL / JSONL.GZ / JSON / CSV / XLSX，若仓库仅含 Parquet 则通过 datasets-server `/rows` 分页拉取 JSON 批次落盘（`length=100`、受 `MAX_PARQUET_ROWS = 50_000` 与 `options.max_bytes` 双上限约束，干净处理 HTTP `429`、上游 `truncated=True` 与空 splits；严守零 `pyarrow` / `datasets` 依赖！）。
    3. `PlannedSlotAdapter("opendatalab", available=False, ...)`：返回 `available=False` 与显式未接入说明；调用 `search` / `preview` / `download` 时抛 `FtwError(..., code=EXIT_CONFIG)`。
    4. `PlannedSlotAdapter("kaggle", available=False, ...)`：同上。
  - `list_adapters()` 输出供 `GET /api/datasets/hub/adapters` 与前端源切换器渲染；未知 adapter 返回明确 `EXIT_CONFIG`（HTTP `422`）。

### D5：归一化 `LICENSE_DENY`、兼容锁、`collect.py` 加固与一键导入 API

- **归一化许可证护栏**：
  - 在 `agent/dataset_hub.py` 定义（并由 `agent/search.py` 重导出）`LICENSE_DENY`、`LICENSE_ALLOW`、`LICENSE_UNKNOWN`、`normalize_license(raw: Any) -> list[str]` 与 `is_denied_license(raw: Any) -> tuple[bool, list[str]]`：支持字符串与 list/tuple SPDX 表达（如 `["mit", "cc-by-nc-4.0"]`、`CC BY-NC 4.0`、`gplv3`、`AGPLv3`、`CC_BY_NC_SA_4.0`、`proprietary`、`non commercial`）；内部按 `AND`、`OR`、`,`、`;` 与括号拆分复合 SPDX 字符串，保证经 `collect.yaml` 字符串往返仍 fail-closed。
  - `search.py:174,398` 向 `_score_license` 与 `is_denied_license` 直接传入原始 `candidate.get("license")`（**不得先 `str(...)` 强制强转**）；`search.search()` 排除命中项并记入 `excluded_deny`；`_collect_entry`（`search.py:482`）将 list/tuple 型许可证干净格式化为 `", ".join(...)`（避免写入 Python list repr）。
  - `collect.plan_collect()`（`:417-446`）与 `collect.collect_sources()`（`:780-837`）对任一命中 `LICENSE_DENY` 的条目 **fail-closed 抛 `FtwError(..., code=EXIT_CONFIG)`**（先拦截再拉取一字节）。
- **必须严守的既有兼容性锁**：
  1. **`source="huggingface"` 仍返 `422`**：`agent/tools.py:279` 与 `agent/search.py:52` 仅新增 `"hf"`（严禁加 `"huggingface"`），完整保护 `tests/test_api_data.py:253-258`。
  2. **`HF_NOTE` 含 `"HuggingFace"`**：`agent/search.py:59-62,420` 在 `source == "modelscope"` 时仍保留含 `"HuggingFace"` 子串的 `notes` 提示，完整保护 `tests/test_agent_search.py:230-239`。
  3. **`tests/test_agent_collect.py` 全部 monkeypatch 钩子保留**：完整保留 `collect._open_url`、`:SIZE_LIMIT_BYTES`、`:socket.getaddrinfo`、`:shutil.which`、`:_collect_http`、`:_local_source` 及 `test_collect_modelscope_without_cli_exits_4`（`:323-335`，其 `"owner/name"` 通过 `validate_strict_hub_id`）。
- **`src/ftflow/agent/collect.py` 加固**：
  - `SOURCE_TYPES`（`:56`）扩展为 `("local", "http", "modelscope", "hf")`；`_spec_from_entry()`（`:138-154`）补齐 `"hf"` 分支并对 `"hf"` 与 `"modelscope"` 的 `dataset_id` 调用 `models.validate_strict_hub_id`；`_cache_dir()` 补齐 `"hf"` 分支；`_collect_one()`（`:653`）将隐式 `else:` 改为显式 `elif spec.type == "hf":` / `elif spec.type == "modelscope":`。
  - `_read_cache()`（`:581-603`）：读取 `cache.json` 前先调用 `paths.assert_no_symlink_chain(index_path, cache_dir)`；在拼接 `cache_dir / relative` **之前**逐项拒绝空串、绝对路径、前导 `/`、`..`、`\`、`\x00`（防止 `cache_dir / "/etc/passwd"` 逃逸！），并对拼接结果校验 `paths.assert_no_symlink_chain(cache_dir / relative, cache_dir)`。
  - `_collect_modelscope()`（`:517-540`）：更新为向后兼容签名 `def _collect_modelscope(spec: SourceSpec, target: Path, *, limit: int = SIZE_LIMIT_BYTES, root: Path | None = None) -> None`，补充 `timeout=MODELSCOPE_TIMEOUT_S`（捕获 `subprocess.TimeoutExpired` 转为 `FtwError(..., code=EXIT_SOURCE)`）、`settings.merged_hub_env(root)`、`settings.scrub_secrets` 错误脱敏，以及落盘后目录总字节数校验（超过 `limit` 则清理 `target` 并退 `EXIT_APPROVAL`）。
- **`src/ftflow/api/routes_data.py` 增量路由**：
  - `GET /api/datasets/hub/adapters`：返回 `dataset_hub.list_adapters()`（4 项：`modelscope`/`hf` 可用、`opendatalab`/`kaggle` 为 `available=False` 占位）。
  - `GET /api/projects/{name}/datasets/hub/preview`（参数 `source`、`dataset_id`、`limit: int = Query(default=20, ge=1, le=20)`、`config`/`split` 可选）：调用 `models.validate_strict_hub_id`（以及若含 `revision` 则 `models.validate_revision`）、`source` 仅限已启用适配器、返回的许可证若命中 `LICENSE_DENY` 仍如实标记 `license_denied=True` 与禁用一键导入；所有文本字段经 `scrub_obj` 脱敏。
  - `POST /api/projects/{name}/datasets/hub/import`：
    - `Idempotency-Key` 作用域 `f"data:hub_import:{name}"`（失败必调 `jobs.idempotency_release`）。
    - R4 显式确认门：`confirm=true` 必传，否则 HTTP `409`（`EXIT_APPROVAL`）。
    - `LICENSE_DENY` 硬拦截：服务端二次拉取元数据校验，命中 deny 直接 HTTP `422`（绝不依赖前端禁用按钮！）。
    - **下载前忙碌快失败**：在下载到暂存临时目录**之前**先调用 `routes_data.py:282` 的 `_ensure_project_idle(root, name)`（区别于 `data_workbench.py:115` 的 `_ensure_idle`），避免忙碌工程先下载最多 2 GB 后才报 `409`。
    - **防死锁两阶段执行（对齐 `core/data_workbench.py:645-661`）**：
      - 先在工程外临时目录完成 adapter 下载与格式探测，确认大小与文件合法。
      - **阶段 1（持双锁 `(runner.project_lock(name), f"edit:{name}")`）**：再次调 `_ensure_project_idle(root, name)` → `importer.run_import(proj_dir, staged_file, fmt=..., options=ImportOptions(origin=...))`（自动保留旧版快照并登记来源）→ 软性 `profile.generate_profile(proj_dir)`（异常仅记告警不阻断）。
      - **阶段 2（释放双锁后！）**：调用 `data_workbench._run_phase2_rebuild`（绝不在持锁内调 `build_data.py` 导致同进程 `flock` 死锁！）重跑清洗切分与 R2 `audit.audit_overlaps`，清理临时目录并返回 `rows`、`snapshot`、`readiness`、`rebuilt`、`rebuild_error`、`leakage`、`audit_ref`。

### D6：前端组件、安全卫生与全部既有锚点保全

- 新建零 `import`、Node 22 原生可擦除 TS 语法的 `web/src/lib/m2b_helpers.ts`（进度百分比/速率/ETA 格式化、来源校验、许可证标签与 `LICENSE_DENY` 判断、适配器展示辅助函数）。
- `web/src/lib/api.ts` 增量导出：`fetchModelCache`、`startModelPull`、`fetchDatasetHubAdapters`、`previewDatasetHub`、`importDatasetHub`（复用既有 `streamJobEvents`，`api.ts:5161`；**绝不使用 `new EventSource`**）。
- 新建 `web/src/components/ModelPullCard.tsx`：接入 `ModelConfigPanel`（给 `ModelConfigPanelProps`（`web/src/components/ModelConfigPanel.tsx:39-48`）新增可选 `onOpenLog?: (jobId: string) => void` 并透传给 `<ModelPullCard />`，同时在 `web/src/App.tsx:1886,2051` 两处挂载点接线 `onOpenLog={handleOpenLog}`；按需在 `ModelCatalogModal` 显示缓存大小/修订与触发回调），展示双源（`modelscope` / `hf`）状态、拉取按钮、进度条/百分比/速率/ETA、`model.pull.progress` SSE 实时更新与结束后自动刷新「已缓存」；对 `source="local"` 显式说明「本地路径无需拉取」。
- 新建 `web/src/components/PublicDatasetPanel.tsx`：挂载于 `web/src/App.tsx` `#step-1` 内 `<SynthDataWizard />` 之后、`<div id="step-2">` 之前；含平台切换（`modelscope`、`hf` 可选；`opendatalab`、`kaggle` 标「规划中/未接入」禁用）、关键词检索、许可证过滤、`excluded_deny` 数量展示、前 20 行样本预览表、`LICENSE_DENY` 禁用导入按钮、R4 显式确认弹层（非 `window.confirm`）与一键导入回调 `onDataChanged`。
- **绝对卫生红线（`check_m1c` / `check_m1d` / `check_m1e` / `check_m2a`）**：
  - 全站 `web/src/**/*.tsx` 零 `#hex`、零 `rgb()/rgba()`、零 `hsl()/hsla()`（**注意：`check_m1e_eval_export.mjs:405-406` 直接扫描原文 `content` 而非去注释后的 `stripped`，连 `.tsx` 注释内也不得出现形如 `#...` 的十六进制字面量或 `rgb()`/`rgba()`**）、零 TS `any`、零 `dangerouslySetInnerHTML`、零 `window.confirm/alert/prompt`、零裸 `✓`/`✗`。
  - **全站 `web/src/**/*.tsx` 零外链 `<a href="https://...">`**（`check_m1e_eval_export.mjs:411-419` 仅允许 `href={`#step-`}`）——数据集或模型源地址一律渲染为可复制 `<code>` + 复制按钮！
  - 全站 `new EventSource` 严格仅 `web/src/lib/chat.ts:287` 保留 1 处（`check_m1d_monitoring.mjs:411-420`）。
  - `web/src/styles.css` 仅在末尾追加使用 CSS 主题令牌的新类名（`pull-*`、`hub-*`），非主题块零裸色值。
  - **逐字保留既有锚点**：
    - `ModelConfigPanel.tsx` 全部 16 项锚点（`check_m1c_data_selector.mjs:390-410`）：`parseDriftConflict`、`force_overwrite: true`、`newIdempotencyKey`、`PRESET_NOTE`、`disabled={isMps}`、`validateConfigDraft`、`saveProjectConfig`、`ModelCatalogModal`、`DriftConflictModal`、`mountedRef`、`onErrorRef`、`draft.method !== savedMeta.method`、`savedSpecOverride`、`effectiveSpec`、`specAtSaveRef`、`正在加载当前工程配置`。
    - `ModelCatalogModal.tsx` 全部 11 项锚点（`check_m1c_data_selector.mjs:360-375`）：`fetchModelCatalog`、`CATALOG_SERIES`、`filterCatalogModels`、`catalogTierLabel`、`validateConfigDraft`、`已缓存`、`maxLength={128}`、`mountedRef`、`onErrorRef`、`role="dialog"`、`aria-modal="true"`。
    - `App.tsx` `#step-1` 顺序：`<DataLabPanel`（`:1846`）< `<SynthDataWizard`（`:1870`）< `<PublicDatasetPanel` < `id="step-2"`（`:1884`）；`devSlice`（`:2050-2070`）内零 `<details>`；两处 `<ModelConfigPanel />`（`:1886,2051`）接线 `onOpenLog={handleOpenLog}` 不破 `check_m1c` 断言；JSX 自闭合计数精确保持 `<ExportDeployPanel />` = 1、`<DevExportCard />` = 2、`<PlaygroundPanel />` = 3、`<DataReports />` = 3、`<SynthDataWizard />` = 1。
- 新建 `web/scripts/check_m2b_hub.mjs` 并在前端门禁中跑通全部 10 项 `check_*.mjs`。

## 被否方案

- **引入 `huggingface_hub`、`pyarrow` 或 `datasets` 依赖**：会打破 `uv.lock`（35 包）冻结并引入 C++/Arrow 构建体积负担；改为 `httpx` REST 流式拉取 + datasets-server `/rows` 分页 JSON 批次。
- **直接把 `model.pull.progress` 加进 `evaluator.py:169` 的 `ALL_SIGNAL_EVENTS`**：会破坏既有 ADR-0021 契约锁 `tests/test_recovery.py:1503`（`== 9`）与 `tests/test_monitor.py:411`；改为保留 `ALL_SIGNAL_EVENTS` 冻结 9 项，在 `AUX_SIGNAL_MODELS` / `ALL_JOB_SIGNAL_MODELS` 注册 `model.pull.progress`。
- **在 `runtime/model_pull_cli.py` 内直接 import `ftflow.supervisor.monitor`**：会引入执行面到守护层的跨平面依赖（违背 `AGENTS.md §3.1`）；改为 stdout 节流输出 `[model-pull-progress] <json>` 由 `worker.py` 统一落盘。
- **为 `opendatalab` / `kaggle` 编写猜测式 REST 请求或返回假示例数据**：违反事实诚实准则（未核验 API/无 Token）；改为 `available=False` 元数据槽位并显式报错。
- **把搜索/导入参数中的 `"hf"` 放宽到 `"huggingface"`**：直接破坏 `tests/test_api_data.py:253-258` 的 `422` 契约锁；全链路统一规范值为 `"hf"`。
- **在 `POST /datasets/hub/import` 双锁内同步调用 `build_data.py`**：同进程重入 `project_lock` 必死锁；改为先持双锁做 `run_import` + soft `profile`，释放后再跑 Phase 2 重建与 R2 审计。
- **在 `PublicDatasetPanel.tsx` / `ModelPullCard.tsx` 放 `<a href="https://...">` 外链**：违反 `check_m1e_eval_export.mjs:411-419`；改为可复制 `<code>` + 复制按钮。
- **HTTP 客户端开启 `follow_redirects=True`**：可能在 302 跳转时向第三方 CDN 泄漏 `Authorization: Bearer` 或触发 SSRF 内网探测；改为手动最多 5 跳 + `(scheme.lower(), hostname.lower(), effective_port)` 跨源剥离鉴权 + 仅豁免显式 `settings.json` mirror origin 的私网 IP 校验。

## 后果与回滚

- **正面后果**：补齐 `REQ-ECO-002` 与 `REQ-ECO-003` 端到端闭环（双源缓存对齐容器 `HF_HOME`、零依赖断点安全原子拉取、0.5s/1% 节流实时进度 SSE、可扩展 `DatasetHubAdapter`、归一化 `LICENSE_DENY` 全链路拦截、前 20 行预览与防死锁一键导入、`collect.py` 加固）；同步归档 `OQ-03`；保持 `uv.lock` 35 包与全部既有兼容锁零破损。
- **兼容性影响**：
  - `tests/test_pull.py:96-104`（无 CLI 退 4）与 `:118-130`（仅支持 modelscope）因正式接入 `core/model_pull.py` 双源流式通道而在 Task 1 中**有意更新**为离线 `MockTransport` 用例；其余 `test_pull.py` 用例全部原样保留通过。
  - `ALL_SIGNAL_EVENTS` 保持 9 项，零破坏 `tests/test_recovery.py:1503` 与 `tests/test_monitor.py:411`。
  - `source="huggingface"` 仍返回 `422`；`HF_NOTE` 含 `"HuggingFace"`；`test_agent_collect.py` 全部 monkeypatch 钩子保留。
  - 全部 9 项既有 `web/scripts/check_*.mjs` 锚点零破坏，新增第 10 项 `check_m2b_hub.mjs`。
- **风险与遗留**：`opendatalab` / `kaggle` 真实拉取待后续获得官方文档与账号 Token 后作为独立 adapter 接入；大文件断点续传（HTTP Range）不在本 ADR 首版范围内（当前以同盘 staging + 原子交换保障不留残缺快照）；`REQ-ECO-004/005`（对话助手分流与深链）属后续 M2-C。
- **回滚**：按 Tasks 1–6 独立提交，任一任务可独立 `git revert`；无破坏性 SQLite schema 或 Canonical Spec 变更。

## 验收判据（GWT）

1. **`REQ-ECO-002`（统一双源缓存与模板 G1/G3）**：Given `<ws>/cache/models/<Org>--<Name>/snapshots/<rev>`、`<ws>/cache/hf/hub/models--<Org>--<Name>/snapshots/<rev>` 或 `<ws>/state/settings.json` 自定义 `cache_root`，When 调用 `models.resolve_snapshot`、`models.is_model_cached`、`models.model_cache_info` 以及生成物 `eval.py` / `serve/app.py` 的 `_resolve_model_path`，Then 按 `[configured_cache, ws_dir / "cache", ...env caches]` 去重顺序两趟 `require_config` 均正确命中、`_read_workspace_cache_root` 拒绝 `..`（含 `~` 开头）、拒绝相对路径逃逸 `ws_dir.resolve()` 且拒绝 `ws_dir`/`state`/`settings.json` 软链、4 个直放子目录全部保留、`tests/test_eval.py:627-682` 零 `verify.ABSOLUTE_PATH` 命中且无 `import ftflow`。
2. **`REQ-ECO-002`（零依赖流式拉取与安全防护）**：Given 离线 `MockTransport` 模拟 HF / ModelScope API，When 触发 `core/model_pull.py`（分别测试正常拉取、严格 hub ID 非法字符 `?`/`#`/`%`/`@`/`:`/`.`/`..`/多余斜杠、用户与上游返回非法 `revision`、裸 `hub.modelscope_domain` 补 `"https://"`、跨源 302 跳转、端口不一致 `http://127.0.0.1:8080` vs `:9999`、仅 env `HF_ENDPOINT`/`MODELSCOPE_ENDPOINT` 指向回环、`../` 路径穿越、符号链接、SHA-256 不匹配、缺 `config.json`、磁盘空间不足、含 Token 错误文本），Then 正常拉取原子落盘且触发进度回调；跨源跳转按 `(scheme, host, port)` 剥离 `Authorization`；非法 hub ID/`revision`、env-only 回环镜像、端口不匹配私网重定向、路径穿越、软链、校验失败、缺 `config.json` 与空间不足均 fail-closed 且不留半成品或泄露密钥；`test_pull.py` CLI 兼容路径与更新后的 `:96-104`/`:118-130` 均离线全绿。
3. **`REQ-ECO-002`（后台任务、SSE 信号与 API）**：Given 项目工程，When 调 `POST /api/projects/{name}/models/pull`（带 `Idempotency-Key`），Then 生效 `source` 为 `"local"` 或 `"http"`（请求覆盖或 `project.yaml`）均返 `422`；非法 `model_id`/`revision` 返 `422`；合法 `modelscope`/`hf` 返 `202`（`run_dir=None`、`NO_AUTO_RESTART_KINDS` 保护、不占 GPU 锁、`describe_for_kind` 按 `projects` 父级推导 `root`）；`model_pull_cli.py` 按 `>= 0.5s` / `>= 1%` / 文件边界 + `100%`（跳过未变化 tick）且经 `math.isfinite` 与 `allow_nan=False` 输出 `[model-pull-progress] <json>`；`worker.py` 从 `_run_with_restart` 传 `signal_ctx`、先脱敏再 `json.loads`、白名单过滤丢弃伪造 `seq`/`event`/`at`/`job_id`/`project`/`dedup_key`、截断 `current_file <= 256` 并捕获 `(ValueError, OSError, FtwError)` 后写入 `state/signals/{job_id}.jsonl`（`bytes_total`/`eta_s` 强制 `ge=0`），经 `GET /api/projects/{name}/jobs/{id}/events` 实时推送；`GET /api/projects/{name}/models/cache` 返回更新后的缓存态；`evaluator.py:175,332` 均校验 `ALL_JOB_SIGNAL_MODELS` 且 `tests/test_recovery.py:1503` 与 `tests/test_monitor.py:411` 保持全绿。
4. **`REQ-ECO-003`（`DatasetHubAdapter`、无环 DAG、`LICENSE_DENY` 归一化与 `collect.py` 加固）**：Given `dataset_hub.py` 不 import `search.py`/`collect.py` 且注册表含 `modelscope`/`hf` 可用与 `opendatalab`/`kaggle`（`available=False`）占位，When 执行搜索/预检/收集，Then `opendatalab`/`kaggle` 显式报错不造假数据；`CC BY-NC 4.0`、`gplv3`、list 型 SPDX 与复合 SPDX 字符串（`AND`/`OR`/`,`/`;`/括号，`collect.yaml` 往返）均被 `is_denied_license` 在 `search` 排除（`_collect_entry` 干净格式化 list 许可证）并在 `plan_collect`/`collect_sources` fail-closed 退 `EXIT_CONFIG=2`；`source="huggingface"` 仍返 `422`、`HF_NOTE` 仍含 `"HuggingFace"`；`collect._spec_from_entry` 严格校验 `"hf"`/`"modelscope"` hub ID、`_collect_one` 使用显式 `elif`、`_read_cache` 先校验 `index_path` 软链并在拼接前拒绝绝对/前导 `/`、`..`、`\` 与软链、`_collect_modelscope` 支持 `(spec, target, *, limit, root)` 并将 `TimeoutExpired` 转 `EXIT_SOURCE` 且超限清理 `target` 退 `EXIT_APPROVAL`，`tests/test_agent_collect.py` 全部 monkeypatch 测试全绿。
5. **`REQ-ECO-003`（20 行预览、Parquet-only 有界分页与防死锁一键导入 API）**：Given 离线 mock 的 HF（含 Parquet-only `/rows` 分页 `length=100`、`MAX_PARQUET_ROWS = 50_000`/`max_bytes` 上限、`429`/`truncated=True`/空 splits 处理）与 ModelScope 响应，When 调 `GET /api/datasets/hub/adapters`、`GET /api/projects/{name}/datasets/hub/preview?limit=20` 与 `POST /api/projects/{name}/datasets/hub/import`（缺 `confirm` 返 `409`、忙碌工程**下载前**即返 `409`、命中 `LICENSE_DENY` 返 `422`、合法 `confirm=true` + `Idempotency-Key`），Then 预览上限为 20 行且脱敏；一键导入先 `_ensure_project_idle` 快失败，再持双锁重检并完成 `run_import` 快照与 soft `profile`，释放双锁后再跑 Phase 2 重建与 R2 审计（无死锁、无密钥泄露、异常调 `idempotency_release`）。
6. **`REQ-ECO-002/003`（前端组件与全量门禁）**：Given 打开项目 `#step-1` 与 `#step-2`，When 使用 `ModelPullCard`（含 `ModelConfigPanelProps.onOpenLog` 经 `App.tsx:1886,2051` 透传 `handleOpenLog`）拉取模型并看到实时进度/速率/ETA 与自动「已缓存」，并使用 `PublicDatasetPanel` 搜索/过滤/预览前 20 行/R4 确认一键导入，Then 零外链 `<a href>`、零 `new EventSource`（`chat.ts:287` 除外）、零裸色值（含 `.tsx` 注释内零 hex-like `#...`）/TS `any`/`window.confirm`/裸 `✓`/`✗`，全部锚点完好，`pnpm -C web build`、全部 **10 项** `web/scripts/check_*.mjs`、`uv run ruff check .`、`uv run mypy`、`bash scripts/fitness_check.sh` 与 `uv run pytest`（除已知 VM 基线外）全部通过。
