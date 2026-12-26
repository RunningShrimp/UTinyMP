REQ: REQ-DATA-201, REQ-DATA-202, REQ-DATA-203, REQ-DATA-204, REQ-SEL-101, REQ-SEL-102

# ADR-0026 M1-C 数据工作台、Excel 多 Sheet 导入与可视化选型配置

- 状态：已接受（2026-12-26）
- 决策者：rs + AI 审查
- 影响范围：`pyproject.toml`、`uv.lock`、`src/ftflow/core/{importer,tutorial,audit,data_workbench,selector,models,drift,generator,lifecycle}.py`（`data_workbench.py` 新建）、`src/ftflow/api/{routes_data,routes_projects}.py`、`tests/{test_import,test_tutorial,test_api_onboarding,test_api_actions,test_audit_report,test_data_workbench,test_api_data_workbench,test_selector,test_models_cache,test_drift,test_generator,test_api_recommend,test_api_config}.py`（`test_data_workbench.py`、`test_api_data_workbench.py`、`test_models_cache.py`、`test_api_config.py` 新建）、`web/src/{App.tsx,styles.css}`、`web/src/lib/{api,m1c_helpers}.ts`（后者新建）、`web/src/components/{NewProjectModal,DataLabPanel,ModelConfigPanel,ModelCatalogModal,DriftConflictModal,HomeView}.tsx`（中间四者新建）、`web/scripts/check_m1c_data_selector.mjs`（新建）
- 相关：`docs/spec/prd-v1.0.md`（`REQ-DATA-201~204`、`REQ-SEL-101~102`、`OQ-02`）、`docs/adr/0015-spec-task-brief-extension.md`、`docs/adr/0017-generation-edit-loop.md`、`docs/adr/0018-build-data-split-strategy.md`、`docs/adr/0021-unified-error-codes-and-exec-events.md`、`docs/adr/0022-web-novice-onboarding-and-playground.md`、`docs/adr/0024-m1a-runtime-and-ui-hardening.md`、`docs/adr/0025-m1b-onboarding-settings-doctor-lifecycle.md`；`AGENTS.md` §1.1、§2.1 #4、§2.3、§2.4、§2.6（R1/R2/R4/R6/R7/R11）、§3.1–§3.6、§4 #2、§6.0、§6.7 #2/#6

## 背景

M1-B（ADR-0025）补齐了设置中心、体检、生命周期与 5 步自然主线，但面向零 CLI 用户的「准备数据（第 1 步）」与「选型配置（第 2 步）」仍存在以下结构性断点：

1. **不支持 Excel（`.xlsx`）与模板/示例加载（`REQ-DATA-201`、`OQ-02`）**：`src/ftflow/core/importer.py:39` 的 `SUPPORTED_FORMATS` 仅含 `("jsonl", "json", "csv")`；`src/ftflow/api/routes_data.py:49,104,165` 与 `web/src/components/NewProjectModal.tsx:20,539` 仅放行 `.jsonl/.json/.csv`；`importer._validate_text_stream`（`importer.py:337`）拒绝二进制空字节，无法直接读取 `.xlsx` ZIP 容器。`importer._find_registered`（`importer.py:764-774`）未校验 `item.get("id") == "raw"` 且无 `sheet` 字段，切换 Sheet 或编辑后重新加载旧来源会误判为 `status="duplicate"`。`_stream_import_rows`（`importer.py:875-876`）记录 `rejected_samples` 时只写 `line` 与 `reason`，未保留坏行原文预览。同时缺少标准数据模板下载与向已有工程加载内置示例的接口。
2. **极小样本静默构建并触发晦涩退出码 11（`REQ-DATA-204`）**：`templates/project/build_data.py.tpl:291,308` 在 `total < 3` 时按旧切分逻辑产出空分片（`tests/test_build_data_split.py:129-142` 已锁定该历史行为）；但 Web 导入接口与 `POST /api/projects/{name}/runs`（`src/ftflow/api/routes_projects.py:400-445`）均未在构建前提示样本过少或拦截 `< 3` 行构建，用户直到后续 R2 审计阶段才看到退出码 11。
3. **缺少浏览器内数据工作台与全球化 R2 去重（`REQ-DATA-202`、`REQ-DATA-203`）**：`GET /api/projects/{name}/reports`（`routes_data.py:492-498`）仅返回 `leakage` 与 `evaluation`，未暴露 `reports/profile.json`、`datasets/source/import.json` 与 `rejects.jsonl` 统计。`src/ftflow/core/audit.py:21,278,303` 将重叠结果硬截断在 `MAX_OVERLAPS = 50`，且未向外部暴露公开的 `Prompt`/倒排索引与全量比对接口。平台缺少在线分页抽样、单行编辑/删除及自动保留 `test` 集的全局去重能力，同时 `POST /api/projects/{name}/data/import`（`routes_data.py:556-631`）未加工程锁与活跃任务守卫。
4. **选型候选单一、MPS 硬锁 `<=1B` 且存在 QLoRA 备选 bug（`REQ-SEL-101`）**：`src/ftflow/core/selector.py:122-133` 的 `DEFAULT_CANDIDATES` 仅含 Qwen2.5/Qwen3；`MPS_MAX_BASE_B = 1.0`（`selector.py:76`）在 24 GB Apple Silicon 上把可用 LoRA 上限压死在 1B；`selector._alternatives`（`selector.py:526-546`）未接收 `profile`，在 MPS 上当主推为 `lora` 且 QLoRA 算式小于预算时仍会推荐 `method="qlora"` 备选（与 R2④ `bitsandbytes 无 MPS 后端` 矛盾）。`selector._method_of`（`selector.py:319-331`）未在 MPS 上禁止 `full`。`src/ftflow/core/models.py` 缺少无副作用的本地缓存检测接口，且推荐卡缺少预估耗时、白话解释与「速度/平衡/效果」预设档位。
5. **无法从 Web 可视化写回配置并检测配方漂移（`REQ-SEL-102`）**：`src/ftflow/core/spec.py` 已定义 `model.id`、`training.steps[0].{method,precision,lora}`、`training.efficiency`、`training.hyperparameters`、`training.backend_options`、`training.target`，但 Web 仅能通过 `POST /api/projects/{name}/recommend/apply` 一键套用主推，不能切换备选模型、手填任意模型 ID、选预设档位或微调超参。`src/ftflow/core/drift.py:124-150` 的 `_recipe_drift()` 未覆盖 `lora_rank`、`lora_alpha`、`bf16`、`fp16`、`enable_liger_kernel`、`flash_attn`、`packing` 7 个配方键。
6. **前端既有守卫密集**：`web/scripts/check_m1a_fixes.mjs` 锁定了 `RecommendCard.tsx`（9 项锚点）与 `NewProjectModal.tsx`（`toApiProjectMethod(`、`<option value="auto">`）；`web/scripts/check_m1b_onboarding.mjs` 递归扫描 `web/src/**/*.tsx` 禁含 `/#[0-9a-fA-F]{3,8}\b/` 与 `/rgba?\(/`，扫描 `App.tsx` 禁含裸 `✓`/`✗` 与 `any`，校验 `DataReports.tsx:148` 文本与 `styles.css` 主题块外纯令牌约束。

## 决策

```mermaid
flowchart TB
    subgraph Web["Web 控制面 (web/src/)"]
        NPM["NewProjectModal.tsx (xlsx + Sheet)"]
        DLP["DataLabPanel.tsx (sibling of DataReports)"]
        MCP["ModelConfigPanel.tsx / ModelCatalogModal.tsx / DriftConflictModal.tsx"]
        HLP["lib/m1c_helpers.ts (zero-import)"]
    end
    subgraph API["FastAPI 路由层 (src/ftflow/api/)"]
        RD["routes_data.py (upload/preview/templates/tutorial/workbench)"]
        RP["routes_projects.py (models/catalog, recommend, config, runs guard)"]
    end
    subgraph Core["领域核心 (src/ftflow/core/)"]
        IMP["importer.py (openpyxl + zip/XXE + ImportOptions + readiness)"]
        TUT["tutorial.py (shared tutorial asset loader)"]
        AUD["audit.py (public Prompt / PromptIndex / find_all_overlaps)"]
        DWB["data_workbench.py (snapshot -> atomic replace -> unlock -> rebuild/audit)"]
        SEL["selector.py (MODEL_CATALOG + MPS LoRA budget + _alternatives fix)"]
        MOD["models.py (is_model_cached catching FtwError)"]
        DRF["drift.py (_recipe_drift +7 keys)"]
        GEN["generator.py (apply_visual_config + combined drift check)"]
        EDT["edits.py (apply_regeneration + baseline/adopted cleanup)"]
    end
    subgraph Data["工程磁盘与锁"]
        RAW["datasets/source/raw.jsonl + vNNN snapshots + sources.lock"]
        VAL["datasets/validated/test.jsonl (R2 read-only)"]
        REC["project.yaml + train/recipe.yaml + recipes/llamafactory_sft.yaml"]
        LCK["locks.acquire (non-reentrant flock)"]
    end

    NPM & DLP --> RD
    MCP --> RP
    NPM & DLP & MCP --> HLP
    RD --> IMP & TUT & DWB
    RP --> SEL & MOD & GEN & IMP
    DWB --> AUD & IMP & LCK & RAW & VAL
    GEN --> DRF & EDT & REC
    MOD -. "read-only effective_cache_root" .-> Core
```

*图 1：M1-C 数据工作台、安全 Excel 导入与可视化选型配置架构边界（触发：`REQ-DATA-201~204`、`REQ-SEL-101~102`、`OQ-02` / `ADR-0026`）*

### 决策 1：R4 `openpyxl` 依赖、Zip-Bomb/XXE 防御与多 Sheet `OQ-02`（`REQ-DATA-201`）

- **依赖引入与类型方案（`AGENTS.md §2.1 #4`、`§2.6 R4`）**：
  - 本 ADR 批准在 Task 1 向 `pyproject.toml` `[project.dependencies]` 新增 `"openpyxl>=3.1.5,<4"`（PyPI 实测 `3.1.5`，`requires-python >= 3.8`，唯一传递依赖 `et-xmlfile`），并同步更新 `uv.lock`。
  - 在 `[dependency-groups].dev` 新增 `"types-openpyxl>=3.1.5,<4"`（PyPI 实测 `3.1.5.20261223`，`requires-python >= 3.10`，无传递依赖），与仓库既有 `types-PyYAML>=6.0` 口径一致，不在 `[tool.mypy]` 添加全局 `ignore_missing_imports`。
  - 前端零新增 npm 依赖（`web/package.json` 与 `web/pnpm-lock.yaml` 不变）。
  - Task 0 不执行 `uv add`/`uv lock`；依赖变更仅在 Task 1 实施。
- **ZIP 容器安全预检（绕过 `_validate_text_stream`）**：
  - 对 `resolved_fmt == "xlsx"` 的文件，跳过文本流 UTF-8/空字节检查 `_validate_text_stream`（`importer.py:337`），改为先执行 `_validate_xlsx_archive(path)`，全部通过后才允许调用 `openpyxl.load_workbook(path, read_only=True, data_only=True)`。
  - `_validate_xlsx_archive` 硬性规则（任一命中即抛 `FtwError(..., code=EXIT_PARSE)`）：
    1. `zipfile.is_zipfile(path)` 为假直接拒绝（防伪造扩展名）。
    2. 成员路径不得包含 `..`、不得为绝对路径（`/` 或盘符前缀）、不得含 `\` 或 `\x00`。
    3. 按 Unix external_attr 高 16 位 `(info.external_attr >> 16) & 0o170000 == 0o120000` 拒绝符号链接成员。
    4. 拒绝含宏文件：成员路径（casefold）匹配 `vbaProject.bin` 或后缀 `.xlm`。
    5. 成员总数上限 `XLSX_MAX_MEMBERS = 1000`；解压总字节上限 `XLSX_MAX_UNCOMPRESSED_BYTES = 150 * 1024 * 1024`（150 MiB）。
    6. 压缩比炸弹检查：对 `info.file_size > XLSX_RATIO_FLOOR_BYTES`（`4096` 字节）的成员，若 `info.compress_size == 0` 或 `info.file_size / info.compress_size > XLSX_MAX_COMPRESSION_RATIO`（`100`）立即拒绝。
    7. XXE 流式扫描：分块流式读取所有 `.xml` 与 `.rels` 成员（携带重叠尾部防跨块切词），大小写不敏感拦截 `b"<!doctype"` 与 `b"<!entity"`。
- **安全读取与边界上限**：
  - 工作簿读取必须在 `try ... finally: wb.close()` 中释放句柄，使用 `read_only=True, data_only=True`。
  - 维度上限：`XLSX_MAX_SHEETS = 50`、`XLSX_MAX_COLUMNS = 128`、`XLSX_MAX_ROWS = 200_000`、`XLSX_MAX_CELL_BYTES = 1024 * 1024`（1 MiB/单元格）。
  - 标量转文本：公式求值结果与数字/布尔/日期/时间统一规范转为 `str`（`None` → `""`，`bool` → `"true"`/`"false"`，`datetime`/`date` → `.isoformat()`，其余 `float` 去无意义 `.0` 仅当 `value.is_integer()` 后 `str(int(value))`，其余 `str(value)`）。
  - 精确 1-based Excel 行号：流式迭代 `.xlsx` 时产出 `(excel_row_number, row_dict)`（跳过全空行但保留原始 Excel 行号），确保 `rejected_samples[].line` 严格对应 Excel 中的真实行号（表头为第 1 行，数据自第 2 行起）。
- **多 Sheet 策略（裁决 `OQ-02`）**：
  - 默认策略：未传 `sheet` 时自动选中**首个非空 Sheet**（跳过完全无数据行的封面/空白页；全部为空时回退首个 Sheet 并报可理解警告）。
  - 交互切换：预览响应新增 `sheets: list[dict[str, Any]]`（`{name, estimated_rows, is_empty}`）与 `selected_sheet: str | None`；新增 `GET /api/projects/{name}/data/uploads/{upload_id}/preview?sheet=<name>` 对已暂存的上传文件按指定 Sheet 重新采样预览，**保持既有单数上传端点 `POST /api/projects/{name}/data/upload` 契约完全不变**。
  - `DataImportRequest` 扩展 `format: Literal["jsonl", "json", "csv", "xlsx"] | None = None` 与 `sheet: str | None = None`。
- **`ImportOptions` 收口与 `_find_registered` 修复**：
  - `importer.run_import` 现有 5 个参数（`importer.py:973-980`），禁止追加第 6 个裸参数（`AGENTS.md §4 #2`）。新增冻结数据类 `ImportOptions(mapping: Mapping[str, str] | None = None, origin: str | None = None, sheet: str | None = None)`，签名收敛为 `run_import(project_dir: Path, source: Path, fmt: str | None = None, *, options: ImportOptions | None = None) -> dict[str, Any]`（4 参数），同步更新全仓调用点（`src/ftflow/core/tutorial.py:94`、`src/ftflow/api/routes_data.py:604`、`tests/test_tutorial.py:51`、`tests/test_import.py:534,563,571,597,601`）。
  - `preview_upload(path, *, fmt=None, max_rows=PREVIEW_DEFAULT_MAX_ROWS, sheet=None)` 保持 4 参数（`<= 5`）。
  - 修复 `_find_registered(project_dir, digest, mapping=None, *, sheet=None)`（`importer.py:764-774`）：判重条件同时满足 `item.get("id") == "raw"`、`item.get("sha256") == digest`、`item.get("mapping") == mapping`、`item.get("sheet") == sheet`。避免切换 Sheet 或编辑 `raw.jsonl` 后重新加载旧来源/历史快照时误判 `status="duplicate"`，同时完整保留 `tests/test_import.py:161-175` 与 `563-579` 的连续同源同映射判重契约。
- **坏行原文预览**：
  - `_stream_import_rows`（`importer.py:857-882`）在 `rejected_samples`（最多 20 条）中除 `line` 与 `reason` 外新增截断后的 `"raw"` 字段（经 `_truncate_preview_value` 截断），保持 `"rejected": int` 与既有键名不变。
- **标准模板下载与向当前工程加载示例**：
  - 新增 `GET /api/data/templates/{fmt}`（`fmt ∈ {"csv", "jsonl", "xlsx"}`，其余返 `422`），返回含 `prompt`、`response`、`system` 三列的中文客服示例模板字节流（`Content-Disposition: attachment`；`xlsx` 用 `openpyxl.Workbook` 动态生成，零二进制模板入库）。
  - 新增 `POST /api/projects/{name}/data/sample/tutorial`（强制 `Idempotency-Key`），在 `src/ftflow/core/tutorial.py` 暴露公共函数 `load_tutorial_bytes()` 复用 `src/ftflow/core/assets/tutorial/raw.jsonl`（20 行、4,520 字节、SHA-256 `468a83ea16b7f70970f19fb6bb14eaec8d1c5f48514357700e92b8afc107fe61`），绝不修改 `templates/project/*`（保持 `template_hash()` 为 `ab139ca29442b1bf`）或 `raw.jsonl` 源文件。

### 决策 2：低样本就绪度评估且保持 `build_data.py.tpl` 不变（`REQ-DATA-204`）

- **冻结生成物模板**：严禁修改 `templates/project/build_data.py.tpl`，确保 `paths.template_hash()`（`ab139ca29442b1bf`）逐位不变，且 `tests/test_build_data_split.py:129-142` 的历史切分逐字节黄金比对不受影响。
- **导入层不阻断小样本**：`importer.run_import` 与 `POST /api/projects/{name}/data/import` 继续允许导入 1–2 行样本（保护 `tests/test_import.py` 与 `tests/test_api_onboarding.py:277,301`），仅在导入报告、预览、`/data/import` 响应与 `/reports` 中附带结构化 `readiness` 对象：
  - 阈值常量：`READINESS_MIN_ROWS = 3`、`READINESS_RECOMMENDED_ROWS = 20`。
  - `< 3` 行：`{"status": "blocked", "rows": n, "min_required": 3, "recommended_min": 20, "message": "...", "advice": "..."}`（明确提示无法切分 train/valid/test 并给出最小 3 条/推荐 20+ 条建议）。
  - `3..19` 行：`status: "low"`（允许构建，提示验证集与测试集样本偏少、评测波动大）。
  - `>= 20` 行：`status: "ready"`。
- **构建前守卫（`POST /api/projects/{name}/runs`）**：
  - 在 `routes_projects.py:start_run`（`kind == "data.build"`）执行前置流式非空行计数（最多读到第 3 条非空行即停止，O(1) 内存）。
  - **仅当 `datasets/source/raw.jsonl` 文件存在且有效非空行数 `< 3` 时**，拒绝启动并返回 HTTP `422`（`code=EXIT_QUALITY_GATE` / `5`，附 `readiness` 与中文建议，释放幂等认领）。
  - 若 `raw.jsonl` 不存在，放行至原有 `describe_build` / `start_detached` 路径（完整保留 `tests/test_api_actions.py:19-56,148,317` 对空骨架工程 mock `start_detached` 的测试契约）。

### 决策 3：数据工作台、非重入锁释放顺序与全局 R2 自动去重（`REQ-DATA-202`, `REQ-DATA-203`）

- **`core/audit.py` 公开化与无截断比对**：
  - 保留 `MAX_OVERLAPS = 50` 供既有 `audit_overlaps()` 报告语义不变。
  - 公开无截断复用接口：`Prompt`（已有）、`build_prompt(row: dict[str, Any]) -> Prompt`、`compare_prompts(left: Prompt, right: Prompt) -> tuple[str, float] | None`、`PromptIndex`（封装 `_PromptIndex`）、`find_all_overlaps(splits: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]`（**不受 `MAX_OVERLAPS = 50` 截断**）。
- **新建 `src/ftflow/core/data_workbench.py`（零反向依赖）**：
  - 仅依赖标准库与 `ftflow.core.{audit, errors, importer, jobs, lifecycle, locks, paths, profile, runner, spec}`（通过 `scripts/fitness_check.sh`）。
  - 暴露核心 API（全部 `<= 5` 参数）：
    - `read_workbench_reports(project_dir: Path) -> dict[str, Any]`
    - `list_samples(project_dir: Path, *, offset: int = 0, limit: int = 20, query: str = "", split: str = "raw") -> dict[str, Any]`（`validated/test.jsonl` 等分片严格只读预览）
    - `list_overlap_conflicts(project_dir: Path, *, limit: int = 200) -> dict[str, Any]`（调用 `audit.find_all_overlaps`，将冲突 prompt 反查回 `raw.jsonl` 1-based 行号供前端精准定位）
    - `edit_sample_row(root: Path, name: str, edit: SampleEdit) -> dict[str, Any]`
    - `delete_sample_rows(root: Path, name: str, row_indices: Sequence[int], *, options: MutationOptions | None = None) -> dict[str, Any]`
    - `auto_dedupe_project(root: Path, name: str, *, options: MutationOptions | None = None) -> dict[str, Any]`
  - 将 `lifecycle._append_project_audit`（`lifecycle.py:164`）公开为 `lifecycle.append_project_audit` 供 `data_workbench.py` 复用，杜绝重复代码（`AGENTS.md §4 #8`）。
- **不可变版本快照与原子替换**：
  - 每次编辑、删除或去重写入前必须通过 `lifecycle.assert_no_symlink_chain` 校验目标与祖先链，先调用 `importer.snapshot_raw(project_dir)` 留存 `datasets/source/vNNN/raw.jsonl`，再以同目录临时文件 + `flush` + `os.fsync` + `os.replace` 原子覆盖 `datasets/source/raw.jsonl`，同步更新 `sources.lock`（旧条目归档为 `raw_vNNN`，新条目保留 `origin` 与最新 `sha256`/`rows`/`size`）、重建 `reports/profile.json` 与 `reports/generation.md`，并追加只增审计记录 `agent/audit/<name>.jsonl`（`AGENTS.md §6.7 #6`）。
- **CRITICAL 非重入锁释放顺序（防自死锁）**：
  - `runner.execute`（`runner.py:1266`）内部会申请 `locks.acquire(root, lock_resources(kind, name, settings.gpu))`，其中必含 `runner.project_lock(name)`（`f"project-{name}"`）；而 `locks.py` 的 `fcntl.flock` 在同进程新 fd 上是非重入的（会直接报 errno 35 / 退码 17）。
  - 所有变更操作严格按两阶段执行：
    1. **持锁写入阶段**：`with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):` → 校验 `not jobs.active_project_jobs(root, name)`（非空抛 `EXIT_CONCURRENT=17` → `409`）→ 快照 `vNNN` → 原子写 `raw.jsonl` → 更新 `sources.lock` → 重建 `profile.json` → 追加 `agent/audit/<name>.jsonl`。
    2. **释放双锁（退出 `with` 块）后** → 若 `rebuild=True` 且 `raw.jsonl` 有效行数 `>= 3` 且 `build_data.py` 存在，再调用 `runner.execute(...)` 跑 `data.build` 并执行 `audit.audit_overlaps(project_dir, require_splits=True)` 写回 `reports/leakage.json`；若变更后行数 `< 3`，跳过 `build_data.py` 并返回 `readiness.status="blocked"` 与中文提示。
  - **严禁在持有 `project_lock(name)` 期间调用 `runner.execute`**。
  - 同步为 `POST /api/projects/{name}/data/import` 与 `POST /api/projects/{name}/data/sample/tutorial` 补齐 `(runner.project_lock(name), f"edit:{name}")` 双锁与 `jobs.active_project_jobs(root, name)` 活跃任务守卫（退码 17 → `409`）。
- **全局聚类 R2 自动去重**：
  - 在 `datasets/source/raw.jsonl` **全量行**上用 `audit.build_prompt` + `PromptIndex` + 并查集（Union-Find）构建重复簇（规则与 `audit.compare_prompts` 一致：精确归一、标点变体精确或 8-gram Jaccard `>= 0.8`、短文本词集兜底）。全局聚类可防止仅按旧分片删重后，同簇重复样本在下次 `build_data.py` 重洗切分时再次分落 `train` 与 `test` 导致复发泄漏。
  - 簇内代表行保留优先级：`datasets/validated/test.jsonl` 精确归一命中 > `datasets/validated/valid.jsonl` 精确归一命中 > `raw.jsonl` 最早 1-based 行号。空 prompt 行不参与聚类、原样保留（交给 R2 `_unextractable_reasons` fail-closed 检测）。
  - **严禁修改 `datasets/validated/test.jsonl`**（R2 只读隔离）。
  - R4 审批门：`delete_sample_rows` 与 `auto_dedupe_project` 当 `confirm=False` 时抛 `EXIT_APPROVAL=6` → HTTP `409`（`urn:ftflow:error:approval-required`）。
- **向后兼容扩展 `GET /api/projects/{name}/reports`**：
  - 保留既有 `leakage` 与 `evaluation` 键，增量返回 `profile`、`import_report`、`data_quality`、`rejects_count`、`readiness`。

### 决策 4：五系列模型目录、`is_model_cached`、MPS 上限放开与 `_alternatives()` Bug 修复（`REQ-SEL-101`）

- **保留 `DEFAULT_CANDIDATES` 自动推荐基线**：
  - `selector.DEFAULT_CANDIDATES`（`selector.py:122-133`：Qwen2.5/Qwen3，`Qwen/Qwen3-4B` 在 4B 档排首位）保持原样不动，确保既有默认自动选型测试（`tests/test_selector.py:170`、`tests/test_api_recommend.py:51`、`tests/test_cli_select.py:51`）零破坏。
- **新增 5 系列 `CatalogModel` 与 `MODEL_CATALOG`**：
  - 覆盖 **Qwen、DeepSeek、Llama、Gemma、GLM** 五个主流开源系列（按 `tier`: `"lite" | "balanced" | "high"` 分级），字段包含 `id`、`hf_id`、`series`、`family`、`params_b`、`tier`、`download_gb`、`min_vram_lora_gb`、`min_vram_qlora_gb`、`chinese_score`（1–5 评分/标签）、`summary`、`tags`。
  - **显式分离 UI 筛选维度 `series` 与架构维度 `family`**：`series` 取值 `"Qwen" | "DeepSeek" | "Llama" | "Gemma" | "GLM"` 供目录筛选；`LIGER_FAMILIES` 保持 `("Qwen2.5", "Qwen3")`，**严格把 `GLM` 排除在 `LIGER_FAMILIES` 之外**，防止误开不支持的 Liger kernel。
  - **严守 `scripts/fitness_check.sh`**：`src/ftflow/core/selector.py` 内不得出现引擎字面量 `"llamafactory"` 或 `"unsloth"`。
- **放开 `MPS_MAX_BASE_B = 1.0` 并修复两处 MPS 守卫**：
  - 将 `MPS_MAX_BASE_B: float | None = None`（解除 `1.0B` 硬锁，改为完全由 `memory_gb * 0.6` 统一内存预算决定 LoRA 可行性；例如 24 GB M4 预算 `14.4 GB` 可推荐 4B `10.0 GB` / 6B `14.0 GB`，拒 7B `16.0 GB`）；保留 `SMOKE_MAX_BASE_B = 1.0` 仅在 `brief.goal` 含 `"冒烟"` 时生效。
  - `_mps_notes`（`selector.py:558-570`）保留子串 `"无 MPS 后端"`（兼容 `tests/test_selector.py:122,124`），将文案中的 `且基座 ≤1B` 更新为 `（按统一内存×0.6 预算筛选）`；同步更新 `_pick_candidate`（`selector.py:300`）超出预算提示。
  - `_method_of`（`selector.py:319-331`）显式增加 `profile.accelerator != "mps"` 条件，禁止在 MPS（即使 64 GB+ 统一内存）上推荐 `full` 或 `qlora`，确保 MPS 仅产出 `lora`。
  - **修复潜伏 Bug `_alternatives`（`selector.py:526-546`）**：签名改为 `_alternatives(pick, kept, budget, choice, profile)`（精确 5 参数），当 `profile.accelerator == "mps"` 时禁止追加 `method="qlora"` 备选。
- **纯确定性解释、耗时与预设档位（`selector.py` 保持 100% 纯函数、无 IO）**：
  - 新增 `estimate_duration_minutes(params_b, method, sample_count, epochs, accelerator)`、`plain_explanation(choice, profile, sample_count)` 与 `preset_configs(choice, profile, sample_count)`。
  - 预设三档 `speed`（速度优先）/ `balanced`（平衡）/ `quality`（效果优先）仅调整 `method`（MPS 上仍锁 `lora`）、`epochs`、`cutoff_len`、`lora_rank`/`lora_alpha`、`lr` 与效率开关，**绝不偷偷替换 `model.id`**。
- **只读缓存探测（`src/ftflow/core/models.py`）**：
  - 新增 `is_model_cached(root: Path, model_id: str, *, hf_id: str | None = None) -> bool`：先尝试 `settings.effective_cache_root(root)`（**捕获 `FtwError` 兜底为 `None`**，避免损坏的 `settings.json` 弄崩只读模型目录接口），再复用 `resolve_snapshot` 探测 ModelScope（含平台 pull 缓存与 `~/.cache/modelscope`）及可选 `hf_id` 对应的 HF 缓存；零文件系统副作用，确保 `selector.py` 保持纯函数无 IO。

### 决策 5：漂移安全的可视化配置写回（`REQ-SEL-102`）

- **零 Schema 变更**：不修改 `src/ftflow/core/spec.py` 或 `tests/golden/project_schema.json`；所需全部字段（`model.{id,source}`、`training.steps[0].{method,precision,lora}`、`training.efficiency`、`training.target`、`training.hyperparameters`、`training.backend_options`）均已存在。
- **保留 `/recommend/apply` 兼容性**：不修改 `generator.apply_recommendation()` 语义，也不为 `POST /api/projects/{name}/recommend/apply` 添加响应缓存式幂等（保护 `tests/test_generator.py:435` 与 `tests/test_api_recommend.py:101-108`「同值重放返回空 `changes`」断言）。
- **新增 `PUT /api/projects/{name}/config`**：
  - 强制 `Idempotency-Key`（scope `f"config:update:{name}"`），严格 Pydantic 请求模型与数值边界（`epochs ∈ [1, 20]`、`lr ∈ [1e-7, 1e-2]`、`batch_size ∈ [1, 64]`、`grad_accum ∈ [1, 128]`、`cutoff_len ∈ [128, 8192]` 且 64/128 对齐校验、`lora_rank ∈ [1, 256]`、`lora_alpha ∈ [1, 512]`、`warmup_ratio ∈ [0.0, 0.5]`、`model_source ∈ {"modelscope", "hf", "local", "http"}`）。
  - 硬件与运行守卫：当解析出的目标硬件 `accelerator == "mps"` 且请求 `method == "qlora"` 时返回 HTTP `422`（`code=EXIT_CONFIG`）；R1/R6 检查 `jobs.active_project_jobs(root, name)`，活跃时返回 HTTP `409`（`code=EXIT_CONCURRENT=17`）。
- **扩展 `drift._recipe_drift()`（`src/ftflow/core/drift.py:124-150`）**：
  - 除既有 `SPEC_PARAM_MAP` 与 `finetuning_type`/`quantization_bit` 外，增量检测 7 个键：
    - `lora_rank` → `/training/steps/0/lora/rank`
    - `lora_alpha` → `/training/steps/0/lora/alpha`
    - `bf16` → `/training/steps/0/precision`
    - `fp16` → `/training/steps/0/precision`
    - `enable_liger_kernel` → `/training/efficiency/liger`
    - `flash_attn` → `/training/efficiency/flash_attn`
    - `packing` → `/training/efficiency/packing`
  - 缺失键在双方均视为 `None`（与 `SPEC_PARAM_MAP` 同口径），使未开启这些开关且默认 LoRA `16/32` 的旧工程产生**零假漂移**（保护 `tests/test_drift.py:186-229`）。
- **联合漂移检查与原子写回（`generator.apply_visual_config`）**：
  - 写入前先在内存构造 `updated_project` 并用 `validate_mapping` 校验，再在 `edits.classify_files(project_dir, project)`、`adopted_files(project_dir)`、`drift.detect_drift(project_dir)` 三者上执行联合判定：
    - 涉及配方文件（`TRAIN_RECIPE_PATH`、`RECIPE_PATH`）命中 `HAND_EDITED_STATES`（`GENERATED_MODIFIED` / `DIVERGED`）或位于 `adopted_files` 中，或存在磁盘-Spec 配方漂移（排除仅 `SPEC_AHEAD` 干净待更新状态）：
      - 若 `not force_overwrite` → **fail-closed 返回 HTTP `409`（`EXIT_APPROVAL=6`，`urn:ftflow:error:approval-required`）**，响应体携带 `hand_edited_files`、`adopted_files` 与 `drifts`，**零磁盘改动**。
      - `FileState.SPEC_AHEAD`（用户未手改磁盘配方，只是 Spec 领先）**不阻断**直接更新。
  - 确认写入时调用 `edits.apply_regeneration(root, name, files, ..., update_baseline=True)`（写入 `project.yaml` 与双配方文件；一批一验一提交，失败整批回滚）。
  - **回滚与收尾校验**：显式检查返回值 `result["rolled_back"]`；若回滚则返回 HTTP `422`（`code=EXIT_VERIFY=12`）且不动 `adopted`/`.ftflow-new`；若提交成功，则从 `baseline["adopted"]` 中移除被本次覆盖的配方文件并删除对应的陈旧 `.ftflow-new` 侧车文件，确保写后立即复查满足 `drift.detect_drift(project_dir).has_drift == False` 且配方状态为 `FileState.GENERATED_CLEAN`。

### 决策 6：兄弟组件前端架构与静态守卫保全

- **保护既有全部 M1-A / M1-B 契约锚点**：
  - `RecommendCard.tsx`（9 项 `check_m1a_fixes.mjs` 断言）、`DataReports.tsx:148`（`"请先在第 1 步完成「构建数据」"`）、`NewProjectModal.tsx`（`toApiProjectMethod(`、`<option value="auto">`）、`HomeView.tsx`（6 项 `check_m1b_onboarding.mjs` 锚点）、`web/src/lib/api.ts:errorText()`（逐字不动）全部原样保留。
- **兄弟组件组合而非破坏性重写**：
  - 在 `#step-1` 内将新建的 `DataLabPanel.tsx` 置于 `DataReports.tsx` 兄弟位置（提供模板下载、示例加载、就绪度条、画像指标卡、坏行预览、分页抽样编辑/删除、R2 冲突定位与一键全局去重确认）。
  - 在 `#step-2` 内将新建的 `ModelConfigPanel.tsx`（白话解释、ETA、速度/平衡/效果档位、预设外超参、手动模型 ID）、`ModelCatalogModal.tsx`（5 系列筛选、分级、中文能力、缓存角标）、`DriftConflictModal.tsx`（手改/漂移 diff 与确认覆写）置于 `RecommendCard.tsx` 兄弟位置；开发者模式保留 `RecommendCard` 直接可见，简洁模式将其收入折叠 `<details>` 以免重复喧哗同时保证组件挂载能力可用。
- **零依赖纯助手与静态门禁**：
  - 新建严格零 `import`、仅使用 Node 22 原生可擦除 TS 语法的 `web/src/lib/m1c_helpers.ts`（就绪度映射、模板 URL/格式校验、模型筛选/排序、预设档位计算、配置边界校验）。
  - **严守 `check_m1b_onboarding.mjs` 全局扫描**：全部新建与修改的 `.tsx` 文件（含注释与字符串字面量！）零出现 `/#[0-9a-fA-F]{3,8}\b/` 与 `/rgba?\(/`；`styles.css` 主题块（`:root` / `[data-theme="light"]` / `[data-theme="dark"]`）之外零硬编码色值，仅引用 CSS 语义令牌；`App.tsx` 零裸 `✓`/`✗` 与零 `any`；全量新建文件零 `any`。
  - 新增 `web/scripts/check_m1c_data_selector.mjs` 验证 `m1c_helpers.ts` 纯函数、零 import、零颜色字面量、零 `any` 及关键组件锚点。

## 被否方案

- **用 `defusedxml` 或手写纯标准库 `zipfile`+`xml.etree` 解析 `.xlsx`**：手写解析需自行处理 sharedStrings、日期序列号、样式与合并单元格，故障面远大于成熟库 `openpyxl`；故经 R4 审批固定引入 `openpyxl` + `types-openpyxl` 并配合前置 ZIP/XXE 安全扫描。
- **修改 `templates/project/build_data.py.tpl` 拒绝 `< 3` 行样本**：会改变 `paths.template_hash()` 并破坏 `tests/test_build_data_split.py:129-142` 的历史黄金切分断言；改由 Web 控制面 `runs` 守卫与结构化 `readiness` 拦截。
- **在持有 `project_lock` 期间直接调用 `runner.execute` 重建数据**：`runner.execute` 内层会再次申请同一把非重入 `project-<name>` 文件锁，必然自死锁（errno 35 / 退码 17）；改为两阶段「锁内改源与画像 → 解锁 → 重建与审计」。
- **仅删除 `reports/leakage.json` 中的跨分片重叠对**：下次 `build_data.py` 重洗切分时，先前同在 `train` 内的重复样本可能分落 `train`/`test` 复发泄漏；改为全量 `raw.jsonl` 并查集聚类并优先保留 `test > valid > 最早 raw`。
- **修改 `DEFAULT_CANDIDATES` 加入 5 系列模型**：会改变 `recommend()` 缺省自动选型行为并破坏 `tests/test_selector.py:170`、`tests/test_api_recommend.py:51`、`tests/test_cli_select.py:51`；改为保留 `DEFAULT_CANDIDATES` 并新增独立的 `MODEL_CATALOG`。
- **把 `GLM` 加进 `LIGER_FAMILIES` 或在 `selector.py` 里调用磁盘缓存函数**：前者会触发不兼容内核崩溃，后者破坏 `selector.py` 纯函数契约；改为分离 `series`/`family` 并在 `models.is_model_cached` 中做只读缓存探测。
- **为 `POST /recommend/apply` 添加缓存式幂等或就地改写 `RecommendCard.tsx`**：前者破坏 `tests/test_api_recommend.py:101-108` 空 diff 断言，后者极易破坏 `check_m1a_fixes.mjs` 的 9 项锚点；改为新增 `PUT /api/projects/{name}/config` 与兄弟组件。
- **在 `pyproject.toml` 为 `openpyxl` 关闭全局 mypy 类型检查**：掩盖调用方类型错误，不如引入零传递依赖的 `types-openpyxl`。

## 后果与回滚

- **正面后果**：新手可在浏览器内完成 Excel 多 Sheet 导入、模板下载、示例一键加载、坏行诊断、在线编辑/删除与全局无复发 R2 去重；选型页覆盖 5 大主流模型系列、放开 Apple Silicon LoRA 预算、修复 MPS QLoRA 备选 bug，并支持白话解释、预设档位与漂移安全的参数写回。
- **兼容性影响**：
  - `pyproject.toml` 与 `uv.lock` 新增 `openpyxl`（runtime）与 `types-openpyxl`（dev）；`web/package.json`、`web/pnpm-lock.yaml` 零变更。
  - `templates/project/*`、`src/ftflow/core/spec.py`、`tests/golden/project_schema.json`、`src/ftflow/core/assets/tutorial/raw.jsonl` 零改动；`template_hash()` 保持 `ab139ca29442b1bf`。
  - `importer.run_import` 收口为 `ImportOptions`（4 参数），全仓调用点在 Task 1 同步更新。
  - `selector._alternatives` 增加第 5 参数 `profile`；`DEFAULT_CANDIDATES` 与既有自动选型结果保持不变（MPS 下由硬锁 `<=1B` 改为按 `memory_gb * 0.6` 预算）。
  - `GET /api/projects/{name}/reports` 与 `POST /api/projects/{name}/data/import` 均为向后兼容的增量字段扩展。
- **风险与约束**：
  - `.xlsx` 解析需严格执行 ZIP/XXE 预检与 `wb.close()` 句柄释放；Task 1 必须覆盖伪造 zip、zip bomb、symlink、VBA 宏与 `<!ENTITY` 攻击单测。
  - `data_workbench.py` 必须单测验证「变更后紧接执行 `runner.execute`」无死锁（真实 flock）。
  - `apply_visual_config` 必须覆盖手改/adopted/drift 拒绝（409 零落盘）、`SPEC_AHEAD` 放行、强覆写后清除 `adopted`/`.ftflow-new` 且 `has_drift == False` / `GENERATED_CLEAN`、`rolled_back=True` 时不动 `adopted`/`.ftflow-new`。
- **回滚**：6 个任务各自独立提交，单任务可 `git revert <commit>`；所有编辑/删除/去重均保留 `datasets/source/vNNN/raw.jsonl` 不可变快照与 `agent/audit/<name>.jsonl` 只增记录，用户数据可随时回退。

## 验收判据（GWT）

1. **`REQ-DATA-201` / `OQ-02`**：Given 含多 Sheet 的 `.xlsx`（含空白封面页、数字/日期单元格、超长文本与 1 条坏行），When 上传至 `POST /api/projects/{name}/data/upload`、切换 Sheet 调 `GET .../uploads/{upload_id}/preview?sheet=...` 并确认导入，Then 默认选中首个非空 Sheet、可切换其他 Sheet、预览前 20 行正确、`rejected_samples` 含真实 1-based Excel 行号与截断 `"raw"` 原文、重新加载旧 Sheet 不误判 `duplicate`；ZIP 炸弹/symlink/宏/XXE 文件全部被拒（422 / 码 3）；`GET /api/data/templates/{csv|jsonl|xlsx}` 可下载且 `POST /api/projects/{name}/data/sample/tutorial` 可向已有工程导入示例。
2. **`REQ-DATA-202`**：Given 已导入含重复/过短/过长/坏行数据的工程，When 调 `GET /api/projects/{name}/reports` 并打开 `#step-1` `DataLabPanel`，Then 返回并渲染 `profile`、`import_report`、`data_quality`、`rejects_count`、`readiness` 及既有 `leakage`/`evaluation`。
3. **`REQ-DATA-203`**：Given 存在跨分片及 `train` 内部重复（含 `>50` 处重叠），When 在 `DataLabPanel` 浏览样本、定位冲突、编辑/删除单行或点「一键自动去重」（`confirm=true`），Then 未确认返 `409`（码 6），活跃任务返 `409`（码 17），确认后留存 `vNNN` 快照、在释放 `project_lock` 后自动重跑 `build_data.py` 与 R2 审计并达成 0 条重叠，优先保留 `test.jsonl` 代表行且绝不手改 `datasets/validated/test.jsonl`。
4. **`REQ-DATA-204`**：Given 上传并导入 2 条样本，When 查看预览/报告并点击「构建数据」，Then 导入成功且返回 `readiness.status="blocked"` 与最小切分建议，`POST /api/projects/{name}/runs`（`kind="data.build"`）在调用 `build_data.py` 前返回 HTTP `422`（码 5 + `readiness`）；`raw.jsonl` 缺失时仍放行既有 `test_api_actions.py` 流程；`templates/project/build_data.py.tpl` 零改动。
5. **`REQ-SEL-101`**：Given 24 GB Apple Silicon（MPS）环境与缺省/损坏 `settings.json`，When 调 `GET /api/models/catalog` 与 `GET /api/projects/{name}/recommend`，Then 目录覆盖 Qwen/DeepSeek/Llama/Gemma/GLM、`GLM` 不在 `LIGER_FAMILIES`、本地缓存探测容错不崩、MPS 按 `memory_gb * 0.6` 推荐 >1B LoRA 且主推/备选均无 `qlora` 与 `full`、保留 `"无 MPS 后端"` 提示、`DEFAULT_CANDIDATES` 自动基线不变。
6. **`REQ-SEL-102`**：Given 已生成且干净的工程与被手改/`adopted` 的工程，When 浏览预设档位并调 `PUT /api/projects/{name}/config`，Then 档位仅改方法/超参不偷换 `model.id`；手改或漂移且 `force_overwrite=false` 时返 `409`（码 6）且磁盘零改动；`SPEC_AHEAD` 不阻断；`force_overwrite=true` 写回后清除被覆盖文件的 `adopted` 与 `.ftflow-new`，`drift.detect_drift().has_drift == False` 且状态回到 `generated_clean`；MPS 下提交 `method="qlora"` 返 `422`；全部 `check_*.mjs`（含 `check_m1a_fixes.mjs`、`check_m1b_onboarding.mjs`、`check_m1c_data_selector.mjs`）退出码 0。
