REQ: REQ-DATA-201, REQ-DATA-202, REQ-DATA-203, REQ-DATA-204, REQ-SEL-101, REQ-SEL-102

# ADR-0026 M1-C 数据工作台、Excel 多 Sheet 导入与可视化选型配置

- 状态：已接受（2026-12-26，经 pre-flight 评审修订 1）
- 决策者：rs + AI 审查
- 影响范围：`pyproject.toml`、`uv.lock`、`src/ftflow/core/{importer,tutorial,audit,data_workbench,selector,models,drift,generator,lifecycle,doctor}.py`（`data_workbench.py` 新建）、`src/ftflow/api/{routes_data,routes_projects}.py`、`tests/{test_import,test_tutorial,test_api_onboarding,test_api_actions,test_audit_report,test_data_workbench,test_api_data_workbench,test_selector,test_models_cache,test_drift,test_generator,test_api_recommend,test_api_config}.py`（`test_data_workbench.py`、`test_api_data_workbench.py`、`test_models_cache.py`、`test_api_config.py` 新建）、`web/src/{App.tsx,styles.css}`、`web/src/lib/{api,m1c_helpers}.ts`（后者新建）、`web/src/components/{NewProjectModal,DataLabPanel,ModelConfigPanel,ModelCatalogModal,DriftConflictModal,HomeView}.tsx`（中间四者新建）、`web/scripts/check_m1c_data_selector.mjs`（新建）
- 相关：`docs/spec/prd-v1.0.md`（`REQ-DATA-201~204`、`REQ-SEL-101~102`、`OQ-02`）、`docs/adr/0015-spec-task-brief-extension.md`、`docs/adr/0017-generation-edit-loop.md`、`docs/adr/0018-build-data-split-strategy.md`、`docs/adr/0021-unified-error-codes-and-exec-events.md`、`docs/adr/0022-web-novice-onboarding-and-playground.md`、`docs/adr/0024-m1a-runtime-and-ui-hardening.md`、`docs/adr/0025-m1b-onboarding-settings-doctor-lifecycle.md`；`AGENTS.md` §1.1、§2.1 #4、§2.3、§2.4、§2.6（R1/R2/R4/R6/R7/R11）、§3.1–§3.6、§4 #2、§5.2、§6.0、§6.7 #2/#6

## 背景

M1-B（ADR-0025）补齐了设置中心、体检、生命周期与 5 步自然主线，但面向零 CLI 用户的「准备数据（第 1 步）」与「选型配置（第 2 步）」仍存在以下结构性断点：

1. **不支持 Excel（`.xlsx`）与模板/示例加载（`REQ-DATA-201`、`OQ-02`）**：`src/ftflow/core/importer.py:39` 的 `SUPPORTED_FORMATS` 仅含 `("jsonl", "json", "csv")`；`importer.py:3,352,504,515` 与 `src/ftflow/api/routes_data.py:49,104,157,165`、`web/src/components/NewProjectModal.tsx:20,59,215,539,572-573` 仅放行 `.jsonl/.json/.csv`；`importer._validate_text_stream`（`importer.py:337`）拒绝二进制空字节，无法直接读取 `.xlsx` ZIP 容器。`importer._find_registered`（`importer.py:764-774`）未校验 `item.get("id") == "raw"` 且无 `sheet` 字段，切换 Sheet 或编辑后重新加载旧来源会误判为 `status="duplicate"`。`_stream_import_rows`（`importer.py:875-876`）记录 `rejected_samples` 时只写 `line` 与 `reason`，未保留坏行原文预览。`importer.normalize()`（`importer.py:283-288`）对 `messages` 仅校验角色集合包含 `user`/`assistant`，未逐条校验内容非空与角色白名单，不可直接用作在线编辑校验。同时缺少标准数据模板下载与向已有工程加载内置示例的接口。
2. **极小样本静默构建并触发晦涩退出码 11（`REQ-DATA-204`）**：`templates/project/build_data.py.tpl:291,308` 在 `total < 3` 时按旧切分逻辑产出空分片（`tests/test_build_data_split.py:129-142` 已锁定该历史行为）；但 Web 导入接口与 `POST /api/projects/{name}/runs`（`src/ftflow/api/routes_projects.py:400-445`）均未在构建前提示样本过少或拦截 `< 3` 行构建，用户直到后续 R2 审计阶段才看到退出码 11。
3. **缺少浏览器内数据工作台与全局 R2 去重（`REQ-DATA-202`、`REQ-DATA-203`）**：`GET /api/projects/{name}/reports`（`routes_data.py:492-498`）仅返回 `leakage` 与 `evaluation`，未暴露 `reports/profile.json`、`datasets/source/import.json` 与 `rejects.jsonl` 统计。`src/ftflow/core/audit.py:21,278,303` 将重叠结果硬截断在 `MAX_OVERLAPS = 50`，且 `_PromptIndex.match()`（`audit.py:191-217`）只返回首个命中并在 `exact` 命中时提前短路，无法直接支撑全量聚类去重。`audit.audit_overlaps()` 为纯只读函数，不会自动写入 `reports/leakage.json`。`POST /api/projects/{name}/data/import`（`routes_data.py:556-631`）未加工程锁与活跃任务守卫。
4. **选型候选单一、MPS 硬锁 `<=1B` 且存在 QLoRA 备选 bug（`REQ-SEL-101`）**：`src/ftflow/core/selector.py:122-133` 的 `DEFAULT_CANDIDATES` 仅含 Qwen2.5/Qwen3；`MPS_MAX_BASE_B = 1.0`（`selector.py:76`）在 24 GB Apple Silicon 上把可用 LoRA 上限压死在 1B；`src/ftflow/core/doctor.py:238` 仍保留过期文案 `仅适合 ≤1B 冒烟`；`selector._alternatives`（`selector.py:526-546`）未接收 `profile`，在 MPS 上当主推为 `lora` 且 QLoRA 算式小于预算时仍会推荐 `method="qlora"` 备选。`selector._method_of`（`selector.py:319-331`）未在 MPS 上禁止 `full`。`src/ftflow/core/models.py` 缺少无副作用的本地缓存检测接口，且 `models.py:102` 的 HF 分支未强制 `require_config=True`。
5. **无法从 Web 可视化写回配置并检测配方漂移（`REQ-SEL-102`）**：`src/ftflow/core/spec.py` 已定义所需全部字段，但 Web 仅能通过 `POST /api/projects/{name}/recommend/apply` 一键套用主推。`src/ftflow/core/drift.py:124-150` 的 `_recipe_drift()` 未覆盖 `lora_rank`、`lora_alpha`、`lora_target`、`bf16`、`fp16`、`enable_liger_kernel`、`flash_attn`、`packing`、`neat_packing`、`optim`。`drift.py:31-40` 已在顶层导入 `generator`，若 `generator.py` 反向导入 `drift.py` 会制造循环依赖（违反 `AGENTS.md §5.2`）。
6. **前端既有守卫密集**：`web/scripts/check_m1a_fixes.mjs` 锁定了 `RecommendCard.tsx`（9 项锚点）与 `NewProjectModal.tsx`（`toApiProjectMethod(`、`<option value="auto">`）；`web/scripts/check_m1b_onboarding.mjs` 递归扫描 `web/src/**/*.tsx` 禁含 `/#[0-9a-fA-F]{3,8}\b/` 与 `/rgba?\(/`，扫描 `App.tsx` 禁含裸 `✓`/`✗` 与 `any`，校验 `DataReports.tsx:148` 文本与 `styles.css` 主题块外纯令牌约束；控制面开启 `guarded=True`（`src/ftflow/api/app.py:258-266`）时所有 `/api/*`（除 `/api/health`）均要求 `Authorization: Bearer <token>`。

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
        IMP["importer.py (openpyxl + stream zip/XXE + ImportOptions + readiness)"]
        TUT["tutorial.py (shared tutorial asset loader)"]
        AUD["audit.py (Prompt / build_prompt / PromptIndex.match_all / find_all_overlaps)"]
        DWB["data_workbench.py (snapshot -> atomic replace -> unlock -> rebuild/audit)"]
        SEL["selector.py (MODEL_CATALOG + MPS LoRA budget + _alternatives fix)"]
        MOD["models.py (is_model_cached catching FtwError/OSError)"]
        DRF["drift.py (_recipe_drift +10 keys; callback injected)"]
        GEN["generator.py (apply_visual_config + dual lock + lock_held=True)"]
        EDT["edits.py (apply_regeneration + baseline/adopted cleanup)"]
    end
    subgraph Data["工程磁盘与锁"]
        RAW["datasets/source/raw.jsonl + vNNN snapshots + sources.lock"]
        VAL["datasets/validated/test.jsonl (R2 read-only)"]
        REC["project.yaml + train/recipe.yaml + recipes/llamafactory_sft.yaml"]
        LCK["locks.acquire (non-reentrant dual flock)"]
    end

    NPM & DLP --> RD
    MCP --> RP
    NPM & DLP & MCP --> HLP
    RD --> IMP & TUT & DWB
    RP --> SEL & MOD & GEN & IMP
    RP -. "inject drift.detect_drift cb" .-> GEN
    DWB --> AUD & IMP & LCK & RAW & VAL
    GEN --> EDT & LCK & REC
    MOD -. "read-only effective_cache_root" .-> Core
```

*图 1：M1-C 数据工作台、安全 Excel 导入与可视化选型配置架构边界（触发：`REQ-DATA-201~204`、`REQ-SEL-101~102`、`OQ-02` / `ADR-0026`）*

### 决策 1：R4 `openpyxl` 依赖、流式 Zip-Bomb/XXE 防御与多 Sheet `OQ-02`（`REQ-DATA-201`）

- **依赖引入与类型方案（`AGENTS.md §2.1 #4`、`§2.6 R4`）**：
  - 本 ADR 批准在 Task 1 向 `pyproject.toml` `[project.dependencies]` 新增 `"openpyxl>=3.1.5,<4"`（PyPI 实测 `3.1.5`，`requires-python >= 3.8`，唯一传递依赖 `et-xmlfile`），同步更新 `uv.lock`。
  - 在 `[dependency-groups].dev` 新增 `"types-openpyxl>=3.1.5,<4"`（PyPI 实测 `3.1.5.20261223`，`requires-python >= 3.10`，无传递依赖），与 `types-PyYAML>=6.0` 口径一致；不在 `[tool.mypy]` 添加全局 `ignore_missing_imports`。
  - 前端零新增 npm 依赖（`web/package.json` 与 `web/pnpm-lock.yaml` 不变）；Task 0 不执行 `uv add`/`uv lock`。
- **ZIP 容器流式安全预检（绕过 `_validate_text_stream`）**：
  - 对 `resolved_fmt == "xlsx"` 跳过 `_validate_text_stream`（`importer.py:337`），改为先执行 `_validate_xlsx_archive(path)`，全部通过后才调用 `openpyxl.load_workbook(path, read_only=True, data_only=True)`。
  - `_validate_xlsx_archive` 硬性规则（任一命中抛 `FtwError(..., code=EXIT_PARSE)`）：
    1. `zipfile.is_zipfile(path)` 为假直接拒绝（防伪造扩展名）。
    2. 拒绝加密成员（`info.flag_bits & 0x1`）与重复成员名（`seen_names` 检测）。
    3. 成员路径不得包含 `..`、不得为绝对路径（`/` 或盘符前缀）、不得含 `\` 或 `\x00`。
    4. 按 Unix external_attr 高 16 位 `(info.external_attr >> 16) & 0o170000 == 0o120000` 拒绝符号链接成员。
    5. 拒绝含宏文件：成员路径（casefold）匹配 `vbaproject*.bin`（任意前缀变体）、目录前缀 `xl/macrosheets/` 或后缀 `.xlm`。
    6. 成员总数上限 `XLSX_MAX_MEMBERS = 1000`。
    7. **真实解压字节流式计数（不轻信 `ZipInfo.file_size`/`compress_size` 头字段）**：逐成员 `zf.open(info)` 分块（64 KiB）读取，实时累加 `member_bytes` 与 `total_bytes`；同时校验头部与实际字节均不得超过 `XLSX_MAX_UNCOMPRESSED_BYTES = 150 * 1024 * 1024`（150 MiB）与单成员上限 `XLSX_MAX_MEMBER_BYTES = 100 * 1024 * 1024`（100 MiB），且对 `member_bytes > XLSX_RATIO_FLOOR_BYTES`（`4096`）按真实读取字节计算与 `max(info.compress_size, 1)` 之比不得超过 `XLSX_MAX_COMPRESSION_RATIO`（`100`）。
    8. **XXE 多编码流式扫描**：对 `.xml` 与 `.rels` 成员分块读取（携带重叠尾部防跨块切词），检测 UTF-16/UTF-32 BOM（`FF FE`、`FE FF`、`FF FE 00 00`、`00 00 FE FF`）以及 XML 声明中的 `utf-16`/`utf-32`；直接拒绝 UTF-16/UTF-32 编码成员（或严格按对应编码解码为 UTF-8 后再大小写不敏感扫描），并拦截 `<!doctype` 与 `<!entity`。本方案采用「直接拦截 UTF-16/UTF-32 BOM 与声明 + UTF-8/ASCII 字节流与增量解码双扫」，彻底消除宽字节绕过。
- **流式读取、标量转换与表头规范化**：
  - 始终在 `try ... finally: wb.close()` 中释放工作簿句柄，使用 `read_only=True, data_only=True`。
  - **绝不信任 `ws.max_row`/`ws.max_column`**：在流式迭代过程中实时强制校验 `XLSX_MAX_SHEETS = 50`、`XLSX_MAX_COLUMNS = 128`、`XLSX_MAX_ROWS = 200_000` 与 `XLSX_MAX_CELL_BYTES = 1024 * 1024`（1 MiB/单元格，先检查字节长度再转换）。
  - 标量转文本（**顺序严格：`bool` 必须在 `int` 之前，`math.isfinite` 必须在 `is_integer()` 之前**）：`None` → `""`；`isinstance(value, bool)` → `"true"`/`"false"`；`datetime`/`date` → `.isoformat()`；`isinstance(value, float)` 且 `not math.isfinite(value)` → `""`；`isinstance(value, float)` 且 `value.is_integer()` → `str(int(value))`；其余 → `str(value)`。
  - 表头单元格规范化：非字符串表头先按上述标量规则转为文本并 `strip()`；`None` 或空表头命名为 `col_<1-based索引>`；重复表头按首次出现顺序追加 `_2`/`_3` 后缀，严禁静默覆盖同名列。
  - 精确 1-based Excel 行号：`_iter_xlsx_rows` 产出 `(excel_row_number, row_dict)`（跳过全空行仍保留真实 Excel 行号），由 `_stream_numbered_import_rows`（或兼容包装）写入 `rejected_samples[].line`，确保表头为第 1 行、数据自第 2 行起严格对应。
- **多 Sheet 策略（裁决 `OQ-02`）**：
  - 默认策略：未传 `sheet` 时自动选中**首个非空 Sheet**（跳过全空封面页；全部为空时回退首个 Sheet 并附警告）。
  - **判重前先解析实际 `effective_sheet`**：对 `.xlsx` 导入，在调用 `_find_registered` 之前先确定实际目标 Sheet 名（`options.sheet` 为 `None` 时解析为首个非空 Sheet），确保 `sheet=None` 与显式传入默认 Sheet 名命中同一口径。
  - 交互切换：预览响应新增 `sheets: list[dict[str, Any]]`（`{name, estimated_rows, is_empty}`）与 `selected_sheet: str | None`；新增 `GET /api/projects/{name}/data/uploads/{upload_id}/preview?sheet=<name>`，**保持既有单数上传端点 `POST /api/projects/{name}/data/upload` 契约完全不变**；`DataImportRequest` 扩展 `format: Literal["jsonl", "json", "csv", "xlsx"] | None = None` 与 `sheet: str | None = None`。
- **`ImportOptions` 收口、`_find_registered` 修复与文案同步**：
  - `importer.run_import` 现有 5 个参数（`importer.py:973-980`），新增冻结数据类 `ImportOptions(mapping: Mapping[str, str] | None = None, origin: str | None = None, sheet: str | None = None)`，签名收敛为 `run_import(project_dir: Path, source: Path, fmt: str | None = None, *, options: ImportOptions | None = None) -> dict[str, Any]`（4 参数）；同步更新 `_write_imported_raw(project_dir, source, resolved_fmt, options)`（4 参数）、`_ImportMeta.sheet: str | None = None` 及全仓调用点（`src/ftflow/core/tutorial.py:94`、`src/ftflow/api/routes_data.py:604`、`tests/test_tutorial.py:51`、`tests/test_import.py:534,563,571,597,601`）。
  - `preview_upload(path, *, fmt=None, max_rows=PREVIEW_DEFAULT_MAX_ROWS, sheet=None)` 为 4 参数（`<= 5`）。
  - 修复 `_find_registered(project_dir, digest, mapping=None, *, sheet=None)`（`importer.py:764-774`）：判重条件同时满足 `item.get("id") == "raw"`、`item.get("sha256") == digest`、`item.get("mapping") == mapping`、`item.get("sheet") == sheet`。保留 `tests/test_import.py:161-175,563-579` 连续同源同映射判重契约。
  - `_stream_import_rows` / `_stream_numbered_import_rows` 在 `rejected_samples`（上限 20 条）新增截断 `"raw"` 预览，保持 `"rejected": int` 不变。
  - 同步更新 `importer.py:3,352,504,515` 与 `routes_data.py:157` 中陈旧的仅含 `jsonl / json / csv` 提示文案。
- **鉴权感知模板下载与向当前工程加载示例**：
  - 新增 `GET /api/data/templates/{fmt}`（`fmt ∈ {"csv", "jsonl", "xlsx"}`，其余返 `422`），返回含 `prompt`/`response`/`system` 三列的中文客服模板字节流（`xlsx` 由 `openpyxl.Workbook` 动态生成，零二进制模板入库）。因 `app.py:258-266` 在 `guarded=True` 时对全部非 `/api/health` 路由校验 `Authorization: Bearer <token>`，前端**严禁使用裸 `<a href>` 下载模板**，统一走 `downloadDataTemplate(fmt, token)`（带鉴权头的 `fetch` → `Blob` → `URL.createObjectURL` 触发下载后立即 `URL.revokeObjectURL`）。
  - 新增 `POST /api/projects/{name}/data/sample/tutorial`（强制 `Idempotency-Key`），在 `src/ftflow/core/tutorial.py` 暴露 `load_tutorial_bytes()` 与 `import_tutorial_into_project(root, name)`，复用 `src/ftflow/core/assets/tutorial/raw.jsonl`（20 行、4,520 字节、SHA-256 `468a83ea16b7f70970f19fb6bb14eaec8d1c5f48514357700e92b8afc107fe61`），绝不修改 `templates/project/*`（保持 `template_hash()` 为 `ab139ca29442b1bf`）或 `raw.jsonl`。

### 决策 2：低样本就绪度评估且保持 `build_data.py.tpl` 不变（`REQ-DATA-204`）

- **冻结生成物模板**：严禁修改 `templates/project/build_data.py.tpl`，确保 `paths.template_hash()`（`ab139ca29442b1bf`）与 `tests/test_build_data_split.py:129-142` 历史黄金切分逐字节不变。
- **导入层不阻断小样本**：`importer.run_import` 与 `POST /api/projects/{name}/data/import` 继续允许导入 1–2 行样本（保护 `tests/test_import.py` 与 `tests/test_api_onboarding.py:277,301`），附带结构化 `readiness`（`READINESS_MIN_ROWS = 3`、`READINESS_RECOMMENDED_ROWS = 20`：`< 3` `"blocked"`、`3..19` `"low"`、`>= 20` `"ready"`）。
- **实时 `readiness`（严禁读过期 `import.json`）**：`GET /api/projects/{name}/reports` 中的 `readiness` 必须基于当前磁盘 `datasets/source/raw.jsonl` 的实时有效非空行数计算（或刚同步刷新的 `profile["rows"]`），绝不能在在线编辑/删除/去重后继续信任旧 `import.json["rows"]`。
- **构建前守卫（`POST /api/projects/{name}/runs`）**：
  - 在 `routes_projects.py:start_run`（`kind == "data.build"`）执行前置流式非空行计数（最多读到第 3 条非空行即停止，O(1) 内存）。
  - **仅当 `datasets/source/raw.jsonl` 文件存在且有效非空行数 `< 3` 时**，释放幂等认领，并用 `problem_body(422, ..., request.url.path, code=EXIT_QUALITY_GATE)` 直接构造包含 `readiness` 字段的 RFC 9457 Problem Details 响应（HTTP `422`）。
  - `raw.jsonl` 不存在时放行原有路径（保留 `tests/test_api_actions.py:19-56,148,317`）。

### 决策 3：数据工作台、非重入锁释放顺序与全局 R2 自动去重（`REQ-DATA-202`, `REQ-DATA-203`）

- **`core/audit.py` 公开化与 `match_all`**：
  - 保留 `MAX_OVERLAPS = 50` 供既有 `audit_overlaps()` 报告语义不变。
  - 新增公开复用接口：`build_prompt(row)`、`compare_prompts(left, right)`、`PromptIndex`（封装 `_PromptIndex`）、`find_all_overlaps(splits)`（无 `MAX_OVERLAPS` 截断）。
  - **关键修复：为 `_PromptIndex` / `PromptIndex` 新增 `match_all(left, *, exclude_index: int | None = None) -> list[int]`**（**不在 `exact` 命中时提前短路**，汇总 `exact`、`variant_exact`、`shingles` 与 `short_tokens` 全部候选并逐一用 `_compare` 校验，排除 `exclude_index` 自身后返回全部重复索引列表）。既有 `match(left)` 保持原语义不动。
- **新建 `src/ftflow/core/data_workbench.py`（零反向依赖）**：
  - 仅依赖标准库与 `ftflow.core.{audit, errors, importer, jobs, lifecycle, locks, paths, profile, runner, spec}`；数据约定固定为 `datasets/source/raw.jsonl`（与 `importer.py` / `build_data.py.tpl` 一致）。
  - 暴露 `read_workbench_reports`、`list_samples`、`list_overlap_conflicts`、`edit_sample_row`、`delete_sample_rows`、`auto_dedupe_project`（全部 `<= 5` 参数）。
  - 复用 `lifecycle.append_project_audit(root, slug, record)`（将 `lifecycle.py:164` 的 `_append_project_audit` 公开并留别名）与 `lifecycle.assert_no_symlink_chain`（覆盖所有读写路径：`raw.jsonl`、`vNNN`、`sources.lock`、`reports/profile.json`、`reports/generation.md`、`reports/leakage.json`、`agent/audit/<name>.jsonl` 与 `validated/*.jsonl`）。
- **显式逐条消息校验（严禁依赖松散的 `importer.normalize()`）**：
  - `importer.normalize()`（`importer.py:283-288`）允许空/空白 `content`、非字符串 `content` 与任意 `role`。
  - `edit_sample_row` 必须显式逐条校验 `messages`：非空 `list`、每项必须是 `dict`、`role in {"system", "user", "assistant"}`、`isinstance(content, str) and content.strip() != ""`（无 NUL/控制字符策略复用边界口径），且至少包含一条 `user` 与一条 `assistant`，不满足直接抛 `EXIT_PARSE=3` → `422`。
  - `delete_sample_rows` 拒绝 `row_indices` 中包含 `bool`（`isinstance(x, bool)`），对越界行号返回 `422`。
  - `list_samples` 对 `query` 执行大小写不敏感子串匹配（`query.casefold()`）；`validated/*.jsonl` 缺失时返回空列表；`validated/*` 恒标 `readonly=True`。
- **不可变版本快照、`sources.lock` 清理与两阶段锁释放**：
  - 阶段 1（持双锁 `locks.acquire(root, (runner.project_lock(name), f"edit:{name}"))`）：校验 `not jobs.active_project_jobs(root, name)`（非空抛 `EXIT_CONCURRENT=17` → `409`）→ `assert_no_symlink_chain` → 快照 `datasets/source/vNNN/raw.jsonl` → 临时文件 + `fsync` + `os.replace` 原子写 `raw.jsonl` → 更新 `sources.lock`（旧条目归档为 `raw_vNNN`；**新 `id="raw"` 条目显式剥离过期的 `sheet` 与 `mapping` 字段**，仅保留 `origin` 与最新 `sha256`/`rows`/`size`）→ 重建 `reports/profile.json` 与 `reports/generation.md` → 追加 `agent/audit/<name>.jsonl`。
  - **释放双锁（退出 `with` 块）**（严禁在持 `project_lock(name)` 期间调 `runner.execute`）。
  - 阶段 2（无外层锁）：若 `rebuild=True` 且 `raw.jsonl` 有效行数 `>= 3` 且 `build_data.py` 存在，执行 `runner.execute` 跑 `data.build`；`data.build` 成功后调用纯只读 `audit.audit_overlaps(project_dir, require_splits=True)` 并**原子写入 `reports/leakage.json`**（先 `assert_no_symlink_chain` 再临时文件 + `os.replace`）。若阶段 2 因并发锁竞争（退码 `17`）或构建失败抛出 `FtwError`，不回滚已成功提交且留有 `vNNN` 快照的阶段 1 变更，而是明确返回 HTTP `200` 且附 `rebuilt: False`、`rebuild_error: {code, message, hint}`、`leakage: None`，提示用户稍后手动重试「构建数据」。若变更后行数 `< 3`，跳过 `build_data.py` 并返回 `rebuilt: False`、`readiness.status="blocked"`。
  - `POST /api/projects/{name}/data/import` 与 `POST /api/projects/{name}/data/sample/tutorial` 同步补齐双锁 + `jobs.active_project_jobs` 守卫；**任一锁获取失败或活跃任务冲突（退码 `17`）时必须调用 `jobs.idempotency_release(root, scope, key)`** 再返 `409`。
- **全局聚类 R2 自动去重（Union-Find + `match_all`）**：
  - 在 `raw.jsonl` 全量行上建立 `PromptIndex`，对每条非空归一化 prompt 行 `i` 调用 `index.match_all(prompts[i], exclude_index=i)`，并对返回的**全部** `j` 执行并查集合并 `union(i, j)`（禁止用提前短路的 `match()`）。
  - 簇内保留代表优先级：精确归一命中 `validated/test.jsonl` > 精确归一命中 `validated/valid.jsonl` > `raw.jsonl` 最早 1-based 行号；读取 `validated/{test,valid}.jsonl` 构建优先级集合时对缺失文件或损坏 JSON 行安全跳过（不崩溃）。空 prompt 行不参与聚类、原样保留。**严禁修改 `datasets/validated/test.jsonl`**。
  - R4 审批门：`delete_sample_rows` 与 `auto_dedupe_project` 在 `confirm=False` 时抛 `EXIT_APPROVAL=6` → HTTP `409`（`urn:ftflow:error:approval-required`）。
- **向后兼容扩展 `GET /api/projects/{name}/reports`**：保留 `leakage`、`evaluation`，增量返回 `profile`、`import_report`、`data_quality`、`rejects_count`、实时计算的 `readiness`。

### 决策 4：五系列模型目录、`is_model_cached`、MPS 上限放开与 `_alternatives()` Bug 修复（`REQ-SEL-101`）

- **保留 `DEFAULT_CANDIDATES` 与分离 `series`/`family`**：`selector.DEFAULT_CANDIDATES`（`selector.py:122-133`）与 `LIGER_FAMILIES = ("Qwen2.5", "Qwen3")` 保持不变；新增 `CatalogModel` 与 `MODEL_CATALOG` 覆盖 **Qwen、DeepSeek、Llama、Gemma、GLM**（`series` 供 UI 筛选，`family` 供内核判断，**严禁将 `GLM` 加入 `LIGER_FAMILIES`**；`selector.py` 禁含引擎字面量 `"llamafactory"`/`"unsloth"`）。
- **放开 `MPS_MAX_BASE_B = 1.0` 并修正 3 处关联逻辑**：
  - 设 `MPS_MAX_BASE_B: float | None = None`（改由 `memory_gb * 0.6` 决定 LoRA 预算；保留 `SMOKE_MAX_BASE_B = 1.0` 仅用于 `"冒烟"` 目标）。
  - `_mps_notes`（`selector.py:558-570`）保留子串 `"无 MPS 后端"`，将 `且基座 ≤1B` 更新为 `（按统一内存×0.6 预算筛选）`；同步更新 `_pick_candidate`（`selector.py:300`）与 `src/ftflow/core/doctor.py:238` 的过期 `仅适合 ≤1B 冒烟` 文案。
  - `_method_of`（`selector.py:319-331`）增加 `profile.accelerator != "mps"` 守卫，禁止 MPS 推荐 `full` 或 `qlora`。
  - **修复潜伏 Bug `_alternatives`（`selector.py:526-546`）**：签名改为 `_alternatives(pick, kept, budget, choice, profile)`（5 参数），MPS 上禁止追加 `method="qlora"` 备选。
- **纯确定性解释、耗时与预设档位**：在 `selector.py` 新增纯函数 `estimate_duration_minutes`、`plain_explanation`、`preset_configs`（`speed` / `balanced` / `quality`，**绝不替换 `model.id`**）。`GET /api/projects/{name}/recommend` 当 `recommendation.choices == []` 时返回 `explanation: None`、`estimated_minutes: None`、`presets: []`；在 `generator.py` 暴露公共 `project_sample_count(project_dir)` 供路由调用，禁止路由调用私有 `generator._sample_count`。
- **只读缓存探测（`src/ftflow/core/models.py`）**：
  - 新增 `is_model_cached(root: Path, model_id: str, *, hf_id: str | None = None) -> bool`：
    1. 读取 `settings.effective_cache_root(root)` 时捕获 `(FtwError, OSError)` 兜底为 `None`（损坏 `settings.json` 不弄崩只读目录）。
    2. 对 Hub 模型 ID 忽略与工作区/cwd 同名目录的碰撞（仅查 ModelScope 与 HF 缓存，不把 `Path(model_id).is_dir()` 当作已缓存 Hub 权重）。
    3. `hf_id` 为 `None` 时回退用 `model_id` 探测 HF 缓存；探测 HF 快照时显式要求 `require_config=True`（避免把缺少 `config.json` 的半成品下载误判为已缓存；不破坏既有 `resolve_snapshot` 行为）。

### 决策 5：无环依赖与漂移安全的可视化配置写回（`REQ-SEL-102`）

- **零 Schema 变更与 `/recommend/apply` 兼容**：不修改 `src/ftflow/core/spec.py` 或 `tests/golden/project_schema.json`；保持 `generator.apply_recommendation()` 与 `POST /api/projects/{name}/recommend/apply`（不加响应缓存式幂等，`tests/test_api_recommend.py:101-108`）不变。
- **解除 `generator.py` ↔ `drift.py` 循环依赖（`AGENTS.md §5.2`）**：
  - `drift.py:31-40` 已在顶层导入 `generator`。因此 **`generator.py` 严禁（哪怕延迟）导入 `drift.py`**。
  - `generator.ApplyConfigOptions` 接收可选回调 `drift_checker: Callable[[Path], Sequence[dict[str, Any]]] | None = None`；组合根 `routes_projects.py` 显式传入包装 `drift.detect_drift` 的回调，并由 `apply_visual_config` 在**双锁内**执行该回调（既零循环依赖，又杜绝锁外检测的 TOCTOU 竞态）。
- **扩展 `drift._recipe_drift()`（`src/ftflow/core/drift.py:124-150`）与 `resolve_code_wins()` 取舍**：
  - 除既有 `SPEC_PARAM_MAP` 与 `finetuning_type`/`quantization_bit` 外，增量检测 10 个配方键（缺失键在双方均视为 `None`，旧工程零假漂移）：
    - `lora_rank` → `/training/steps/0/lora/rank`
    - `lora_alpha` → `/training/steps/0/lora/alpha`
    - `lora_target` → `/training/steps/0/lora/target_modules`
    - `bf16` / `fp16` → `/training/steps/0/precision`
    - `enable_liger_kernel` → `/training/efficiency/liger`
    - `flash_attn` → `/training/efficiency/flash_attn`
    - `packing` / `neat_packing` → `/training/efficiency/packing`
    - `optim` → `/training/efficiency/offload_optimizer`
  - **最小化取舍**：上述新增键在 `drift.resolve_code_wins()`（`drift.py:288-308`）中显式定性为 **detect-only（归入 `unmigrated`）**，理由：`bf16`/`fp16` 互斥、`packing`/`neat_packing` 耦合、`lora_target: all` 涉及字符串逆映射、`optim: adamw_8bit` 仅全参有效，自动回写 Spec 易引入矛盾状态；用户可选择 `spec_wins` 或通过 `PUT /config` 显式保存。
- **双锁 + `lock_held=True` 原子写回（`generator.apply_visual_config`）**：
  - 严格仿照 `generator.py:523,553-561` 与 `lifecycle.py:194-195`：
    1. 进入 `with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):`。
    2. 校验 `not jobs.active_project_jobs(root, name)`（活跃抛 `EXIT_CONCURRENT=17` → `409`）。
    3. 内存构造 `updated_project` 并通过 `validate_mapping` 校验（失败抛 `EXIT_CONFIG=2` → `422`）。
    4. 联合判定仅针对配方文件集合 `RECIPE_FILES = {TRAIN_RECIPE_PATH, RECIPE_PATH}`：`classify_files` 命中 `HAND_EDITED_STATES`、或位于 `adopted_files` 中、或回调返回的 `drifts` 中存在落在 `RECIPE_FILES` 且对应文件非干净 `SPEC_AHEAD`（或在 `adopted_files`）的条目。
    5. 若存在阻断且 `not force_overwrite` → 抛 `ConfigDriftConflictError`（`EXIT_APPROVAL=6`），由路由用 `problem_body(...)` 直接构造 HTTP `409`（`urn:ftflow:error:approval-required`）并携带 `hand_edited_files`、`adopted_files`、`drifts`，零磁盘写入。纯 `SPEC_AHEAD`（未手改、未 `adopted`）**不阻断**。
    6. 调用 `edits.apply_regeneration(root, name, files, ..., lock_held=True, update_baseline=True)`（`lock_held=True` 防同进程 flock 自死锁！）。
    7. 若 `result["rolled_back"]` 为真 → 抛 `FtwError(..., code=EXIT_VERIFY=12)`（不动 `adopted` 与 `.ftflow-new`）；否则调用 `clear_adopted_files(project_dir, overwritten_recipes)`（`def clear_adopted_files(project_dir: Path, files: Collection[str]) -> None`）并 unlink 对应 `.ftflow-new` 侧车文件。
    8. `drift_after` 仅检查 `RECIPE_FILES` 范围内的漂移（不因无关 `pipeline`/`teacher` 手改导致保存报错）。
- **`PUT /api/projects/{name}/config` 边界规则**：
  - 强制 `Idempotency-Key`（scope `f"config:update:{name}"`），**在每一条错误路径（`422`/`409`/异常）上显式调用 `jobs.idempotency_release`**。
  - Pydantic 严格模型（`extra="forbid"`）：`epochs ∈ [1, 20]`、`lr ∈ [1e-7, 1e-2]`、`batch_size ∈ [1, 64]`、`grad_accum ∈ [1, 128]`、`cutoff_len ∈ [128, 32768]` 且 `cutoff_len % 64 == 0`、`lora_rank ∈ [1, 256]`、`lora_alpha ∈ [1, 512]`、`warmup_ratio ∈ [0.0, 0.5]`、`scheduler ∈ {"linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"} | None`、`efficiency` 仅允许 `{"liger", "flash_attn", "packing", "offload_optimizer"}` 四个布尔可选键、`model_source ∈ {"modelscope", "hf", "local", "http"} | None`。
  - MPS 校验：**仅当请求显式传入 `patch.method == "qlora"`** 且目标 `accelerator == "mps"` 时返回 HTTP `422`；若 `patch.method is None`（如 Mac 新手仅改 `epochs` 而原 Spec 默认仍是 `qlora`），允许保存并在响应 `warnings` 中明确提示当前生效方法仍为不支持 MPS 的 `qlora`。

### 决策 6：兄弟组件前端架构与静态守卫保全

- **保护既有全部 M1-A / M1-B 锚点**：`RecommendCard.tsx`（9 项断言）、`DataReports.tsx:148`、`NewProjectModal.tsx`（`toApiProjectMethod(`、`<option value="auto">`）、`HomeView.tsx`（6 项锚点）、`api.ts:errorText()` 原样保留。
- **兄弟组件与刷新联动**：
  - `#step-1` 内将 `DataLabPanel.tsx` 置于 `DataReports.tsx` 兄弟位置；`onDataMutated` 必须**同时递增 `detailTick` 与 `recommendRefreshKey`**（让第 2 步样本数、cutoff 与推荐卡同步刷新）。
  - `ModelConfigPanel.tsx` 在**简洁模式 `#step-2` 与开发者模式双处挂载**；简洁模式将 `RecommendCard` 收入折叠 `<details>`，开发者模式保持 `RecommendCard` 直接可见。
- **鉴权下载与表单签名**：
  - 模板下载统一走 `downloadDataTemplate(fmt, token)`（带 `Authorization` 头 `fetch` → Blob URL → revoke），兼容 `guarded=True`。
  - `NewProjectModal.tsx` 更新 `ImportDataFormat`、`UploadDataResult`、`ImportUploadedDataPayload`、`ImportUploadedDataResult`、`asImportFormat`、校验报错文案与 dropzone 提示，并在确认导入 `payload` 与 `importKeyRef` 的 `signature` 中包含 `sheet`。
- **零依赖纯助手与静态门禁**：
  - `web/src/lib/m1c_helpers.ts` 严格零 `import`、Node 22 原生可擦除 TS 语法。
  - 全量 `.tsx`（含注释/字符串）零 `/#[0-9a-fA-F]{3,8}\b/` 与 `/rgba?\(/`；`styles.css` 主题块外纯令牌；`App.tsx` 零裸 `✓`/`✗` 与零 `any`；新建 `web/scripts/check_m1c_data_selector.mjs`。

## 被否方案

- **仅依赖 `ZipInfo.file_size`/`compress_size` 做炸弹校验或忽略 UTF-16/UTF-32 XXE**：伪造头字段与宽字节 `<!ENTITY` 可绕过预检；改为流式真实解压计数 + 拦截 UTF-16/UTF-32。
- **在 `auto_dedupe_project` 使用 `_PromptIndex.match()`**：只返回首个命中并在 `exact` 时短路，会漏掉同簇近重复；改为新增无短路的 `match_all()`。
- **直接用 `importer.normalize()` 校验在线编辑 `messages`**：其 `messages` 分支未检查空内容与合法角色；改为 `data_workbench.py` 显式逐条校验。
- **在 `generator.py` 延迟 import `drift.py` 或在锁外检查漂移**：前者违反 `AGENTS.md §5.2` 并形成环，后者存在 TOCTOU；改为注入 `drift_checker` 回调并在双锁内执行、`apply_regeneration(..., lock_held=True)`。
- **把 10 个新配方键强行接入 `drift.resolve_code_wins()`**：`bf16`/`fp16` 互斥与 `packing`/`neat_packing` 耦合易写出矛盾 Spec；改为 detect-only 归入 `unmigrated`。
- **在 `PUT /config` 对 `patch.method=None` 的 Mac 工程也拦截 `422`**：会让尚未切换到 LoRA 的新手连 `epochs` 都无法保存；改为仅拦截显式 `patch.method == "qlora"` 并对默认 `qlora` 发 `warnings`。
- **用裸 `<a href>` 下载模板**：在 `guarded=True` 时必返 `401`；改为鉴权 `fetch` → Blob URL。
- **修改 `build_data.py.tpl`、`DEFAULT_CANDIDATES`、`LIGER_FAMILIES` 或 `/recommend/apply`**：破坏黄金切分、默认选型基线、内核兼容性与既有幂等测试。

## 后果与回滚

- **正面后果**：打通多 Sheet Excel 安全导入、鉴权模板下载、示例一键加载、低样本预警与拦截、在线编辑/删除与基于 `match_all` 的无复发全局 R2 去重；选型页覆盖 5 大系列、放开 MPS LoRA 预算、修复 `_alternatives` bug、消除循环依赖与 TOCTOU，并支持漂移安全写回。
- **兼容性影响**：`pyproject.toml`/`uv.lock` 新增 `openpyxl` 与 `types-openpyxl`；`templates/project/*`、`spec.py`、`tests/golden/project_schema.json`、`src/ftflow/core/assets/tutorial/raw.jsonl`、`web/package.json`、`web/pnpm-lock.yaml` 零变更；`template_hash()` 保持 `ab139ca29442b1bf`。`importer.run_import` 收口为 `ImportOptions`（4 参数），`selector._alternatives` 增第 5 参数 `profile`，`doctor.py:238` 更新过期文案。
- **风险与约束**：`data_workbench.py` 必须单测真实 flock 释放与阶段 2 失败语义；`apply_visual_config` 必须覆盖 `drift_checker` 锁内执行、`lock_held=True` 无死锁、`SPEC_AHEAD` 放行、强覆写清 `adopted`/`.ftflow-new`、`rolled_back=True` 保原状、`pipeline`/`teacher` 无关漂移不干扰 `drift_after`。
- **回滚**：6 个任务各自独立提交，单任务可 `git revert <commit>`；所有数据变更均保留 `datasets/source/vNNN/raw.jsonl` 与 `agent/audit/<name>.jsonl`。

## 验收判据（GWT）

1. **`REQ-DATA-201` / `OQ-02`**：Given 多 Sheet `.xlsx`（含空封面页、bool/int/float/nan/inf/date/公式/空行/重复表头/1 坏行），When 上传、切换 Sheet 预览并确认导入，Then 默认选首个非空 Sheet、判重前先解析实际 `effective_sheet`、`rejected_samples` 含真实 1-based Excel 行号与截断 `"raw"`、切回旧 Sheet 不误判 `duplicate`；加密/重复成员/伪造头字段炸弹/symlink/宏（`vbaProject*.bin`、`xl/macrosheets/`、`.xlm`）/UTF-16/UTF-32/XXE 均被拒（`422` / 码 3）；`guarded=True` 时前端经鉴权 Blob 下载 3 种模板；已有工程可加载示例且活跃任务/锁冲突返 `409` 并释放幂等键。
2. **`REQ-DATA-202`**：Given 含重复/过短/过长/坏行的工程，When 调 `GET /api/projects/{name}/reports` 并打开 `DataLabPanel`，Then 返回并渲染 `profile`、`import_report`、`data_quality`、`rejects_count`、基于实时 `raw.jsonl` 的 `readiness` 及既有 `leakage`/`evaluation`。
3. **`REQ-DATA-203`**：Given 存在精确与近重复混合簇（含 `>50` 处重叠），When 编辑/删除单行或点「一键自动去重」（`confirm=true`），Then 编辑显式拒绝空内容/非法角色/布尔行号（`422`）；未确认返 `409`（码 6）；活跃任务返 `409`（码 17）；`match_all` 聚类保留 `test > valid > earliest raw`；留存 `vNNN` 快照并剥离 `sources.lock` 过期 `sheet`/`mapping`；释放双锁后重跑 `build_data.py` 并原子写 `reports/leakage.json`（阶段 2 失败返 `rebuilt=False` + `rebuild_error` 且保留阶段 1 快照）；绝不修改 `datasets/validated/test.jsonl`。
4. **`REQ-DATA-204`**：Given 2 条样本，When 导入并点击「构建数据」，Then 导入成功且实时 `readiness.status="blocked"`，`POST /runs`（`data.build`）以 `problem_body` 返 `422`（码 5 + `readiness`）；`raw.jsonl` 缺失时仍放行 `test_api_actions.py`；`build_data.py.tpl` 零改动。
5. **`REQ-SEL-101`**：Given 24 GB MPS 与损坏 `settings.json`，When 调 `GET /api/models/catalog` 与 `GET /recommend`，Then 覆盖 5 系列、`GLM` 不在 `LIGER_FAMILIES`、缓存探测容错 `(FtwError, OSError)` 且忽略本地同名目录碰撞并要求 HF `config.json`、MPS 推荐 >1B LoRA 且无 `qlora`/`full`（主推与备选均无）、保留 `"无 MPS 后端"`、`doctor.py:238` 更新文案、`choices == []` 时无异常。
6. **`REQ-SEL-102`**：Given 干净/`SPEC_AHEAD`/手改/`adopted` 工程，When 调 `PUT /api/projects/{name}/config`，Then 显式校验 `cutoff_len`/`scheduler`/`efficiency` 与数值边界；MPS 仅拦截显式 `patch.method == "qlora"`（`method=None` 给 `warnings`）；零循环依赖且双锁内执行 `drift_checker` + `lock_held=True`；阻断返 `problem_body` `409`（含 `hand_edited_files`/`adopted_files`/`drifts`）并释放幂等键；强覆写后清 `adopted`/`.ftflow-new` 且 `drift_after` 仅查配方文件无漂移；`resolve_code_wins` 将新增 10 键归入 `unmigrated`；全部 `check_*.mjs` 退出码 0。
