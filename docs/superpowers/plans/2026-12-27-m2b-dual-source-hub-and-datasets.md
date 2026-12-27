# M2-B Dual-Source Model Pull & Extensible Public Dataset Hub Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M2-B (`REQ-ECO-002`, `REQ-ECO-003`): unified dual-source cache layout (`<ws>/cache/models/...` + `<ws>/cache/hf/hub/...` matching `adapters/container.py:248`) and standalone G1/G3 template resolution (`eval.py.tpl`, `serve/app.py.tpl`); zero-dependency streaming `core/model_pull.py` (HF + ModelScope REST via `httpx`, manual cross-origin auth-stripping redirects, SSRF private-IP rejection, relative-path & symlink checks, 64 KiB staging, size/SHA-256 verification, `config.json` check, disk-space preflight, atomic swap); `KIND_MODEL_PULL` detached job (`run_dir=None`, `--job-id`, `NO_AUTO_RESTART_KINDS`, stdout-throttled `model.pull.progress` signals via `worker.py`, `api/routes_models.py`); extensible `DatasetHubAdapter` Protocol & registry (`modelscope`, `hf`, metadata-only planned slots `opendatalab`/`kaggle` per `OQ-03` decision A1); normalized `LICENSE_DENY` enforcement in `search.py` and `collect.py`; hardened `collect.py` + 20-row bounded preview + deadlock-free two-phase one-click import API (`routes_data.py`); and `ModelPullCard` + `PublicDatasetPanel` Web UI keeping all 9 existing `web/scripts/check_*.mjs` green plus new `check_m2b_hub.mjs`.

**Architecture:** Strictly obey `AGENTS.md §3.1`, `AGENTS.md §4 #2`, `AGENTS.md §4 #8`, and `scripts/fitness_check.sh`:
- `src/ftflow/core/model_pull.py` (new) + `src/ftflow/core/models.py` stay leaf-level domain modules (zero imports from `api`/`supervisor`/`runtime`/`agent`/`deploy`/`cli`).
- `src/ftflow/runtime/model_pull_cli.py` (new) emits throttled `[model-pull-progress] <json>` lines to `sys.stdout` (zero cross-plane `runtime` → `supervisor` import); `src/ftflow/supervisor/worker.py` parses that prefix to persist `model.pull.progress` via `monitor.append_signal` (single-writer for both `job.log_path` and `state/signals/{job_id}.jsonl`).
- `src/ftflow/agent/dataset_hub.py` (new) defines `DatasetHubAdapter` Protocol + registry (`modelscope`, `hf`, planned `opendatalab`, planned `kaggle`), shared by `agent/search.py`, `agent/collect.py`, and `api/routes_data.py`.
- `src/ftflow/api/routes_models.py` (new, mounted in `src/ftflow/api/app.py:400-414`) exposes `GET /api/projects/{name}/models/cache` and `POST /api/projects/{name}/models/pull`; `src/ftflow/api/routes_data.py` adds `GET /api/datasets/hub/adapters`, `GET /api/projects/{name}/datasets/hub/preview`, and `POST /api/projects/{name}/datasets/hub/import` (dual lock for `run_import` + soft `profile`, then **release dual lock before** Phase 2 rebuild & R2 audit).
- `web/src/lib/m2b_helpers.ts` (new, zero-import erasable TS) + `web/src/components/ModelPullCard.tsx` (new) + `web/src/components/PublicDatasetPanel.tsx` (new) use existing `streamJobEvents` (`web/src/lib/api.ts:5161`), zero `new EventSource`, zero external `<a href="https://...">`, and preserve every M1-A~E and M2-A anchor.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, PyYAML, FastAPI, httpx, openpyxl, SQLite, pytest, ruff, mypy — zero new Python deps, `uv.lock` stays 35 pkgs), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm` — zero new npm deps), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md` (`REQ-ECO-002` lines 158/361, `REQ-ECO-003` lines 159/362, `§13 OQ-03` archived) · **ADR:** `docs/adr/0030-m2b-dual-source-hub-and-datasets.md`

## Global Constraints

- **Frozen files (zero diff vs `413e8c2`):** `pyproject.toml`, `uv.lock` (35 packages), `web/package.json`, `web/pnpm-lock.yaml`, `src/ftflow/core/assets/tutorial/raw.jsonl`, `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, `src/ftflow/adapters/container.py`, `src/ftflow/core/settings.py`, `src/ftflow/core/importer.py`, `src/ftflow/core/data_workbench.py`, `src/ftflow/api/routes_projects.py`, `src/ftflow/api/routes_ops.py`, `web/src/lib/chat.ts`, `web/src/components/{DataLabPanel,SynthDataWizard,DataReports,PlaygroundPanel,ExportDeployPanel,DevExportCard,HomeView}.tsx`.
- **Environment:** If `~/.cache/uv` is unwritable, set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` (`AGENTS.md §1.1`).
- **Function limits (`AGENTS.md §4 #2`):** Every new or refactored function, method, helper, and route handler MUST stay `<= 5` parameters (group options into frozen dataclasses such as `PullRequest`, `PullProgress`, `HubSearchOptions`, `HubPreviewOptions`, `HubDownloadOptions`) and `<= 50` lines.
- **Layer & engine purity (`scripts/fitness_check.sh`):** Zero reverse imports (`api`/`supervisor`/`runtime`/`agent`/`deploy`/`cli`) in `src/ftflow/core/`, zero `supervisor` imports in `src/ftflow/deploy/`, zero `"llamafactory"`/`"unsloth"` literals in `src/ftflow/core/` outside `core/spec.py`. Also keep `runtime/model_pull_cli.py` free of `ftflow.supervisor` imports (`AGENTS.md §3.1`).
- **Zero fabricated data/digests/prices:** Never fabricate SHA-256 digests, model sizes, official API responses, or fake dataset previews for `opendatalab` / `kaggle` (or any provider). Upstream SHA-256/LFS OID checks run strictly when upstream supplies real values.
- **Critical repo-verified compatibility locks:**
  1. `src/ftflow/adapters/container.py:248` sets `HF_HOME={CACHE_DIR}/hf` → workspace HF cache MUST live at `<cache_root>/hf/hub/models--<Org>--<Name>/snapshots/<rev>`.
  2. `tests/test_models_cache.py:21-116` locks `models.is_model_cached` resilience on `(FtwError, OSError)`, `config.json` requirement, local cwd collision safety, and `models.is_safe_hub_id`.
  3. `tests/test_eval.py:212-248` and `:627-682` lock `verify.ABSOLUTE_PATH` (`core/verify.py:82-88,301`), pure stdlib G1, two-pass `require_config`, and all 4 direct subdirs `(("hub", "models"), ("hub",), ("models",), ())`. Avoid any leading-slash literal like `"/hf/hub/"` or `"/models/"` even in comments (`verify.py:87`).
  4. `tests/test_pull.py:46-88,106-116,133-150,168-183` rely on the existing `fake_modelscope` CLI path when `source == "modelscope"`, `on_progress is None`, and `shutil.which("modelscope")` is non-empty. **Intentionally updated in Task 1 (offline `MockTransport`, zero live network!):** `tests/test_pull.py:96-104` and `:118-130`.
  5. `tests/test_recovery.py:1503` asserts `len(monitor.ALL_SIGNAL_EVENTS) == 9` and `tests/test_monitor.py:411` asserts `seen_events == set(monitor.ALL_SIGNAL_EVENTS)`! Keep `SIGNAL_MODELS` and `ALL_SIGNAL_EVENTS` strictly at the 9 ADR-0021 core events; register `model.pull.progress` in `AUX_SIGNAL_MODELS` + `ALL_JOB_SIGNAL_MODELS` (used by `validate_signal` / `append_signal`).
  6. `tests/test_api_data.py:253-258` asserts `source="huggingface"` returns HTTP **`422`**! Use **`"hf"`** everywhere (`agent/tools.py:279`, `agent/search.py:52`, `agent/collect.py:56`, `dataset_hub.py`, API, UI).
  7. `tests/test_agent_search.py:230-239` asserts `any("HuggingFace" in note for note in result["notes"])` when `source == "modelscope"`: keep `HF_NOTE` (`agent/search.py:59-62,420`) containing `"HuggingFace"`.
  8. `tests/test_agent_collect.py` monkeypatch hooks MUST stay intact: `collect._open_url` (`:62,268`), `collect.SIZE_LIMIT_BYTES` (`:150,162`), `collect.socket.getaddrinfo` (`:294`), `collect.shutil.which` (`:327`), `collect._collect_http` (`:397`), `collect._local_source` (`:516`), and `test_collect_modelscope_without_cli_exits_4` (`:323-335`).
  9. `src/ftflow/core/jobs.py:562-594`: register `"model_pull:"` and `"data:hub_import:"` in `_EXACT_PROJECT_SCOPE_PREFIXES`.
  10. Dual-lock ordering everywhere (`core/data_workbench.py:645,694`, `api/routes_data.py:308,776`): `(runner.project_lock(name), f"edit:{name}")`, with `_ensure_project_idle(root, name)` inside the lock and **Phase 2 `build_data.py` + R2 audit strictly AFTER releasing the dual lock**.
- **Frontend static guards (verified across all 9 existing `web/scripts/check_*.mjs`):**
  - `check_m1c_data_selector.mjs:360-375`: **11 `ModelCatalogModal` anchors** (`fetchModelCatalog`, `CATALOG_SERIES`, `filterCatalogModels`, `catalogTierLabel`, `validateConfigDraft`, `已缓存`, `maxLength={128}`, `mountedRef`, `onErrorRef`, `role="dialog"`, `aria-modal="true"`).
  - `check_m1c_data_selector.mjs:390-410`: **16 `ModelConfigPanel` anchors** (`parseDriftConflict`, `force_overwrite: true`, `newIdempotencyKey`, `PRESET_NOTE`, `disabled={isMps}`, `validateConfigDraft`, `saveProjectConfig`, `ModelCatalogModal`, `DriftConflictModal`, `mountedRef`, `onErrorRef`, `draft.method !== savedMeta.method`, `savedSpecOverride`, `effectiveSpec`, `specAtSaveRef`, `正在加载当前工程配置`).
  - `check_m1c_data_selector.mjs:446-479` & `check_m2a_distill.mjs:409-424`: `#step-1` ordering `<DataLabPanel` (`App.tsx:1846`) < `<SynthDataWizard` (`:1870`) < `<PublicDatasetPanel` < `id="step-2"` (`:1884`); `devSlice` (`:2050-2070`) contains zero `<details>`.
  - `check_m1d_monitoring.mjs:411-420`: `new EventSource` strictly `1` in `src/lib/chat.ts:287` and `0` elsewhere; reuse `streamJobEvents` (`src/lib/api.ts:5161`).
  - `check_m1e_eval_export.mjs:221-274,397-460` & `check_m2a_distill.mjs:484-519`: exact self-closing JSX counts (`ExportDeployPanel`=1, `DevExportCard`=2, `PlaygroundPanel`=3, `DataReports`=3, `SynthDataWizard`=1); all `web/src/**/*.tsx` have **zero external `<a href="https://...">`** (only `href={`#step-`}` allowed — render copyable `<code>` + copy button!), zero `#hex`, zero `rgb()/rgba()`, zero `hsl()/hsla()`, zero TS `any`, zero `dangerouslySetInnerHTML`, zero `confirm/alert/prompt` (except `ProjectCodePage.tsx:203,231`), zero bare `✓`/`✗`; `styles.css` non-theme blocks zero raw color literals.
  - `web/src/lib/m2b_helpers.ts`: zero `import` / `export ... from`, Node 22 native erasable TS syntax only.
- **Commit hygiene:** Explicit paths only (`git add <file>...`), never `git add -A`.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (VM baseline from `AGENTS.md §1.1`, 2026-12-27: 1359 passed, 2 known VM baseline failures + 1 timing flake passing solo, 1 skipped).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs`.

## Review Focus

1. **`tests/test_recovery.py:1503` & `tests/test_monitor.py:411` signal-count locks**: Do NOT append `model.pull.progress` into `ALL_SIGNAL_EVENTS`. Keep `SIGNAL_MODELS`/`ALL_SIGNAL_EVENTS` strictly at 9 ADR-0021 events and put `ModelPullProgressSignal` in `AUX_SIGNAL_MODELS` merged into `ALL_JOB_SIGNAL_MODELS`. → **Task 2**.
2. **Cross-origin redirect auth leak & SSRF**: Both `core/model_pull.py` and `agent/dataset_hub.py` MUST set `follow_redirects=False`, loop at most 5 hops, strip `Authorization` whenever `(scheme, netloc)` changes, and reject loopback/private/link-local/reserved/mapped-IPv6 targets (only exempting the explicit user-configured mirror origin). → **Tasks 1, 3, 4**.
3. **Same-process `flock` deadlock on hub import**: Never call `build_data.py` or `data_workbench._run_phase2_rebuild` while holding `(runner.project_lock(name), f"edit:{name}")`. Commit `importer.run_import` + soft `profile` inside the dual lock, exit the `with locks.acquire(...)` block, then run Phase 2 rebuild & R2 audit. → **Task 4**.
4. **Template G3 `ABSOLUTE_PATH` false positives (`verify.py:87`)**: Never write `"/hf/hub/"` or `"/models/"` with a leading slash in `eval.py.tpl` or `serve/app.py.tpl` (code OR comments). Use `Path(...) / "hf" / "hub"`. → **Task 1**.
5. **Compatibility locks on `"huggingface"`, `HF_NOTE`, `test_agent_collect.py` hooks, and external `<a href>`**: `"huggingface"` must still return `422`, `HF_NOTE` must still contain `"HuggingFace"`, every monkeypatch hook in `test_agent_collect.py` must remain callable, and zero `.tsx` files may introduce `<a href="https://...">`. → **Tasks 3, 4, 5, 6**.

---

### Task 1: Unified Dual-Source Cache, Zero-Dep `core/model_pull.py` & Template Resolution

**Files:**
- Create: `src/ftflow/core/model_pull.py`
- Modify: `src/ftflow/core/models.py:76-104, 128-152, 182-224`
- Modify: `templates/project/eval.py.tpl:88-126`
- Modify: `templates/project/serve/app.py.tpl:399-437`
- Create: `tests/test_model_pull.py`
- Modify: `tests/test_pull.py:96-104, 118-130` (intentional offline contract update — zero live network!)
- Modify: `tests/test_models_cache.py` (extend for workspace HF cache + `model_cache_info`)
- Modify: `tests/test_eval.py` (extend for `HF_HUB_CACHE`/`HF_HOME`/`settings.json` `cache_root` + `<ws>/cache/hf/hub`)
- Verify: `tests/test_verify.py` (G1/G3 unchanged)

**Interfaces & Exact Rules:**
- `src/ftflow/core/model_pull.py` (all functions `<= 5` params and `<= 50` lines):
  - Module-level injectable `HTTP_TRANSPORT: httpx.BaseTransport | None = None`.
  - Constants: `CHUNK_BYTES = 65536`, `MAX_REDIRECT_HOPS = 5`, `DISK_MARGIN_BYTES = 64 * 1024 * 1024`, `DEFAULT_TIMEOUT_S = 60.0`.
  - Frozen dataclasses: `PullRequest(model_id, source, cache_root, *, root=None, revision=None, on_progress=None)`, `PullProgress(bytes_done, bytes_total, percent, speed_bps, eta_s, files_done, files_total, current_file)`, `RemoteFile(rel_path, size, sha256="")`.
  - `validate_rel_file_path(rel_path: str) -> Path`: rejects empty, leading `/`, `~`, `\`, `\x00`, `..` path parts.
  - `pull_model(req: PullRequest) -> dict[str, Any]`:
    1. Validate `models.is_safe_hub_id(req.model_id)` and `req.source in {"modelscope", "hf"}`.
    2. Load env/tokens via `settings.merged_hub_env(req.root)`; validate custom mirror (`hub.hf_mirror` / `hub.modelscope_domain`) via `settings.validate_url`; remember explicit mirror origin for SSRF exemption.
    3. Fetch file manifest from HF (`/api/models/{id}` or `/api/models/{id}/revision/{rev}`) or ModelScope (`/api/v1/models/{id}/repo/files`). Verify `config.json` exists in file list before downloading.
    4. Check `shutil.disk_usage(cache_root)` (creating `cache_root` parent only if needed); fail-closed `EXIT_SOURCE` if known total size + `DISK_MARGIN_BYTES` exceeds free bytes.
    5. Stream each file via manual `follow_redirects=False` hop loop (`max 5 hops`), stripping `Authorization` on cross-origin redirect and rejecting private/loopback/link-local/reserved/mapped-IPv6 targets (DNS + literal IP) unless matching explicit mirror origin.
    6. Write `64 KiB` chunks into staging dir under same cache root (`paths.assert_no_symlink_chain`), verify declared byte size and real upstream SHA-256 / LFS OID (when provided), verify `config.json` written, atomically `os.replace` / swap into `<cache_root>/models/<Org>--<Name>/snapshots/<rev>` or `<cache_root>/hf/hub/models--<Org>--<Name>/snapshots/<rev>`. Clean up staging on any failure; scrub secrets in all `FtwError` hints/messages.
    7. Emit `on_progress(PullProgress(...))` during streaming and final completion (`percent=100.0`).
- `src/ftflow/core/models.py`:
  - `resolve_snapshot`: `source == "hf"` checks `[pull_cache / "hf" / "hub", _hf_cache()]` with two-pass `for require_config in (True, False)`.
  - `is_model_cached`: checks `pull_cache / "hf" / "hub"` before `_hf_cache()` for HF (preserving `(FtwError, OSError)` safety).
  - `model_cache_info(root: Path, model_id: str, *, source: str = "modelscope", hf_id: str | None = None) -> dict[str, Any]`: returns `{cached, source, path, revision, files, bytes, has_config}` (swallows `(FtwError, OSError)`).
  - `pull(model_id, source, cache_root, *, root=None, on_progress=None)`:
    - Reject `source == "local"` with `"不用 pull"` message (`EXIT_SOURCE`, preserving `tests/test_pull.py:152-165`).
    - When `source == "modelscope"` and `on_progress is None` and `shutil.which("modelscope") is not None`: preserve existing CLI subprocess path (`tests/test_pull.py:46-88,106-116,133-150,168-183`).
    - Otherwise delegate to `model_pull.pull_model(...)`.
- `templates/project/eval.py.tpl:88-126` & `templates/project/serve/app.py.tpl:399-437`:
  - Pure stdlib helper `_read_workspace_cache_root(ws_dir: Path) -> Path | None` reading `<ws>/state/settings.json` `cache_root` (rejecting symlinks & relative `..`, swallowing `(OSError, json.JSONDecodeError, ValueError)`).
  - Search ModelScope (`<r>/models/<slug>/snapshots`, `MODELSCOPE_CACHE`, `Path.home() / ".cache" / "modelscope"`) and HF (`<r>/hf/hub/models--<slug>/snapshots`, `HF_HUB_CACHE`, `<HF_HOME>/hub`, `Path.home() / ".cache" / "huggingface" / "hub"`) in two passes (`require_config in (True, False)`), preserving all 4 direct subdirs `(("hub", "models"), ("hub",), ("models",), ())`. Zero leading-slash literal strings triggering `verify.ABSOLUTE_PATH`.

- [ ] **Step 1: Write failing tests**
  - Create `tests/test_model_pull.py` using `httpx.MockTransport` covering:
    - HF & ModelScope happy paths into `<cache>/hf/hub/models--Org--Name/snapshots/<rev>` and `<cache>/models/Org--Name/snapshots/<rev>` + progress callbacks reaching `100%`.
    - Cross-origin 302 redirect strips `Authorization` header (verified by inspecting second request headers).
    - Redirect to `http://127.0.0.1/x` or private IP rejected (when NOT explicit mirror); explicit custom mirror origin allowed.
    - `max 5 hops` exceeded rejected.
    - Path traversal (`../evil`, `/abs`, `a\\b`, `\x00`) and symlink target rejected.
    - SHA-256 / LFS OID mismatch, missing `config.json`, insufficient `disk_usage`, and secret scrubbing on error (`hf_secret_...` scrubbed).
  - Extend `tests/test_models_cache.py` for workspace `<ws>/cache/hf/hub` hit + `model_cache_info` fields & corrupt-settings resilience.
  - Extend `tests/test_eval.py` for `HF_HUB_CACHE`, `HF_HOME`, `<ws>/cache/hf/hub`, and `<ws>/state/settings.json` `cache_root` (plus `verify.ABSOLUTE_PATH` static check).
  - Update `tests/test_pull.py:96-104` and `:118-130`:
    - `:96-104` (`test_pull_without_modelscope_cli_falls_back_to_http_and_fails_offline`): with `shutil.which` returning `None` and `model_pull.HTTP_TRANSPORT` returning `503` (or `httpx.ConnectError`), asserts `main(["pull", "demo", "--model"]) == 4` with zero live network; add happy fallback assertion with mock manifest/file.
    - `:118-130` (`test_pull_supports_hf_source_via_mock_transport`): with `source: "hf"` and `model_pull.HTTP_TRANSPORT` mocked, asserts `main(["pull", "demo", "--model"]) == 0` and snapshot exists under `<ws>/cache/hf/hub/models--.../snapshots/...` (zero live network!).
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_model_pull.py tests/test_pull.py tests/test_models_cache.py tests/test_eval.py -q`
- [ ] **Step 3: Implement `core/model_pull.py`, update `core/models.py`, `eval.py.tpl`, and `serve/app.py.tpl`**
  - Verify `tests/test_verify.py` and `verify.ABSOLUTE_PATH` scan on rendered templates show 0 hits.
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_model_pull.py tests/test_pull.py tests/test_models_cache.py tests/test_eval.py tests/test_verify.py -q && uv run ruff check src/ftflow/core/model_pull.py src/ftflow/core/models.py tests/test_model_pull.py tests/test_pull.py tests/test_models_cache.py tests/test_eval.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/core/model_pull.py src/ftflow/core/models.py templates/project/eval.py.tpl templates/project/serve/app.py.tpl tests/test_model_pull.py tests/test_pull.py tests/test_models_cache.py tests/test_eval.py`
  - `git commit -m "feat(models): 支持双源流式原子拉取、安全重定向与统一 HF/MS 缓存解析"`

---

### Task 2: `KIND_MODEL_PULL`, `model.pull.progress` Signal, `model_pull_cli.py`, `worker.py` & `api/routes_models.py`

**Files:**
- Modify: `src/ftflow/core/runner.py:40-52, 70-79, 412-432` (add `KIND_MODEL_PULL = "model.pull"`, `TIMEOUT_BY_KIND`, `describe_model_pull`, `describe_for_kind` branch)
- Modify: `src/ftflow/core/jobs.py:562-586` (add `"model_pull:"` and `"data:hub_import:"` to `_EXACT_PROJECT_SCOPE_PREFIXES`)
- Modify: `src/ftflow/supervisor/service.py:224-241` (`run_dir=None` + inject `--job-id` for `KIND_MODEL_PULL`)
- Modify: `src/ftflow/supervisor/worker.py:170-194, 617` (`NO_AUTO_RESTART_KINDS` adds `runner.KIND_MODEL_PULL`; stdout parser for `[model-pull-progress] ` calling `monitor.append_signal`)
- Modify: `src/ftflow/supervisor/monitor/evaluator.py:46-56, 158-180, 321-338` (define `EVENT_MODEL_PULL_PROGRESS = "model.pull.progress"`, `ModelPullProgressSignal`, `AUX_SIGNAL_MODELS`, `ALL_JOB_SIGNAL_MODELS`; keep `SIGNAL_MODELS` & `ALL_SIGNAL_EVENTS` strictly at 9!)
- Modify: `src/ftflow/supervisor/monitor/__init__.py` (re-export `EVENT_MODEL_PULL_PROGRESS`, `ModelPullProgressSignal`, `ALL_JOB_SIGNAL_MODELS`)
- Create: `src/ftflow/runtime/model_pull_cli.py`
- Create: `src/ftflow/api/routes_models.py`
- Modify: `src/ftflow/api/app.py:20-40, 400-415` (import & mount `routes_models.build_router`)
- Create: `tests/test_api_models.py`
- Verify: `tests/test_recovery.py:1503`, `tests/test_monitor.py:411`, `tests/test_supervisor_lifecycle.py`

**Interfaces & Exact Rules:**
- `ModelPullProgressSignal(_DedupOptionalSignal)`:
  - `event: Literal["model.pull.progress"] = EVENT_MODEL_PULL_PROGRESS`
  - `model_id: str`, `source: str`, `bytes_done: int = Field(ge=0)`, `bytes_total: int | None = None`, `percent: float | None = Field(default=None, ge=0, le=100)`, `speed_bps: float = Field(default=0.0, ge=0)`, `eta_s: float | None = None`, `files_done: int = Field(default=0, ge=0)`, `files_total: int = Field(default=0, ge=0)`, `current_file: str = ""`.
- `src/ftflow/runtime/model_pull_cli.py`:
  - CLI args: `root project --job-id <id> --model-id <id> --source <modelscope|hf> [--revision <rev>]`.
  - Throttle helper emits `[model-pull-progress] <json>` to `sys.stdout` (`flush=True`) when `elapsed >= 0.25s`, OR `abs(percent - last_pct) >= 1.0`, OR `files_done != last_files_done`, OR `current_file != last_file`, OR final `percent == 100.0` (always scrubbed via `settings.scrub_secrets`).
  - Converge `EXIT_RUNTIME=9` and unexpected `Exception` to non-retryable `EXIT_SOURCE=4`. Zero import from `ftflow.supervisor`!
- `src/ftflow/supervisor/worker.py:170-194`:
  - Pass optional `signal_ctx: tuple[Path, jobs.Job] | None = None` to `_run_child` (keep backwards compat for existing tests calling `_run_child`). When a stdout line starts with `"[model-pull-progress] "`, scrub & JSON-parse safely, invoke `monitor.append_signal(root, job.id, monitor.EVENT_MODEL_PULL_PROGRESS, payload, project=job.project)`, and only write concise file-completion / 100% lines to `job.log_path` (avoid flooding log with 250ms JSON rows). Malformed lines are logged safely and never crash `_run_child`.
- `src/ftflow/api/routes_models.py`:
  - `GET /api/projects/{name}/models/cache` (optional query `model_id`, `source`, `hf_id`): validates `is_safe_hub_id` when supplied, returns `models.model_cache_info(...)` scrubbed.
  - `POST /api/projects/{name}/models/pull`: `ModelPullRequest(model_id: str | None = None, source: Literal["modelscope", "hf", "local"] | None = None, revision: str | None = None)` with `extra="forbid"`. Uses `Idempotency-Key` with scope `f"model_pull:{name}"`, releases claim in `except FtwError` and `except BaseException`. Rejects `source == "local"` with HTTP `422` (`EXIT_CONFIG` / `"本地路径无需拉取"`). Rejects unsafe `model_id` / `revision` with `422`. Calls `service.start_detached(root, name, runner.KIND_MODEL_PULL, command, argv=argv)` and returns `202` with `{job_id, status, kind, model_id, source, sse_url: f"/api/projects/{name}/jobs/{job_id}/events"}`.

- [ ] **Step 1: Write failing tests**
  - Create `tests/test_api_models.py` covering:
    - `ModelPullProgressSignal` validation + `len(monitor.ALL_SIGNAL_EVENTS) == 9` unchanged + `validate_signal` accepts `model.pull.progress`.
    - `model_pull_cli.py` throttling (`>= 250ms` / `>= 1%` / file boundary + final `100%`), zero `ftflow.supervisor` import, secret scrubbing, and `EXIT_RUNTIME` → `EXIT_SOURCE`.
    - `worker.py` `_run_child` parses `[model-pull-progress] ` lines into `state/signals/{job_id}.jsonl` and skips crashing on malformed JSON.
    - `POST /api/projects/{name}/models/pull`: missing `Idempotency-Key` → `400`, `source="local"` → `422`, bad `model_id` → `422`, valid `hf`/`modelscope` → `202` with `run_dir=None`, `NO_AUTO_RESTART_KINDS`, no GPU lock, idempotent replay returns `200`, failure releases idempotency claim.
    - `GET /api/projects/{name}/models/cache` returns `cached=False` then `cached=True` after mock snapshot creation.
    - `jobs.clear_project_idempotency` clears `"model_pull:{name}"` and `"data:hub_import:{name}"`.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_api_models.py -q`
- [ ] **Step 3: Implement `runner.py`, `jobs.py`, `service.py`, `worker.py`, `evaluator.py`, `monitor/__init__.py`, `runtime/model_pull_cli.py`, `api/routes_models.py`, and mount in `api/app.py`**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_api_models.py tests/test_monitor.py tests/test_recovery.py tests/test_supervisor_lifecycle.py -q && uv run ruff check src/ftflow/ tests/test_api_models.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/core/runner.py src/ftflow/core/jobs.py src/ftflow/supervisor/service.py src/ftflow/supervisor/worker.py src/ftflow/supervisor/monitor/evaluator.py src/ftflow/supervisor/monitor/__init__.py src/ftflow/runtime/model_pull_cli.py src/ftflow/api/routes_models.py src/ftflow/api/app.py tests/test_api_models.py`
  - `git commit -m "feat(models,api): 新增 KIND_MODEL_PULL、model.pull.progress 信号与拉取/缓存 API"`

---

### Task 3: Extensible `DatasetHubAdapter` Protocol, `modelscope` / `hf` Adapters, Planned Slots & Normalized `LICENSE_DENY`

**Files:**
- Create: `src/ftflow/agent/dataset_hub.py`
- Modify: `src/ftflow/agent/search.py:52-75, 128-140, 298-430`
- Modify: `src/ftflow/agent/tools.py:275-282` (`source: Literal["local", "workspace", "modelscope", "hf"] = "modelscope"`)
- Create: `tests/test_dataset_hub.py`
- Modify: `tests/test_agent_search.py` (extend for `hf`, normalized `LICENSE_DENY`, planned slots; preserve `:230-239` unchanged!)

**Interfaces & Exact Rules:**
- `src/ftflow/agent/dataset_hub.py` (all functions `<= 5` params and `<= 50` lines):
  - Injectable `HTTP_TRANSPORT: httpx.BaseTransport | None = None`.
  - License normalization helpers: `normalize_license(raw: Any) -> list[str]` and `is_denied_license(raw: Any) -> tuple[bool, list[str]]` (handles whitespace, punctuation, `CC BY-NC 4.0`, `gplv3`, `AGPLv3`, `lgplv3`, `cc_by_nc_sa_4.0`, list-valued SPDX expressions, `non commercial`, `research only`, `proprietary`).
  - Frozen dataclasses: `HubSearchOptions(limit=20, root=None)`, `HubPreviewOptions(limit=20, config=None, split=None, root=None)`, `HubDownloadOptions(max_bytes, root=None, config=None, split=None)`.
  - `DatasetHubAdapter(Protocol)`: `id`, `display_name`, `available`, `requires_token`, `note`, `search(query, options)`, `preview(dataset_id, options)`, `download(dataset_id, dest_dir, options)`.
  - `ModelScopeDatasetAdapter` (`id="modelscope"`, `available=True`): REST search, bounded streaming 20-row preview, and download (manual `follow_redirects=False`, cross-origin auth strip, SSRF check, secret scrubbing, `is_safe_hub_id`).
  - `HuggingFaceDatasetAdapter` (`id="hf"`, `available=True`):
    - `search`: `/api/datasets?search=...&limit=...`.
    - `preview`: datasets-server `/splits` + `/first-rows` (capped `<= 20` rows), falling back to raw-file bounded streaming read when datasets-server returns unavailable/unsupported.
    - `download`: JSONL / JSONL.GZ / JSON / CSV / XLSX via manual redirect-safe streaming with `max_bytes` cap; **Parquet-only fallback** via datasets-server `/rows` JSON batches written as JSONL (zero `pyarrow`/`datasets` deps!).
  - `PlannedSlotAdapter` for `"opendatalab"` and `"kaggle"` (`available=False`, honest metadata explaining not yet connected + token note; `search`/`preview`/`download` raise `FtwError(..., code=EXIT_CONFIG)` — zero fabricated data!).
  - Registry helpers: `list_adapters()`, `get_adapter(source_id)`.
- `src/ftflow/agent/search.py`:
  - `SEARCH_SOURCES = ("local", "workspace", "modelscope", "hf")` (do NOT add `"huggingface"`!).
  - Preserve `HF_NOTE` text containing `"HuggingFace"` when `source == "modelscope"` (`tests/test_agent_search.py:230-239`).
  - Re-export/delegate `normalize_license` and `is_denied_license`; apply in `_score_license` (`:128-140`) and `search()` (`:394-402`) so normalized deny variants land in `excluded_deny`.
  - When `source == "modelscope"` and `modelscope_resolver is None`, prefer `ModelScopeDatasetAdapter` (with clean fallback if callers inject `modelscope_resolver`). When `source == "hf"`, use `HuggingFaceDatasetAdapter` (or injectable `hub_resolver` for tests if needed).
- `src/ftflow/agent/tools.py:279`:
  - Update `DataSearchParams.source` to `Literal["local", "workspace", "modelscope", "hf"] = "modelscope"` (so `"huggingface"` stays rejected with `422`!).

- [ ] **Step 1: Write failing tests**
  - Create `tests/test_dataset_hub.py` (offline `MockTransport`) covering:
    - `list_adapters()` returns 4 entries (`modelscope`, `hf` available; `opendatalab`, `kaggle` `available=False` and raise `EXIT_CONFIG` on search/preview/download).
    - `normalize_license` / `is_denied_license` matrix: `"CC BY-NC 4.0"`, `"cc_by_nc_sa_4.0"`, `"gplv3"`, `"AGPL-3.0-only"`, `["mit", "cc-by-nc-4.0"]`, `"non commercial"` → denied; `"MIT"`, `"Apache-2.0"`, `"CC-BY-4.0"`, `"unknown"` → not denied.
    - HF preview via `/splits` + `/first-rows` and raw-file streaming fallback (bounded `<= 20` rows).
    - HF download for JSONL/CSV/JSONL.GZ + Parquet-only fallback via `/rows` JSON pagination + `max_bytes` overflow abort.
    - ModelScope REST search, bounded 20-row preview, and download + SSRF/cross-origin auth strip + `is_safe_hub_id`.
  - Extend `tests/test_agent_search.py` for `source="hf"`, normalized deny exclusion, while keeping `test_huggingface_layer_is_interface_only` (`:230-239`) passing unmodified!
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_dataset_hub.py tests/test_agent_search.py -q`
- [ ] **Step 3: Implement `agent/dataset_hub.py`, update `agent/search.py` and `agent/tools.py`**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_dataset_hub.py tests/test_agent_search.py -q && uv run ruff check src/ftflow/agent/dataset_hub.py src/ftflow/agent/search.py src/ftflow/agent/tools.py tests/test_dataset_hub.py tests/test_agent_search.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/agent/dataset_hub.py src/ftflow/agent/search.py src/ftflow/agent/tools.py tests/test_dataset_hub.py tests/test_agent_search.py`
  - `git commit -m "feat(data): 新增 DatasetHubAdapter 协议、HF/MS 适配器与归一化 LICENSE_DENY"`

---

### Task 4: Hardened `collect.py`, Hub Preview & Deadlock-Free One-Click Import API

**Files:**
- Modify: `src/ftflow/agent/collect.py:56, 137-166, 417-446, 517-541, 569-605, 626-656, 780-837`
- Modify: `src/ftflow/api/routes_data.py` (add `GET /api/datasets/hub/adapters`, `GET /api/projects/{name}/datasets/hub/preview`, `POST /api/projects/{name}/datasets/hub/import` + request model)
- Modify: `tests/test_agent_collect.py` (extend for `hf`, `LICENSE_DENY`, `_read_cache` traversal/symlink, `_collect_modelscope` hardening; keep ALL existing monkeypatch hooks & `:323-335` intact!)
- Modify: `tests/test_api_data.py` (extend for 3 new hub endpoints; keep `:253-258` `source="huggingface"` → `422` intact!)

**Interfaces & Exact Rules:**
- `src/ftflow/agent/collect.py`:
  - `SOURCE_TYPES = ("local", "http", "modelscope", "hf")`; `_spec_from_entry`, `_cache_dir`, and `_collect_one` handle `"hf"` via `dataset_hub.get_adapter("hf").download(...)` (when `dataset_id` is non-empty; also check `is_safe_hub_id`).
  - `plan_collect()` & `collect_sources()`: run `is_denied_license(spec.license)` on every spec; raise `FtwError(..., code=EXIT_CONFIG)` before writing/downloading a single byte (fail-closed!).
  - `_read_cache()` (`:581-603`): validate every `relative` key in `cache.json` (reject empty, leading `/`, `..`, `\`, `\x00`) and call `paths.assert_no_symlink_chain(cache_dir / relative, cache_dir)` before reading/copying; corrupt/unsafe cache entry triggers cache cleanup & miss.
  - `_collect_modelscope()` (`:517-540`): keep `shutil.which("modelscope")` check (`tests/test_agent_collect.py:323-335`!); pass `timeout=MODELSCOPE_TIMEOUT_S`, `env=env` from `settings.merged_hub_env(ws_root)`, scrub error detail with `settings.scrub_secrets`, and check downloaded directory total bytes against `limit` (cleanup + `EXIT_APPROVAL` if exceeded).
- `src/ftflow/api/routes_data.py`:
  - `GET /api/datasets/hub/adapters`: returns `{"adapters": dataset_hub.list_adapters()}`.
  - `GET /api/projects/{name}/datasets/hub/preview`: query params `source`, `dataset_id`, `limit: int = Query(default=20, ge=1, le=20)`, `config: str | None = None`, `split: str | None = None`. Validates `project_dir`, `is_safe_hub_id(dataset_id)`, adapter `available=True` (else `422`); marks `license_denied` & `denied_reasons` via `is_denied_license`; returns scrubbed preview JSON.
  - `POST /api/projects/{name}/datasets/hub/import`:
    - Request body `DatasetHubImportRequest(extra="forbid")`: `source: Literal["modelscope", "hf"]`, `dataset_id: str`, `confirm: bool = False`, `config: str | None = None`, `split: str | None = None`, `mapping: dict[str, str | None] | None = None`.
    - `Idempotency-Key` scope `f"data:hub_import:{name}"`, releasing claim on `except FtwError` / `except BaseException`.
    - R4 gate: `confirm=False` returns HTTP `409` (`ERROR_APPROVAL_REQUIRED`, `EXIT_APPROVAL`).
    - Server-side `LICENSE_DENY` check (via adapter metadata lookup before download AND manifest check): denied license returns HTTP `422` (`EXIT_CONFIG`).
    - Download into isolated staging temp dir outside `datasets/` (with `SIZE_LIMIT_BYTES` cap, `try/finally` cleanup).
    - **Phase 1 (inside `with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):`)**: `_ensure_project_idle(root, name)` → `importer.run_import(proj_dir, staged_file, fmt=..., options=ImportOptions(mapping=clean_mapping, origin=f"{payload.source}:{payload.dataset_id}"))` → soft `profile.generate_profile(proj_dir)` (catch & log warning without failing import).
    - **Phase 2 (AFTER exiting dual lock — zero deadlock!):** call `data_workbench._run_phase2_rebuild(root, proj_dir, name, rows)` (or thin public `data_workbench.run_phase2_rebuild` wrapper if preferred — wait: `data_workbench.py` is frozen, so call `_run_phase2_rebuild` directly or keep helper concise in `routes_data.py` calling `runner.describe_build` + `runner.execute` + `audit.audit_overlaps` — calling `data_workbench._run_phase2_rebuild` avoids duplicating Phase 2 logic per `AGENTS.md §4 #8` while leaving `data_workbench.py` untouched!).

- [ ] **Step 1: Write failing tests**
  - Extend `tests/test_agent_collect.py`:
    - `LICENSE_DENY` normalized variant (`"CC BY-NC 4.0"`) fails `plan_collect` & `collect_sources` with `EXIT_CONFIG=2` and writes zero files.
    - `_read_cache` rejects `../escape` and symlink inside `cache_dir` (treats as miss/clears cache).
    - `_collect_modelscope` enforces timeout, passes scrubbed hub env, scrubs token in stderr, enforces `limit`.
    - `source="hf"` collects via mocked `dataset_hub.HTTP_TRANSPORT`.
  - Extend `tests/test_api_data.py`:
    - `GET /api/datasets/hub/adapters` returns 4 adapters (`opendatalab`/`kaggle` `available=False`).
    - `GET /api/projects/{name}/datasets/hub/preview` rejects `limit=21` (`422`), rejects `source="huggingface"` (`422`), rejects `source="opendatalab"` (`422`), returns `<= 20` rows & `license_denied=True` when denied.
    - `POST /api/projects/{name}/datasets/hub/import`: missing `Idempotency-Key` (`400`), `confirm=False` (`409`), `LICENSE_DENY` (`422`), busy project (`409`/`EXIT_CONCURRENT`), valid `confirm=true` completes import + snapshot + soft profile + **post-lock** Phase 2 rebuild & R2 audit (verify `build_data.py` runs outside lock and temp staging dir is deleted!).
    - Re-run existing `test_dataset_search_validations` (`:235-258`) and `test_collect_modelscope_without_cli_exits_4` (`:323-335`).
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_agent_collect.py tests/test_api_data.py -q`
- [ ] **Step 3: Implement `collect.py` hardening and `routes_data.py` hub endpoints**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_agent_collect.py tests/test_api_data.py tests/test_data_workbench.py -q && uv run ruff check src/ftflow/agent/collect.py src/ftflow/api/routes_data.py tests/test_agent_collect.py tests/test_api_data.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/agent/collect.py src/ftflow/api/routes_data.py tests/test_agent_collect.py tests/test_api_data.py`
  - `git commit -m "feat(data,api): 加固 collect 安全护栏并新增公开数据集预览与防死锁一键导入 API"`

---

### Task 5: Frontend `m2b_helpers.ts`, API Client & Dual-Source `ModelPullCard`

**Files:**
- Create: `web/src/lib/m2b_helpers.ts` (zero `import`, Node 22 native erasable TS syntax only)
- Modify: `web/src/lib/api.ts` (append types & 5 functions: `fetchModelCache`, `startModelPull`, `fetchDatasetHubAdapters`, `previewDatasetHub`, `importDatasetHub`; reuse `streamJobEvents` at `:5161`)
- Create: `web/src/components/ModelPullCard.tsx`
- Modify: `web/src/components/ModelConfigPanel.tsx` (mount `<ModelPullCard />` cleanly while preserving **ALL 16 anchors**!)
- Modify: `web/src/components/ModelCatalogModal.tsx` (show optional cache size/revision hint & pull button callback while preserving **ALL 11 anchors**!)

**Interfaces & Exact Rules:**
- `web/src/lib/m2b_helpers.ts`:
  - Pure exported helpers: `formatBytes(bytes: number | null)`, `formatSpeed(bps: number | null)`, `formatEta(seconds: number | null)`, `clampProgressPercent(pct: number | null)`, `parseModelPullProgress(eventName: string, data: unknown)`, `normalizeLicenseClient(raw: unknown)`, `isLicenseDeniedClient(raw: unknown)`, `hubSourceLabel(source: string)`, `isPullableSource(source: string)`.
- `web/src/components/ModelPullCard.tsx`:
  - Props: `name`, `token`, `modelId`, `modelSource`, `onCachedChanged`, `onOpenLog`, `onAuthError` (keep React props clean & strictly typed, zero `any`).
  - Uses `streamJobEvents` (`api.ts:5161`) — **zero `new EventSource`!**
  - Displays current cache status (`已缓存` / `未缓存`, revision, file count, human size) from `fetchModelCache`.
  - When `modelSource === "local"`: shows clear message「本地路径无需拉取」and disables pull button.
  - When `modelSource` is `"modelscope"` or `"hf"`: pull button sends `POST /api/projects/{name}/models/pull` with fresh/rotated `Idempotency-Key`, subscribes to `streamJobEvents`, listens to `model.pull.progress` to update progress bar, percent, speed, ETA, current file; on `job.finished` refreshes `fetchModelCache` and calls `onCachedChanged()` so `ModelConfigPanel` / `ModelCatalogModal` immediately show「已缓存」.
  - Uses `mountedRef`, `onAuthErrorRef`, project-switch epoch cleanup (closing stream on unmount or project/model switch).
  - **Zero** `#hex`/`rgb`/`hsl`/TS `any`/`window.confirm`/`dangerouslySetInnerHTML`/external `<a href>`/bare `✓`/`✗`.

- [ ] **Step 1: Implement `web/src/lib/m2b_helpers.ts` and extend `web/src/lib/api.ts`**
- [ ] **Step 2: Create `web/src/components/ModelPullCard.tsx` and wire into `ModelConfigPanel.tsx` & `ModelCatalogModal.tsx`**
  - Verify all 16 `ModelConfigPanel` anchors and all 11 `ModelCatalogModal` anchors remain verbatim.
- [ ] **Step 3: Check build & existing M1-C/M1-D/M1-E/M2-A scripts**
  - `pnpm -C web build && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs`
- [ ] **Step 4: Commit**
  - `git add web/src/lib/m2b_helpers.ts web/src/lib/api.ts web/src/components/ModelPullCard.tsx web/src/components/ModelConfigPanel.tsx web/src/components/ModelCatalogModal.tsx`
  - `git commit -m "feat(web): 新增双源模型拉取进度卡片 ModelPullCard 与缓存状态联动"`

---

### Task 6: `PublicDatasetPanel`, `#step-1` Wiring, CSS Tokens & `check_m2b_hub.mjs`

**Files:**
- Create: `web/src/components/PublicDatasetPanel.tsx`
- Modify: `web/src/App.tsx` (mount `<PublicDatasetPanel />` inside `#step-1` strictly **after** `<SynthDataWizard />` at `:1870` and **before** `<div id="step-2">` at `:1884`, wiring `onDataChanged={handleDataOrConfigChanged}` and `onAuthError={handleChildAuthError}`)
- Modify: `web/src/styles.css` (append `pull-*` and `hub-*` classes using CSS theme tokens ONLY — zero raw color literals!)
- Create: `web/scripts/check_m2b_hub.mjs` (10th frontend check script)

**Interfaces & Exact Rules:**
- `web/src/components/PublicDatasetPanel.tsx`:
  - Loads adapters via `fetchDatasetHubAdapters`: enables `modelscope` & `hf`, shows `opendatalab` & `kaggle` disabled with badge「规划中 / 未接入」and honest note.
  - Keyword search calls existing `POST /api/projects/{name}/datasets/searches` (`source: "modelscope" | "hf"`), supports license filter chips, renders `excluded_deny` count, and renders dataset ID/source as **copyable `<code>` + copy button (ZERO `<a href="https://...">`!)**.
  - Clicking「预览前 20 行」calls `previewDatasetHub`, displays bounded 20-row table with license badge & `license_denied` banner.
  - 「一键导入」disabled when `license_denied` is true; clicking opens an **in-page R4 confirmation modal** (`role="dialog"`, `aria-modal="true"`, never `window.confirm`), then sends `importDatasetHub` with `confirm: true` and rotated `Idempotency-Key` ref. Displays import summary (`rows`, `snapshot`, `rebuilt`, `leakage` / `rebuild_error`) and calls `onDataChanged()`.
  - Full hygiene compliance: zero `#hex`/`rgb`/`hsl`/TS `any`/`new EventSource`/`window.confirm`/`dangerouslySetInnerHTML`/external `<a href>`/bare `✓`/`✗`.
- `web/scripts/check_m2b_hub.mjs`:
  - Imports & runtime-tests every pure helper from `../src/lib/m2b_helpers.ts`.
  - Scans `ModelPullCard.tsx` and `PublicDatasetPanel.tsx` for zero `#hex`/`rgb`/`hsl`/TS `any`/`dangerouslySetInnerHTML`/`new EventSource`/`confirm|alert|prompt`/external `<a href>`/bare `✓`/`✗`.
  - Asserts `styles.css` non-theme blocks have zero raw colors and every `pull-*` / `hub-*` class referenced in `ModelPullCard.tsx` / `PublicDatasetPanel.tsx` exists in `styles.css`.
  - Asserts `App.tsx` `#step-1` order: `<DataLabPanel` < `<SynthDataWizard` < `<PublicDatasetPanel` < `id="step-2"`, exact JSX counts (`ExportDeployPanel`=1, `DevExportCard`=2, `PlaygroundPanel`=3, `DataReports`=3, `SynthDataWizard`=1, `PublicDatasetPanel`=1).
  - Asserts `api.ts` exports all 5 new functions (`fetchModelCache`, `startModelPull`, `fetchDatasetHubAdapters`, `previewDatasetHub`, `importDatasetHub`).

- [ ] **Step 1: Create `PublicDatasetPanel.tsx`, mount in `App.tsx` `#step-1`, append `pull-*`/`hub-*` CSS tokens to `styles.css`**
- [ ] **Step 2: Create `web/scripts/check_m2b_hub.mjs`**
- [ ] **Step 3: Run full Frontend Gate (all 10 check scripts + `pnpm -C web build`)**
  - `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs`
- [ ] **Step 4: Run full Backend Gate**
  - `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add web/src/components/PublicDatasetPanel.tsx web/src/App.tsx web/src/styles.css web/scripts/check_m2b_hub.mjs`
  - `git commit -m "feat(web): 新增 PublicDatasetPanel 检索预览导入工作台与 check_m2b_hub 自检"`
