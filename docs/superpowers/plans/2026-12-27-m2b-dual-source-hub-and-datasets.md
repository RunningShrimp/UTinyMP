# M2-B Dual-Source Model Pull & Extensible Public Dataset Hub Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M2-B (`REQ-ECO-002`, `REQ-ECO-003`): unified dual-source cache layout (`<ws>/cache/models/...` + `<ws>/cache/hf/hub/...` matching `adapters/container.py:248`) and standalone G1/G3 template resolution (`eval.py.tpl`, `serve/app.py.tpl`); zero-dependency streaming `core/model_pull.py` (HF + ModelScope REST via `httpx`, manual cross-origin auth-stripping redirects, SSRF private-IP rejection, relative-path & symlink checks, 64 KiB staging, size/SHA-256 verification, `config.json` check, disk-space preflight, atomic swap); `KIND_MODEL_PULL` detached job (`run_dir=None`, `--job-id`, `NO_AUTO_RESTART_KINDS`, stdout-throttled `model.pull.progress` signals via `worker.py`, `api/routes_models.py`); extensible `DatasetHubAdapter` Protocol & registry (`modelscope`, `hf`, metadata-only planned slots `opendatalab`/`kaggle` per `OQ-03` decision A1); normalized `LICENSE_DENY` enforcement in `search.py` and `collect.py`; hardened `collect.py` + 20-row bounded preview + deadlock-free two-phase one-click import API (`routes_data.py`); and `ModelPullCard` + `PublicDatasetPanel` Web UI keeping all 9 existing `web/scripts/check_*.mjs` green plus new `check_m2b_hub.mjs`.

**Architecture:** Strictly obey `AGENTS.md §3.1`, `AGENTS.md §4 #2`, `AGENTS.md §4 #8`, and `scripts/fitness_check.sh`:
- `src/ftflow/core/model_pull.py` (new) + `src/ftflow/core/models.py` stay leaf-level domain modules (zero imports from `api`/`supervisor`/`runtime`/`agent`/`deploy`/`cli`).
- `src/ftflow/runtime/model_pull_cli.py` (new) emits throttled `[model-pull-progress] <json>` lines to `sys.stdout` (zero cross-plane `runtime` → `supervisor` import); `src/ftflow/supervisor/worker.py` parses that prefix to persist `model.pull.progress` via `monitor.append_signal` (single-writer for both `job.log_path` and `state/signals/{job_id}.jsonl`).
- `src/ftflow/agent/dataset_hub.py` (new) defines `DatasetHubAdapter` Protocol + registry (`modelscope`, `hf`, planned `opendatalab`, planned `kaggle`) AND owns `LICENSE_DENY`/`LICENSE_ALLOW`/`LICENSE_UNKNOWN`/`normalize_license`/`is_denied_license`. Strict acyclic `agent/` DAG: `dataset_hub.py` MUST NOT import `search.py` or `collect.py`; `collect.py` imports `dataset_hub.py`; `search.py` imports `collect.py` and `dataset_hub.py` (re-exporting license symbols).
- `src/ftflow/api/routes_models.py` (new, mounted in `src/ftflow/api/app.py:400-414`) exposes `GET /api/projects/{name}/models/cache` and `POST /api/projects/{name}/models/pull`; `src/ftflow/api/routes_data.py` adds `GET /api/datasets/hub/adapters`, `GET /api/projects/{name}/datasets/hub/preview`, and `POST /api/projects/{name}/datasets/hub/import` (pre-download `_ensure_project_idle`, then dual lock with re-check for `run_import` + soft `profile`, then **release dual lock before** Phase 2 rebuild & R2 audit).
- `web/src/lib/m2b_helpers.ts` (new, zero-import erasable TS) + `web/src/components/ModelPullCard.tsx` (new) + `web/src/components/PublicDatasetPanel.tsx` (new) use existing `streamJobEvents` (`web/src/lib/api.ts:5161`), zero `new EventSource`, zero external `<a href="https://...">`, and preserve every M1-A~E and M2-A anchor.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, PyYAML, FastAPI, httpx, openpyxl, SQLite, pytest, ruff, mypy — zero new Python deps, `uv.lock` stays 35 pkgs), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm` — zero new npm deps), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md` (`REQ-ECO-002` lines 158/361, `REQ-ECO-003` lines 159/362, `§13 OQ-03` archived) · **ADR:** `docs/adr/0030-m2b-dual-source-hub-and-datasets.md`

## Global Constraints

- **Frozen files (zero diff vs `413e8c2`):** `pyproject.toml`, `uv.lock` (35 packages), `web/package.json`, `web/pnpm-lock.yaml`, `src/ftflow/core/assets/tutorial/raw.jsonl`, `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, `src/ftflow/adapters/container.py`, `src/ftflow/core/settings.py`, `src/ftflow/core/importer.py`, `src/ftflow/core/data_workbench.py`, `src/ftflow/api/routes_projects.py`, `src/ftflow/api/routes_ops.py`, `web/src/lib/chat.ts`, `web/src/components/{DataLabPanel,SynthDataWizard,DataReports,PlaygroundPanel,ExportDeployPanel,DevExportCard,HomeView}.tsx`.
- **Environment:** If `~/.cache/uv` is unwritable, set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` (`AGENTS.md §1.1`).
- **Function limits (`AGENTS.md §4 #2`):** Every new or refactored function, method, helper, and route handler MUST stay `<= 5` parameters (group options into frozen dataclasses such as `PullRequest`, `PullProgress`, `HubSearchOptions`, `HubPreviewOptions`, `HubDownloadOptions`) and `<= 50` lines.
- **Layer & engine purity (`scripts/fitness_check.sh`):** Zero reverse imports (`api`/`supervisor`/`runtime`/`agent`/`deploy`/`cli`) in `src/ftflow/core/`, zero `supervisor` imports in `src/ftflow/deploy/`, zero `"llamafactory"`/`"unsloth"` literals in `src/ftflow/core/` outside `core/spec.py`. Also keep `runtime/model_pull_cli.py` free of `ftflow.supervisor` imports (`AGENTS.md §3.1`), and keep `agent/dataset_hub.py` free of `search.py`/`collect.py` imports (strictly acyclic DAG).
- **Zero fabricated data/digests/prices:** Never fabricate SHA-256 digests, model sizes, official API responses, or fake dataset previews for `opendatalab` / `kaggle` (or any provider). Upstream SHA-256/LFS OID checks run strictly when upstream supplies real values.
- **Critical repo-verified compatibility locks:**
  1. `src/ftflow/adapters/container.py:248` sets `HF_HOME={CACHE_DIR}/hf` → workspace HF cache MUST live at `<cache_root>/hf/hub/models--<Org>--<Name>/snapshots/<rev>`.
  2. `tests/test_models_cache.py:21-116` locks `models.is_model_cached` resilience on `(FtwError, OSError)`, `config.json` requirement, local cwd collision safety, and backward-compatible `models.is_safe_hub_id` (`models.py:114-122`). Hub API/pull/collect call sites additionally use new `models.validate_strict_hub_id` (1–2 segments matching `^[A-Za-z0-9][A-Za-z0-9._-]*$`), `urllib.parse.quote(seg, safe="")`, and `models.validate_revision` (`^[A-Za-z0-9._-]{1,128}$`, excluding `.`/`..`).
  3. `tests/test_eval.py:212-248` and `:627-682` lock `verify.ABSOLUTE_PATH` (`core/verify.py:82-88,301`), pure stdlib G1, two-pass `require_config`, and all 4 direct subdirs `(("hub", "models"), ("hub",), ("models",), ())`. Avoid any leading-slash literal like `"/hf/hub/"` or `"/models/"` even in comments (`verify.py:87`).
  4. `tests/test_pull.py:46-88,106-116,133-150,168-183` rely on the existing `fake_modelscope` CLI path when `source == "modelscope"`, `on_progress is None`, and `shutil.which("modelscope")` is non-empty. **Intentionally updated in Task 1 (offline `MockTransport`, zero live network!):** `tests/test_pull.py:96-104` and `:118-130`.
  5. `tests/test_recovery.py:1503` asserts `len(monitor.ALL_SIGNAL_EVENTS) == 9` and `tests/test_monitor.py:411` asserts `seen_events == set(monitor.ALL_SIGNAL_EVENTS)`! Keep `SIGNAL_MODELS` and `ALL_SIGNAL_EVENTS` strictly at the 9 ADR-0021 core events; register `model.pull.progress` in `AUX_SIGNAL_MODELS` + `ALL_JOB_SIGNAL_MODELS` (checked in **both** `evaluator.py:175` and `:332`).
  6. `tests/test_api_data.py:253-258` asserts `source="huggingface"` returns HTTP **`422`**! Use **`"hf"`** everywhere (`agent/tools.py:279`, `agent/search.py:52`, `agent/collect.py:56`, `dataset_hub.py`, API, UI).
  7. `tests/test_agent_search.py:230-239` asserts `any("HuggingFace" in note for note in result["notes"])` when `source == "modelscope"`: keep `HF_NOTE` (`agent/search.py:59-62,420`) containing `"HuggingFace"`.
  8. `tests/test_agent_collect.py` monkeypatch hooks MUST stay intact: `collect._open_url` (`:62,268`), `collect.SIZE_LIMIT_BYTES` (`:150,162`), `collect.socket.getaddrinfo` (`:294`), `collect.shutil.which` (`:327`), `collect._collect_http` (`:397`), `collect._local_source` (`:516`), and `test_collect_modelscope_without_cli_exits_4` (`:323-335`, where `"owner/name"` at `:330` passes `validate_strict_hub_id`).
  9. `src/ftflow/core/jobs.py:562-594`: register `"model_pull:"` and `"data:hub_import:"` in `_EXACT_PROJECT_SCOPE_PREFIXES`.
  10. Dual-lock ordering everywhere (`core/data_workbench.py:645,694` uses `_ensure_idle` at `:115`; `api/routes_data.py:308,776` uses `_ensure_project_idle` at `:282`): `(runner.project_lock(name), f"edit:{name}")`, with **pre-download `_ensure_project_idle(root, name)`** before staging download AND re-checked inside the dual lock; **Phase 2 `build_data.py` + R2 audit strictly AFTER releasing the dual lock**.
- **Frontend static guards (verified across all 9 existing `web/scripts/check_*.mjs`):**
  - `check_m1c_data_selector.mjs:360-375`: **11 `ModelCatalogModal` anchors** (`fetchModelCatalog`, `CATALOG_SERIES`, `filterCatalogModels`, `catalogTierLabel`, `validateConfigDraft`, `已缓存`, `maxLength={128}`, `mountedRef`, `onErrorRef`, `role="dialog"`, `aria-modal="true"`).
  - `check_m1c_data_selector.mjs:390-410`: **16 `ModelConfigPanel` anchors** (`parseDriftConflict`, `force_overwrite: true`, `newIdempotencyKey`, `PRESET_NOTE`, `disabled={isMps}`, `validateConfigDraft`, `saveProjectConfig`, `ModelCatalogModal`, `DriftConflictModal`, `mountedRef`, `onErrorRef`, `draft.method !== savedMeta.method`, `savedSpecOverride`, `effectiveSpec`, `specAtSaveRef`, `正在加载当前工程配置`).
  - `check_m1c_data_selector.mjs:446-479` & `check_m2a_distill.mjs:409-424`: `#step-1` ordering `<DataLabPanel` (`App.tsx:1846`) < `<SynthDataWizard` (`:1870`) < `<PublicDatasetPanel` < `id="step-2"` (`:1884`); `devSlice` (`:2050-2070`) contains zero `<details>`.
  - `check_m1d_monitoring.mjs:411-420`: `new EventSource` strictly `1` in `src/lib/chat.ts:287` and `0` elsewhere; reuse `streamJobEvents` (`src/lib/api.ts:5161`).
  - `check_m1e_eval_export.mjs:221-274,397-460` & `check_m2a_distill.mjs:484-519`: exact self-closing JSX counts (`ExportDeployPanel`=1, `DevExportCard`=2, `PlaygroundPanel`=3, `DataReports`=3, `SynthDataWizard`=1); all `web/src/**/*.tsx` have **zero external `<a href="https://...">`** (only `href={`#step-`}` allowed — render copyable `<code>` + copy button!), zero `#hex` (NOTE: `check_m1e_eval_export.mjs:405-406` scans **raw `content`**, NOT comment-stripped — avoid hex-like `#...` and `rgb()/rgba()` tokens even inside `.tsx` comments!), zero `rgb()/rgba()`, zero `hsl()/hsla()`, zero TS `any`, zero `dangerouslySetInnerHTML`, zero `confirm/alert/prompt` (except `ProjectCodePage.tsx:203,231`), zero bare `✓`/`✗`; `styles.css` non-theme blocks zero raw color literals.
  - `web/src/lib/m2b_helpers.ts`: zero `import` / `export ... from`, Node 22 native erasable TS syntax only.
- **Commit hygiene:** Explicit paths only (`git add <file>...`), never `git add -A`.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (VM baseline from `AGENTS.md §1.1`, 2026-12-27: 1359 passed, 2 known VM baseline failures + 1 timing flake passing solo, 1 skipped).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs`.

## Review Focus

1. **`tests/test_recovery.py:1503` & `tests/test_monitor.py:411` signal-count locks + envelope spoof guard**: Do NOT append `model.pull.progress` into `ALL_SIGNAL_EVENTS`. Keep `SIGNAL_MODELS`/`ALL_SIGNAL_EVENTS` strictly at 9 ADR-0021 events, put `ModelPullProgressSignal` in `AUX_SIGNAL_MODELS` merged into `ALL_JOB_SIGNAL_MODELS` (checked in BOTH `evaluator.py:175` and `:332`), and in `worker.py` scrub before `json.loads`, whitelist ONLY `ModelPullProgressSignal` fields (dropping `seq`/`event`/`at`/`job_id`/`project`/`dedup_key`), cap `current_file <= 256`, catch `(ValueError, OSError, FtwError)`, and pass `signal_ctx=(root, job)` from `_run_with_restart` (`:658,691`). → **Task 2**.
2. **Cross-origin redirect auth leak, bare mirror domain & SSRF**: Both `core/model_pull.py` and `agent/dataset_hub.py` (reusing `model_pull` helper) MUST prepend `"https://"` when `"://"` is absent before passing bare `hub.modelscope_domain` to `settings.validate_url`, set `follow_redirects=False`, loop at most 5 hops, compare normalized `(scheme.lower(), hostname.lower(), effective_port)` (`http→80`, `https→443`) for BOTH `Authorization` stripping AND mirror SSRF exemption, and reject loopback/private/link-local/reserved/mapped-IPv6 targets (exempting **only** explicit `settings.json` `hub.hf_mirror`/`hub.modelscope_domain` origins, NOT env-only `HF_ENDPOINT`/`MODELSCOPE_ENDPOINT`). → **Tasks 1, 3, 4**.
3. **Same-process `flock` deadlock & pre-download busy check on hub import**: In `routes_data.py`, call `_ensure_project_idle(root, name)` BEFORE downloading to staging temp dir (fail fast `409`), and re-check `_ensure_project_idle` inside `(runner.project_lock(name), f"edit:{name}")`. Never call `build_data.py` or `data_workbench._run_phase2_rebuild` while holding the dual lock. Commit `importer.run_import` + soft `profile`, exit `with locks.acquire(...)`, then run Phase 2 rebuild & R2 audit. → **Task 4**.
4. **Template G3 `ABSOLUTE_PATH` false positives (`verify.py:87`) & `_read_workspace_cache_root` safety**: Never write `"/hf/hub/"` or `"/models/"` with a leading slash in `eval.py.tpl` or `serve/app.py.tpl` (code OR comments). Use `Path(...) / "hf" / "hub"`. Check `".." in Path(configured).parts` unconditionally (even with `~`), constrain relative `cache_root` inside `ws_dir.resolve()`, reject symlinks on `ws_dir`, `ws_dir / "state"`, and `ws_dir / "state" / "settings.json"`. → **Task 1**.
5. **Compatibility locks on `"huggingface"`, `HF_NOTE`, `test_agent_collect.py` hooks, acyclic `agent/` DAG, and external `<a href>` / raw `#...` comments**: `"huggingface"` must still return `422`, `HF_NOTE` must still contain `"HuggingFace"`, `dataset_hub.py` must NOT import `search.py` or `collect.py`, every monkeypatch hook in `test_agent_collect.py` must remain callable, zero `.tsx` files may introduce `<a href="https://...">`, and `.tsx` comments must avoid hex-like `#...` tokens (`check_m1e_eval_export.mjs:405-406`). → **Tasks 3, 4, 5, 6**.

---

### Task 1: Unified Dual-Source Cache, Zero-Dep `core/model_pull.py` & Template Resolution

**Files:**
- Create: `src/ftflow/core/model_pull.py`
- Modify: `src/ftflow/core/models.py:76-104, 114-122, 128-152, 182-224` (keep `is_safe_hub_id` backward-compatible; add `validate_strict_hub_id` & `validate_revision`)
- Modify: `templates/project/eval.py.tpl:88-126`
- Modify: `templates/project/serve/app.py.tpl:399-437`
- Create: `tests/test_model_pull.py`
- Modify: `tests/test_pull.py:96-104, 118-130` (intentional offline contract update — zero live network!)
- Modify: `tests/test_models_cache.py` (extend for workspace HF cache, `model_cache_info`, `validate_strict_hub_id`, `validate_revision`)
- Modify: `tests/test_eval.py` (extend for `HF_HUB_CACHE`/`HF_HOME`/`settings.json` `cache_root` safety + `<ws>/cache/hf/hub`)
- Verify: `tests/test_verify.py` (G1/G3 unchanged)

**Interfaces & Exact Rules:**
- `src/ftflow/core/model_pull.py` (all functions `<= 5` params and `<= 50` lines):
  - Module-level injectable `HTTP_TRANSPORT: httpx.BaseTransport | None = None`.
  - Constants: `CHUNK_BYTES = 65536`, `MAX_REDIRECT_HOPS = 5`, `DISK_MARGIN_BYTES = 64 * 1024 * 1024`, `DEFAULT_TIMEOUT_S = 60.0`.
  - Frozen dataclasses: `PullRequest(model_id, source, cache_root, *, root=None, revision=None, on_progress=None)`, `PullProgress(bytes_done, bytes_total, percent, speed_bps, eta_s, files_done, files_total, current_file)`, `RemoteFile(rel_path, size, sha256="")`.
  - Shared origin/redirect/SSRF helpers (reused by `agent/dataset_hub.py`, keeping `core/settings.py` frozen):
    - `normalize_origin(url: str) -> tuple[str, str, int]` returning `(scheme.lower(), hostname.lower(), effective_port)` (defaulting `http→80`, `https→443`).
    - `normalize_mirror_url(raw: str, label: str) -> str`: prepends `"https://"` when `"://"` is absent before passing bare `hub.modelscope_domain` (`settings.py:216-230,501-502`) to `settings.validate_url` (`settings.py:199-214`).
    - Exempt **only** explicit `settings.json` mirror origins (`hub.hf_mirror`, `hub.modelscope_domain`) from private/loopback redirect checks — **NOT** arbitrary env-only `HF_ENDPOINT` / `MODELSCOPE_ENDPOINT`.
  - `validate_rel_file_path(rel_path: str) -> Path`: rejects empty, leading `/`, `~`, `\`, `\x00`, `..` path parts.
  - `pull_model(req: PullRequest) -> dict[str, Any]`:
    1. Validate `models.validate_strict_hub_id(req.model_id)`, `req.source in {"modelscope", "hf"}`, and (if provided) `models.validate_revision(req.revision)`; URL-encode each hub-ID segment via `urllib.parse.quote(seg, safe="")`.
    2. Load env/tokens via `settings.merged_hub_env(req.root)`; validate explicit `settings.json` mirrors via `normalize_mirror_url` and record allowed `(scheme, host, port)` exemption tuples.
    3. Fetch file manifest from HF (`/api/models/{quoted_id}` or `/api/models/{quoted_id}/revision/{rev}`) or ModelScope (`/api/v1/models/{quoted_id}/repo/files`). Validate **upstream API-returned** `revision` via `models.validate_revision` before interpolating `/revision/{rev}` or `snapshots/{rev}`. Verify `config.json` exists in file list before downloading.
    4. Check `shutil.disk_usage(cache_root)` (creating `cache_root` parent only if needed); fail-closed `EXIT_SOURCE` if known total size + `DISK_MARGIN_BYTES` exceeds free bytes.
    5. Stream each file via manual `follow_redirects=False` hop loop (`max 5 hops`), comparing normalized `(scheme.lower(), hostname.lower(), effective_port)` to strip `Authorization` on cross-origin redirect AND check mirror SSRF exemption (so `http://127.0.0.1:8080` never exempts `http://127.0.0.1:9999`), rejecting private/loopback/link-local/reserved/mapped-IPv6 targets (DNS + literal IP) unless matching explicit `settings.json` mirror origin.
    6. Write `64 KiB` chunks into staging dir under same cache root (`paths.assert_no_symlink_chain`), verify declared byte size and real upstream SHA-256 / LFS OID (when provided), verify `config.json` written, atomically `os.replace` / swap into `<cache_root>/models/<Org>--<Name>/snapshots/<rev>` or `<cache_root>/hf/hub/models--<Org>--<Name>/snapshots/<rev>`. Clean up staging on any failure; scrub secrets in all `FtwError` hints/messages.
    7. Emit `on_progress(PullProgress(...))` during streaming and final completion (`percent=100.0`).
- `src/ftflow/core/models.py`:
  - Keep `is_safe_hub_id` (`:114-122`) backward-compatible for `tests/test_models_cache.py`.
  - Add `validate_strict_hub_id(hub_id: str) -> str`: 1–2 segments each matching `^[A-Za-z0-9][A-Za-z0-9._-]*$` (rejecting `.`/`..`/`?`/`#`/`%`/`@`/`:`/empty segments/extra slashes), raising `FtwError(..., code=EXIT_CONFIG)` on failure.
  - Add `validate_revision(revision: str) -> str`: matches `^[A-Za-z0-9._-]{1,128}$` and explicitly rejects `.`/`..`, raising `FtwError(..., code=EXIT_CONFIG)` on failure.
  - `resolve_snapshot`: `source == "hf"` checks `[pull_cache / "hf" / "hub", _hf_cache()]` with two-pass `for require_config in (True, False)`.
  - `is_model_cached`: checks `pull_cache / "hf" / "hub"` before `_hf_cache()` for HF (preserving `(FtwError, OSError)` safety).
  - `model_cache_info(root: Path, model_id: str, *, source: str = "modelscope", hf_id: str | None = None) -> dict[str, Any]`: returns `{cached, source, path, revision, files, bytes, has_config}` (swallows `(FtwError, OSError)`).
  - `pull(model_id, source, cache_root, *, root=None, on_progress=None)`:
    - Reject `source == "local"` with `"不用 pull"` message (`EXIT_SOURCE`, preserving `tests/test_pull.py:152-165`).
    - When `source == "modelscope"` and `on_progress is None` and `shutil.which("modelscope") is not None`: preserve existing CLI subprocess path (`tests/test_pull.py:46-88,106-116,133-150,168-183`).
    - Otherwise delegate to `model_pull.pull_model(...)`.
- `templates/project/eval.py.tpl:88-126` & `templates/project/serve/app.py.tpl:399-437`:
  - Pure stdlib helper `_read_workspace_cache_root(ws_dir: Path) -> Path | None` reading `<ws>/state/settings.json` `cache_root`:
    - Reject symlinks on `ws_dir`, `ws_dir / "state"`, and `ws_dir / "state" / "settings.json"` (`is_symlink()`).
    - Check `".." in Path(configured).parts` unconditionally (including when starting with `~`).
    - Constrain relative `cache_root` inside `ws_dir.resolve()` (`.resolve().is_relative_to(ws_dir.resolve())`); swallow `(OSError, json.JSONDecodeError, ValueError)`.
  - Exact search priority (deduplicated): `[configured_cache, ws_dir / "cache", ...env caches]` — ModelScope (`<r>/models/<slug>/snapshots`, `MODELSCOPE_CACHE`, `Path.home() / ".cache" / "modelscope"`) and HF (`<r>/hf/hub/models--<slug>/snapshots`, `HF_HUB_CACHE`, `<HF_HOME>/hub`, `Path.home() / ".cache" / "huggingface" / "hub"`) in two passes (`require_config in (True, False)`), preserving all 4 direct subdirs `(("hub", "models"), ("hub",), ("models",), ())`. Zero leading-slash literal strings triggering `verify.ABSOLUTE_PATH`.

- [ ] **Step 1: Write failing tests**
  - Create `tests/test_model_pull.py` using `httpx.MockTransport` covering:
    - HF & ModelScope happy paths into `<cache>/hf/hub/models--Org--Name/snapshots/<rev>` and `<cache>/models/Org--Name/snapshots/<rev>` + progress callbacks reaching `100%`.
    - Strict hub-ID rejections (`.`, `..`, `?`, `#`, `%`, `@`, `:`, empty segments, extra slashes) + segment quoting (`urllib.parse.quote(seg, safe="")`) + invalid user-supplied AND upstream API-returned `revision` (including `.`, `..`, `a/b`, >128 chars).
    - Bare `hub.modelscope_domain` (no `://`) normalized with `"https://"` prefix before `validate_url`.
    - Cross-origin 302 redirect strips `Authorization` header (verified by inspecting second request headers); port mismatch (`http://127.0.0.1:8080` mirror does NOT exempt `http://127.0.0.1:9999`, and strips `Authorization`).
    - Redirect to `http://127.0.0.1/x` or private IP rejected when NOT explicit `settings.json` mirror (and env-only `HF_ENDPOINT` / `MODELSCOPE_ENDPOINT` pointing to loopback is NOT exempted); explicit `settings.json` mirror origin allowed.
    - `max 5 hops` exceeded rejected.
    - Path traversal (`../evil`, `/abs`, `a\\b`, `\x00`) and symlink target rejected.
    - SHA-256 / LFS OID mismatch, missing `config.json`, insufficient `disk_usage`, and secret scrubbing on error (`hf_secret_...` scrubbed).
  - Extend `tests/test_models_cache.py` for workspace `<ws>/cache/hf/hub` hit, `model_cache_info` fields & corrupt-settings resilience, backward-compat `is_safe_hub_id`, `validate_strict_hub_id`, and `validate_revision`.
  - Extend `tests/test_eval.py` for `HF_HUB_CACHE`, `HF_HOME`, `<ws>/cache/hf/hub`, exact search priority `[configured_cache, ws_dir / "cache", ...env caches]` (deduped), `_read_workspace_cache_root` rejecting `~/../escape`, relative `cache_root` escaping `ws_dir`, and symlink on `ws_dir` / `state` / `settings.json` (plus `verify.ABSOLUTE_PATH` static check).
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
- Modify: `src/ftflow/core/runner.py:40-52, 70-79, 412-432` (add `KIND_MODEL_PULL = "model.pull"`, `TIMEOUT_BY_KIND`, `describe_model_pull`, `describe_for_kind` branch deriving `root = project_dir.parent.parent` when `project_dir.parent.name == "projects"`)
- Modify: `src/ftflow/core/jobs.py:562-586` (add `"model_pull:"` and `"data:hub_import:"` to `_EXACT_PROJECT_SCOPE_PREFIXES`)
- Modify: `src/ftflow/supervisor/service.py:224-241` (`run_dir=None` + inject `--job-id` for `KIND_MODEL_PULL`)
- Modify: `src/ftflow/supervisor/worker.py:165-193, 617, 658, 691` (`NO_AUTO_RESTART_KINDS` adds `runner.KIND_MODEL_PULL`; `_run_with_restart` passes `signal_ctx=(root, job)` into `_run_child`; scrub before `json.loads`, whitelist signal fields, bound `current_file <= 256`, isolate `append_signal` errors)
- Modify: `src/ftflow/supervisor/monitor/evaluator.py:46-56, 158-180, 321-338` (define `EVENT_MODEL_PULL_PROGRESS = "model.pull.progress"`, `ModelPullProgressSignal`, `AUX_SIGNAL_MODELS`, `ALL_JOB_SIGNAL_MODELS`; update **both** `:175-177` and `:332` to check `ALL_JOB_SIGNAL_MODELS`; keep `SIGNAL_MODELS` & `ALL_SIGNAL_EVENTS` strictly at 9!)
- Modify: `src/ftflow/supervisor/monitor/__init__.py` (re-export `EVENT_MODEL_PULL_PROGRESS`, `ModelPullProgressSignal`, `ALL_JOB_SIGNAL_MODELS`)
- Create: `src/ftflow/runtime/model_pull_cli.py`
- Create: `src/ftflow/api/routes_models.py`
- Modify: `src/ftflow/api/app.py:20-40, 400-415` (import & mount `routes_models.build_router`)
- Create: `tests/test_api_models.py`
- Verify: `tests/test_recovery.py:1503`, `tests/test_monitor.py:411`, `tests/test_supervisor_lifecycle.py`

**Interfaces & Exact Rules:**
- `src/ftflow/core/runner.py`:
  - `TIMEOUT_BY_KIND` adds `KIND_MODEL_PULL: models.DOWNLOAD_TIMEOUT_S` (3600s). Note: `worker.py` does NOT enforce `TIMEOUT_BY_KIND` wall-clock timeout; only `httpx` per-request timeout applies in `model_pull.py`.
  - `describe_for_kind(project_dir, kind)` derives `root = project_dir.parent.parent` when `project_dir.parent.name == "projects"` (else raises `FtwError`).
- `ModelPullProgressSignal(_DedupOptionalSignal)`:
  - `event: Literal["model.pull.progress"] = EVENT_MODEL_PULL_PROGRESS`
  - `model_id: str`, `source: str`, `bytes_done: int = Field(ge=0)`, `bytes_total: int | None = Field(default=None, ge=0)`, `percent: float | None = Field(default=None, ge=0, le=100)`, `speed_bps: float = Field(default=0.0, ge=0)`, `eta_s: float | None = Field(default=None, ge=0)`, `files_done: int = Field(default=0, ge=0)`, `files_total: int = Field(default=0, ge=0)`, `current_file: str = Field(default="", max_length=256)`.
  - `evaluator.py` updates **BOTH** `validate_signal` (`:175-177`) and `append_signal` (`:332`) to check `ALL_JOB_SIGNAL_MODELS`, leaving `SIGNAL_MODELS` and `ALL_SIGNAL_EVENTS` strictly at 9!
- `src/ftflow/runtime/model_pull_cli.py`:
  - CLI args: `root project --job-id <id> --model-id <id> --source <modelscope|hf> [--revision <rev>]`.
  - Throttle helper emits `[model-pull-progress] <json>` to `sys.stdout` (`flush=True`) when `elapsed >= 0.5s` (matching `routes_ops.py:94,128` and `api/common.py:80` `LOG_POLL_SECONDS = 0.5` poll cadence), OR `abs(percent - last_pct) >= 1.0`, OR `files_done != last_files_done`, OR `current_file != last_file`, OR final `percent == 100.0`, while **skipping unchanged `(bytes_done, files_done, current_file)` ticks**.
  - Check `math.isfinite` on `speed_bps`, `eta_s`, and `percent` (rejecting/normalizing non-finite values before emitting), serialize with `json.dumps(..., allow_nan=False)`, and scrub via `settings.scrub_secrets`.
  - Converge `EXIT_RUNTIME=9` and unexpected `Exception` to non-retryable `EXIT_SOURCE=4`. Zero import from `ftflow.supervisor`!
- `src/ftflow/supervisor/worker.py:165-193, 658, 691`:
  - `_run_with_restart` (`:658,691`) passes `signal_ctx=(root, job)` into `_run_child` (parameter stays optional for backwards compat with existing tests calling `_run_child`).
  - When a stdout line starts with `"[model-pull-progress] "`:
    1. Scrub secrets via `ws_settings.scrub_secrets` **before** `json.loads`.
    2. Whitelist **only** `ModelPullProgressSignal` payload fields (`model_id`, `source`, `bytes_done`, `bytes_total`, `percent`, `speed_bps`, `eta_s`, `files_done`, `files_total`, `current_file`) — explicitly dropping `seq`/`event`/`at`/`job_id`/`project`/`dedup_key` so child stdout can never spoof envelope fields at `evaluator.py:310`.
    3. Bound `current_file` length to `<= 256` chars.
    4. Wrap `monitor.append_signal(...)` in `try/except (ValueError, OSError, FtwError)` so progress write errors never kill a valid download.
    5. Only write concise file-completion / `100%` lines to `job.log_path` (avoid flooding log with progress JSON rows). Malformed lines are logged safely (already scrubbed) and never crash `_run_child`.
- `src/ftflow/api/routes_models.py`:
  - `GET /api/projects/{name}/models/cache` (optional query `model_id`, `source`, `hf_id`): validates hub IDs when supplied (rejecting unsafe IDs with `422`), returns `models.model_cache_info(...)` scrubbed.
  - `POST /api/projects/{name}/models/pull`: `ModelPullRequest(model_id: str | None = None, source: Literal["modelscope", "hf", "local", "http"] | None = None, revision: str | None = None)` with `extra="forbid"`. Uses `Idempotency-Key` with scope `f"model_pull:{name}"`, releases claim in `except FtwError` and `except BaseException`. Validates the **effective `source`** (request override OR `project.yaml` `model.source`) against strict allowlist `{"modelscope", "hf"}` — **rejecting BOTH `"local"` AND `"http"` with HTTP `422`**. Validates `model_id` via `models.validate_strict_hub_id` and optional `revision` via `models.validate_revision` (both `422` on failure). Calls `service.start_detached(root, name, runner.KIND_MODEL_PULL, command, argv=argv)` and returns `202` with `{job_id, status, kind, model_id, source, sse_url: f"/api/projects/{name}/jobs/{job_id}/events"}`.

- [ ] **Step 1: Write failing tests**
  - Create `tests/test_api_models.py` covering:
    - `ModelPullProgressSignal` validation (including `bytes_total`/`eta_s` `ge=0`, `current_file` `max_length=256`) + `len(monitor.ALL_SIGNAL_EVENTS) == 9` unchanged + **both** `validate_signal` and `append_signal` accept `model.pull.progress`.
    - `model_pull_cli.py` throttling (`>= 0.5s` / `>= 1%` / file boundary + final `100%`, skipping unchanged `(bytes_done, files_done, current_file)` ticks), `math.isfinite` + `allow_nan=False` handling of `NaN`/`Inf`, zero `ftflow.supervisor` import, secret scrubbing, and `EXIT_RUNTIME` → `EXIT_SOURCE`.
    - `worker.py` `_run_with_restart` (`:658,691`) passes `signal_ctx=(root, job)`; `_run_child` scrubs secrets **before** `json.loads`, drops spoofed `seq`/`event`/`at`/`job_id`/`project`/`dedup_key` envelope fields, caps `current_file <= 256`, isolates `(ValueError, OSError, FtwError)` from `monitor.append_signal`, and skips crashing on malformed JSON.
    - `runner.describe_for_kind(project_dir, runner.KIND_MODEL_PULL)` derives `root = project_dir.parent.parent` when `project_dir.parent.name == "projects"` (and raises `FtwError` otherwise).
    - `POST /api/projects/{name}/models/pull`: missing `Idempotency-Key` → `400`, `source="local"` → `422`, `source="http"` → `422` (both request override AND `project.yaml`), bad `model_id` / `revision` → `422`, valid `hf`/`modelscope` → `202` with `run_dir=None`, `NO_AUTO_RESTART_KINDS`, no GPU lock, idempotent replay returns `200`, failure releases idempotency claim.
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
- Modify: `src/ftflow/agent/search.py:38-44, 52-75, 128-140, 174, 298-430, 482`
- Modify: `src/ftflow/agent/tools.py:275-282` (`source: Literal["local", "workspace", "modelscope", "hf"] = "modelscope"`)
- Create: `tests/test_dataset_hub.py`
- Modify: `tests/test_agent_search.py` (extend for `hf`, normalized `LICENSE_DENY`, list/composite SPDX, planned slots; preserve `:230-239` unchanged!)

**Interfaces & Exact Rules:**
- `src/ftflow/agent/dataset_hub.py` (all functions `<= 5` params and `<= 50` lines; **MUST NOT import `search.py` or `collect.py`** — strictly acyclic DAG!):
  - Injectable `HTTP_TRANSPORT: httpx.BaseTransport | None = None`.
  - License constants & helpers (canonical owner, re-exported by `agent/search.py` and imported by `agent/collect.py`):
    - `LICENSE_UNKNOWN`, `LICENSE_ALLOW`, `LICENSE_DENY`.
    - `normalize_license(raw: Any) -> list[str]` and `is_denied_license(raw: Any) -> tuple[bool, list[str]]`: handle string and list/tuple SPDX expressions (e.g., `["mit", "cc-by-nc-4.0"]`, `"CC BY-NC 4.0"`, `"gplv3"`, `"AGPLv3"`, `"lgplv3"`, `"cc_by_nc_sa_4.0"`, `"non commercial"`, `"research only"`, `"proprietary"`), **splitting composite SPDX strings on `AND`, `OR`, `,`, `;`, and parentheses** so `collect.yaml` string round-trips stay fail-closed.
  - Shared security helpers: call `models.validate_strict_hub_id` + `urllib.parse.quote(seg, safe="")` + `models.validate_revision` (user-supplied AND upstream API-returned); reuse `core/model_pull.py` origin/redirect/SSRF helpers (`follow_redirects=False`, max 5 hops, bare `hub.modelscope_domain` prepends `"https://"`, `(scheme.lower(), hostname.lower(), effective_port)` cross-origin `Authorization` strip & `settings.json`-only mirror exemption — NOT env-only `HF_ENDPOINT`/`MODELSCOPE_ENDPOINT`).
  - Frozen dataclasses: `HubSearchOptions(limit=20, root=None)`, `HubPreviewOptions(limit=20, config=None, split=None, root=None)`, `HubDownloadOptions(max_bytes, root=None, config=None, split=None)`.
  - `DatasetHubAdapter(Protocol)`: `id`, `display_name`, `available`, `requires_token`, `note`, `search(query, options)`, `preview(dataset_id, options)`, `download(dataset_id, dest_dir, options)`.
  - `ModelScopeDatasetAdapter` (`id="modelscope"`, `available=True`): REST search, bounded streaming 20-row preview, and download (secret scrubbing + shared security helpers).
  - `HuggingFaceDatasetAdapter` (`id="hf"`, `available=True`):
    - `search`: `/api/datasets?search=...&limit=...`.
    - `preview`: datasets-server `/splits` + `/first-rows` (capped `<= 20` rows), falling back to raw-file bounded streaming read when datasets-server returns unavailable/unsupported.
    - `download`: JSONL / JSONL.GZ / JSON / CSV / XLSX via manual redirect-safe streaming with `max_bytes` cap; **Parquet-only fallback** via datasets-server `/rows` JSON batches written as JSONL with explicit bounds: `length=100`, `MAX_PARQUET_ROWS = 50_000` (and `options.max_bytes` cap), and clean handling of HTTP `429` (explicit retryable/rate-limit `FtwError` without hanging), upstream `truncated=True`, and empty splits (zero `pyarrow`/`datasets` deps!).
  - `PlannedSlotAdapter` for `"opendatalab"` and `"kaggle"` (`available=False`, honest metadata explaining not yet connected + token note; `search`/`preview`/`download` raise `FtwError(..., code=EXIT_CONFIG)` — zero fabricated data!).
  - Registry helpers: `list_adapters()`, `get_adapter(source_id)`.
- `src/ftflow/agent/search.py`:
  - `SEARCH_SOURCES = ("local", "workspace", "modelscope", "hf")` (do NOT add `"huggingface"`!).
  - Preserve `HF_NOTE` text containing `"HuggingFace"` when `source == "modelscope"` (`tests/test_agent_search.py:230-239`).
  - Re-export `LICENSE_UNKNOWN`, `LICENSE_ALLOW`, `LICENSE_DENY`, `normalize_license`, and `is_denied_license` from `ftflow.agent.dataset_hub` (keeping `search.py` → `collect.py` & `dataset_hub.py` acyclic).
  - Pass raw `candidate.get("license")` (**NOT `str(...)`!**) into `_score_license` (`search.py:174`, updating signature to accept `Any`) and `is_denied_license` (`search.py:398`), so list-valued SPDX expressions are scored and excluded properly into `excluded_deny`.
  - In `_collect_entry` (`search.py:482`), format list/tuple licenses cleanly via `", ".join(...)` (never Python list repr like `"['mit', ...]"`), preserving fail-closed round-trip through `collect.yaml`.
  - When `source == "modelscope"` and `modelscope_resolver is None`, prefer `ModelScopeDatasetAdapter` (with clean fallback if callers inject `modelscope_resolver`). When `source == "hf"`, use `HuggingFaceDatasetAdapter` (or injectable `hub_resolver` for tests if needed).
- `src/ftflow/agent/tools.py:279`:
  - Update `DataSearchParams.source` to `Literal["local", "workspace", "modelscope", "hf"] = "modelscope"` (so `"huggingface"` stays rejected with `422`!).

- [ ] **Step 1: Write failing tests**
  - Create `tests/test_dataset_hub.py` (offline `MockTransport`) covering:
    - Acyclic import check: `dataset_hub.py` imports neither `search.py` nor `collect.py`.
    - `list_adapters()` returns 4 entries (`modelscope`, `hf` available; `opendatalab`, `kaggle` `available=False` and raise `EXIT_CONFIG` on search/preview/download).
    - `normalize_license` / `is_denied_license` matrix: `"CC BY-NC 4.0"`, `"cc_by_nc_sa_4.0"`, `"gplv3"`, `"AGPL-3.0-only"`, `["mit", "cc-by-nc-4.0"]`, `"MIT AND CC-BY-NC-4.0"`, `"(Apache-2.0 OR GPL-3.0)"`, `"mit, cc-by-nc-4.0"`, `"mit; agplv3"`, `"non commercial"` → denied; `"MIT"`, `"Apache-2.0"`, `"CC-BY-4.0"`, `"unknown"` → not denied.
    - Strict hub ID + segment quoting + user/upstream `revision` validation + origin tuple `(scheme, host, port)` cross-origin auth strip & `settings.json`-only mirror exemption (reusing `model_pull` helper).
    - HF preview via `/splits` + `/first-rows` and raw-file streaming fallback (bounded `<= 20` rows).
    - HF download for JSONL/CSV/JSONL.GZ + Parquet-only fallback via `/rows` JSON pagination (`length=100`, `MAX_PARQUET_ROWS = 50_000` / `options.max_bytes` overflow abort, HTTP `429`, `truncated=True`, and empty splits).
    - ModelScope REST search, bounded 20-row preview, and download.
  - Extend `tests/test_agent_search.py` for `source="hf"`, raw list-valued SPDX candidate scoring/exclusion (no `str(...)` coercion), `_collect_entry` `", ".join(...)` formatting + `collect.yaml` round-trip, normalized deny exclusion, while keeping `test_huggingface_layer_is_interface_only` (`:230-239`) passing unmodified!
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
- Modify: `tests/test_agent_collect.py` (extend for `hf`, `LICENSE_DENY`, `_read_cache` index symlink + leading-`/` traversal, `_collect_modelscope` signature/timeout/limit, explicit `elif`, strict hub ID; keep ALL existing monkeypatch hooks & `:323-335` intact!)
- Modify: `tests/test_api_data.py` (extend for 3 new hub endpoints + pre-download busy check; keep `:253-258` `source="huggingface"` → `422` intact!)

**Interfaces & Exact Rules:**
- `src/ftflow/agent/collect.py` (imports `is_denied_license` from `agent/dataset_hub.py`, never `search.py`):
  - `SOURCE_TYPES = ("local", "http", "modelscope", "hf")`; `_spec_from_entry` (`:138-154`) adds `"hf"` to `origin` dict and calls `models.validate_strict_hub_id` on `"hf"` and `"modelscope"` `dataset_id` (verified: `tests/test_agent_collect.py:330` `"owner/name"` passes!); `_cache_dir` handles `"hf"`.
  - `_collect_one` (`:653`): replace implicit `else:` fallback with explicit `elif spec.type == "hf":` / `elif spec.type == "modelscope":` (raising `FtwError(..., code=EXIT_CONFIG)` on unexpected types); `"hf"` calls `dataset_hub.get_adapter("hf").download(...)` and `"modelscope"` calls `_collect_modelscope(spec, target, limit=limit, root=workspace_root(project_dir))`.
  - `plan_collect()` & `collect_sources()`: run `is_denied_license(spec.license)` on every spec; raise `FtwError(..., code=EXIT_CONFIG)` before writing/downloading a single byte (fail-closed!).
  - `_read_cache()` (`:581-603`):
    1. Call `paths.assert_no_symlink_chain(index_path, cache_dir)` **before** reading `cache.json`.
    2. For every `relative` key in `cache.json`, reject empty, absolute (`PurePosixPath(rel).is_absolute()`), leading `/`, `..`, `\`, `\x00` **before** joining `cache_dir / relative` (otherwise `cache_dir / "/etc/passwd"` escapes!).
    3. Call `paths.assert_no_symlink_chain(cache_dir / relative, cache_dir)` before reading/copying; corrupt/unsafe cache entry triggers cache cleanup & miss.
  - `_collect_modelscope()` (`:517-540`): updated backward-compatible signature:
    `def _collect_modelscope(spec: SourceSpec, target: Path, *, limit: int = SIZE_LIMIT_BYTES, root: Path | None = None) -> None`
    Keep `shutil.which("modelscope")` check (`tests/test_agent_collect.py:323-335`!); pass `timeout=MODELSCOPE_TIMEOUT_S`, catch `subprocess.TimeoutExpired` into `FtwError(..., code=EXIT_SOURCE)`; pass `env=env` from `settings.merged_hub_env(root)`; scrub error detail with `settings.scrub_secrets`; check downloaded directory total bytes against `limit` (clean `target` via `shutil.rmtree(target, ignore_errors=True)` + raise `EXIT_APPROVAL` if exceeded).
- `src/ftflow/api/routes_data.py`:
  - `GET /api/datasets/hub/adapters`: returns `{"adapters": dataset_hub.list_adapters()}`.
  - `GET /api/projects/{name}/datasets/hub/preview`: query params `source`, `dataset_id`, `limit: int = Query(default=20, ge=1, le=20)`, `config: str | None = None`, `split: str | None = None`. Validates `project_dir`, `models.validate_strict_hub_id(dataset_id)` (plus `models.validate_revision` if revision is passed/returned), adapter `available=True` (else `422`); marks `license_denied` & `denied_reasons` via `is_denied_license`; returns scrubbed preview JSON.
  - `POST /api/projects/{name}/datasets/hub/import`:
    - Request body `DatasetHubImportRequest(extra="forbid")`: `source: Literal["modelscope", "hf"]`, `dataset_id: str`, `confirm: bool = False`, `config: str | None = None`, `split: str | None = None`, `mapping: dict[str, str | None] | None = None`.
    - `Idempotency-Key` scope `f"data:hub_import:{name}"`, releasing claim on `except FtwError` / `except BaseException`.
    - R4 gate: `confirm=False` returns HTTP `409` (`ERROR_APPROVAL_REQUIRED`, `EXIT_APPROVAL`).
    - Validate `models.validate_strict_hub_id(payload.dataset_id)`.
    - **Pre-download idle check (`routes_data.py:282`)**: call `_ensure_project_idle(root, name)` (distinct from `data_workbench.py:115` `_ensure_idle`) **BEFORE** downloading to staging temp dir, so busy projects fail fast with `409` instead of downloading up to 2 GB first!
    - Server-side `LICENSE_DENY` check (via adapter metadata lookup before download AND manifest check): denied license returns HTTP `422` (`EXIT_CONFIG`).
    - Download into isolated staging temp dir outside `datasets/` (with `SIZE_LIMIT_BYTES` cap, `try/finally` cleanup).
    - **Phase 1 (inside `with locks.acquire(root, (runner.project_lock(name), f"edit:{name}")):`)**: **re-check** `_ensure_project_idle(root, name)` → `importer.run_import(proj_dir, staged_file, fmt=..., options=ImportOptions(mapping=clean_mapping, origin=f"{payload.source}:{payload.dataset_id}"))` → soft `profile.generate_profile(proj_dir)` (catch & log warning without failing import).
    - **Phase 2 (AFTER exiting dual lock — zero deadlock!):** call `data_workbench._run_phase2_rebuild(root, proj_dir, name, rows)` (leaves frozen `data_workbench.py` untouched while avoiding Phase 2 duplication per `AGENTS.md §4 #8`!).

- [ ] **Step 1: Write failing tests**
  - Extend `tests/test_agent_collect.py`:
    - `LICENSE_DENY` normalized variant (`"CC BY-NC 4.0"`) and composite SPDX round-trip string (`"mit, cc-by-nc-4.0"`, `"MIT AND GPL-3.0"`) fail `plan_collect` & `collect_sources` with `EXIT_CONFIG=2` and write zero files.
    - `_spec_from_entry` rejects invalid `"hf"` / `"modelscope"` hub IDs (`../bad`, `a?b`, `a/b/c`) while accepting `"owner/name"`.
    - `_read_cache` rejects symlinked `cache.json` (`index_path`), rejects `relative="/etc/passwd"` / leading-`/` / `../escape` / `a\\b` before joining, and rejects symlinked cached file inside `cache_dir` (treats as miss/clears cache).
    - `_collect_modelscope` accepts `(spec, target, *, limit=..., root=...)`, converts `subprocess.TimeoutExpired` to `EXIT_SOURCE`, passes scrubbed hub env, scrubs token in stderr, and deletes `target` + raises `EXIT_APPROVAL` when downloaded bytes exceed `limit`.
    - `_collect_one` uses explicit `elif` branches (unknown type raises `EXIT_CONFIG`).
    - `source="hf"` collects via mocked `dataset_hub.HTTP_TRANSPORT`.
  - Extend `tests/test_api_data.py`:
    - `GET /api/datasets/hub/adapters` returns 4 adapters (`opendatalab`/`kaggle` `available=False`).
    - `GET /api/projects/{name}/datasets/hub/preview` rejects `limit=21` (`422`), rejects `source="huggingface"` (`422`), rejects `source="opendatalab"` (`422`), rejects unsafe `dataset_id` (`422`), returns `<= 20` rows & `license_denied=True` when denied.
    - `POST /api/projects/{name}/datasets/hub/import`: missing `Idempotency-Key` (`400`), `confirm=False` (`409`), `LICENSE_DENY` (`422`), busy project returns `409`/`EXIT_CONCURRENT` **before** adapter `download` is invoked (spy confirms 0 download calls!), valid `confirm=true` completes import + snapshot + soft profile + **post-lock** Phase 2 rebuild & R2 audit (verify `build_data.py` runs outside lock and temp staging dir is deleted!).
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
- Modify: `web/src/components/ModelConfigPanel.tsx` (add optional `onOpenLog?: (jobId: string) => void` to `ModelConfigPanelProps` at `:39-48`, thread `onOpenLog` to `<ModelPullCard />`, and preserve **ALL 16 anchors**!)
- Modify: `web/src/components/ModelCatalogModal.tsx` (show optional cache size/revision hint & pull button callback while preserving **ALL 11 anchors**!)

**Interfaces & Exact Rules:**
- `web/src/lib/m2b_helpers.ts`:
  - Pure exported helpers: `formatBytes(bytes: number | null)`, `formatSpeed(bps: number | null)`, `formatEta(seconds: number | null)`, `clampProgressPercent(pct: number | null)`, `parseModelPullProgress(eventName: string, data: unknown)`, `normalizeLicenseClient(raw: unknown)`, `isLicenseDeniedClient(raw: unknown)`, `hubSourceLabel(source: string)`, `isPullableSource(source: string)`.
- `web/src/components/ModelPullCard.tsx`:
  - Props: `name`, `token`, `modelId`, `modelSource`, `onCachedChanged`, `onOpenLog?: (jobId: string) => void`, `onAuthError` (keep React props clean & strictly typed, zero `any`).
  - Uses `streamJobEvents` (`api.ts:5161`) — **zero `new EventSource`!**
  - Displays current cache status (`已缓存` / `未缓存`, revision, file count, human size) from `fetchModelCache`.
  - When `modelSource === "local"` (or non-pullable `"http"`): shows clear message（「本地路径无需拉取」/ 提示仅支持 `modelscope`、`hf`）and disables pull button.
  - When `modelSource` is `"modelscope"` or `"hf"`: pull button sends `POST /api/projects/{name}/models/pull` with fresh/rotated `Idempotency-Key`, subscribes to `streamJobEvents`, listens to `model.pull.progress` to update progress bar, percent, speed, ETA, current file; on `job.finished` refreshes `fetchModelCache` and calls `onCachedChanged()` so `ModelConfigPanel` / `ModelCatalogModal` immediately show「已缓存」.
  - Uses `mountedRef`, `onAuthErrorRef`, project-switch epoch cleanup (closing stream on unmount or project/model switch).
  - **Zero** `#hex`/`rgb`/`hsl`/TS `any`/`window.confirm`/`dangerouslySetInnerHTML`/external `<a href>`/bare `✓`/`✗`. **Reminder (`check_m1e_eval_export.mjs:405-406` scans raw `content`, not stripped):** avoid hex-like `#...` and `rgb()/rgba()` tokens even inside `.tsx` comments!
- `web/src/components/ModelConfigPanel.tsx`:
  - Add `onOpenLog?: (jobId: string) => void` to `ModelConfigPanelProps` (`:39-48`, optional so Task 5 compiles independently before Task 6 wires `App.tsx`) and pass `onOpenLog={onOpenLog}` to `<ModelPullCard />`.

- [ ] **Step 1: Implement `web/src/lib/m2b_helpers.ts` and extend `web/src/lib/api.ts`**
- [ ] **Step 2: Create `web/src/components/ModelPullCard.tsx` and wire into `ModelConfigPanel.tsx` & `ModelCatalogModal.tsx`**
  - Verify all 16 `ModelConfigPanel` anchors and all 11 `ModelCatalogModal` anchors remain verbatim, and avoid hex-like `#...` tokens even in `.tsx` comments.
- [ ] **Step 3: Check build & existing M1-C/M1-D/M1-E/M2-A scripts**
  - `pnpm -C web build && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs`
- [ ] **Step 4: Commit**
  - `git add web/src/lib/m2b_helpers.ts web/src/lib/api.ts web/src/components/ModelPullCard.tsx web/src/components/ModelConfigPanel.tsx web/src/components/ModelCatalogModal.tsx`
  - `git commit -m "feat(web): 新增双源模型拉取进度卡片 ModelPullCard 与缓存状态联动"`

---

### Task 6: `PublicDatasetPanel`, `#step-1` Wiring, `onOpenLog` Wiring, CSS Tokens & `check_m2b_hub.mjs`

**Files:**
- Create: `web/src/components/PublicDatasetPanel.tsx`
- Modify: `web/src/App.tsx` (mount `<PublicDatasetPanel />` inside `#step-1` strictly **after** `<SynthDataWizard />` at `:1870` and **before** `<div id="step-2">` at `:1884`, wiring `onDataChanged={handleDataOrConfigChanged}` and `onAuthError={handleChildAuthError}`; AND wire `onOpenLog={handleOpenLog}` on **both** `<ModelConfigPanel />` instances at `App.tsx:1886` and `App.tsx:2051`!)
- Modify: `web/src/styles.css` (append `pull-*` and `hub-*` classes using CSS theme tokens ONLY — zero raw color literals!)
- Create: `web/scripts/check_m2b_hub.mjs` (10th frontend check script)

**Interfaces & Exact Rules:**
- `web/src/App.tsx`:
  - Mount `<PublicDatasetPanel />` in `#step-1` between `<SynthDataWizard />` (`:1870`) and `<div id="step-2">` (`:1884`).
  - Pass `onOpenLog={handleOpenLog}` to `<ModelConfigPanel />` at `:1886` (`simpleMode={true}`) and `:2051` (`simpleMode={false}`); confirm all `check_m1c_data_selector.mjs:461-479` checks stay intact (`devSlice` still has zero `<details>`).
- `web/src/components/PublicDatasetPanel.tsx`:
  - Loads adapters via `fetchDatasetHubAdapters`: enables `modelscope` & `hf`, shows `opendatalab` & `kaggle` disabled with badge「规划中 / 未接入」and honest note.
  - Keyword search calls existing `POST /api/projects/{name}/datasets/searches` (`source: "modelscope" | "hf"`), supports license filter chips, renders `excluded_deny` count, and renders dataset ID/source as **copyable `<code>` + copy button (ZERO `<a href="https://...">`!)**.
  - Clicking「预览前 20 行」calls `previewDatasetHub`, displays bounded 20-row table with license badge & `license_denied` banner.
  - 「一键导入」disabled when `license_denied` is true; clicking opens an **in-page R4 confirmation modal** (`role="dialog"`, `aria-modal="true"`, never `window.confirm`), then sends `importDatasetHub` with `confirm: true` and rotated `Idempotency-Key` ref. Displays import summary (`rows`, `snapshot`, `rebuilt`, `leakage` / `rebuild_error`) and calls `onDataChanged()`.
  - Full hygiene compliance: zero `#hex`/`rgb`/`hsl`/TS `any`/`new EventSource`/`window.confirm`/`dangerouslySetInnerHTML`/external `<a href>`/bare `✓`/`✗`. **Reminder (`check_m1e_eval_export.mjs:405-406` scans raw `content`, not stripped):** avoid hex-like `#...` and `rgb()/rgba()` tokens even inside `.tsx` comments!
- `web/scripts/check_m2b_hub.mjs`:
  - Imports & runtime-tests every pure helper from `../src/lib/m2b_helpers.ts`.
  - Scans `ModelPullCard.tsx` and `PublicDatasetPanel.tsx` for zero `#hex`/`rgb`/`hsl`/TS `any`/`dangerouslySetInnerHTML`/`new EventSource`/`confirm|alert|prompt`/external `<a href>`/bare `✓`/`✗`.
  - Asserts `styles.css` non-theme blocks have zero raw colors and every `pull-*` / `hub-*` class referenced in `ModelPullCard.tsx` / `PublicDatasetPanel.tsx` exists in `styles.css`.
  - Asserts `App.tsx` `#step-1` order: `<DataLabPanel` < `<SynthDataWizard` < `<PublicDatasetPanel` < `id="step-2"`, exact JSX counts (`ExportDeployPanel`=1, `DevExportCard`=2, `PlaygroundPanel`=3, `DataReports`=3, `SynthDataWizard`=1, `PublicDatasetPanel`=1), AND both `<ModelConfigPanel />` instances wire `onOpenLog={handleOpenLog}` (plus `ModelConfigPanelProps` declares `onOpenLog?:`).
  - Asserts `api.ts` exports all 5 new functions (`fetchModelCache`, `startModelPull`, `fetchDatasetHubAdapters`, `previewDatasetHub`, `importDatasetHub`).

- [ ] **Step 1: Create `PublicDatasetPanel.tsx`, mount in `App.tsx` `#step-1`, wire `onOpenLog={handleOpenLog}` at `App.tsx:1886,2051`, and append `pull-*`/`hub-*` CSS tokens to `styles.css`**
  - Avoid hex-like `#...` and `rgb()/rgba()` tokens even inside `.tsx` comments.
- [ ] **Step 2: Create `web/scripts/check_m2b_hub.mjs`**
- [ ] **Step 3: Run full Frontend Gate (all 10 check scripts + `pnpm -C web build`)**
  - `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs`
- [ ] **Step 4: Run full Backend Gate**
  - `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add web/src/components/PublicDatasetPanel.tsx web/src/App.tsx web/src/styles.css web/scripts/check_m2b_hub.mjs`
  - `git commit -m "feat(web): 新增 PublicDatasetPanel 检索预览导入工作台与 check_m2b_hub 自检"`
