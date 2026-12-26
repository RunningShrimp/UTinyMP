# M1-C Data Workbench & Visual Selector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M1-C (`REQ-DATA-201~204`, `REQ-SEL-101~102`, `OQ-02`): hardened multi-sheet `.xlsx` import with real stream zip/XXE defenses, authenticated templates & tutorial-into-project loading, live low-sample readiness & pre-build guard, interactive data workbench with explicit message validation, immutable snapshots & deadlock-free global `match_all` R2 auto-dedupe, 5-family model catalog with resilient cache detection & MPS LoRA budget lift (fixing `_alternatives()` & `doctor.py:238`), acyclic drift-safe visual config writeback (`PUT /api/projects/{name}/config`), and sibling React components preserving all M1-A/M1-B static guardrails.

**Architecture:** Preserve `AGENTS.md §3.1` plane boundaries (`web → api → core`) and avoid circular imports (`generator.py` never imports `drift.py`, `AGENTS.md §5.2`). Keep `templates/project/*`, `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, and `src/ftflow/core/assets/tutorial/raw.jsonl` byte-identical (`template_hash() == "ab139ca29442b1bf"`). Add only `openpyxl` (runtime) and `types-openpyxl` (dev) in Task 1 with zero new npm deps. Release non-reentrant dual locks before Phase 2 `runner.execute` in `data_workbench.py`; use dual locks + `lock_held=True` + injected `drift_checker` callback in `generator.apply_visual_config`. Keep `selector.py` 100% pure and compose sibling frontend panels alongside `DataReports.tsx` and `RecommendCard.tsx`.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, PyYAML, FastAPI, `openpyxl>=3.1.5,<4`, `types-openpyxl>=3.1.5,<4`, pytest, ruff, mypy), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm`), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md` (`REQ-DATA-201~204`, `REQ-SEL-101~102`, `OQ-02`) · **ADR:** `docs/adr/0026-m1c-data-workbench-and-visual-selector.md` (Revision 1)

## Global Constraints

- **Frozen files:** Zero edits to `templates/project/*` (`build_data.py.tpl`, `train/recipe.yaml.tpl`, etc.), `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, `src/ftflow/core/assets/tutorial/raw.jsonl` (SHA-256 `468a83ea16b7f70970f19fb6bb14eaec8d1c5f48514357700e92b8afc107fe61`), `web/package.json`, `web/pnpm-lock.yaml`, and `web/src/lib/api.ts:errorText()` (lines 44–50).
- **Dependencies:** Only `openpyxl>=3.1.5,<4` (`[project.dependencies]`) and `types-openpyxl>=3.1.5,<4` (`[dependency-groups].dev`) in **Task 1**. If `~/.cache/uv` is unwritable, set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` (`AGENTS.md §1.1`).
- **Function limits (`AGENTS.md §4 #2`):** Every new/refactored function AND FastAPI route handler must stay `<= 5` parameters (no extra 6th `request: Request` param!) and `<= 50` lines. Use frozen option dataclasses (`ImportOptions`, `SampleEdit`, `MutationOptions`, `VisualConfigPatch`, `ApplyConfigOptions`).
- **Layer & engine purity (`scripts/fitness_check.sh`):** Zero reverse imports in `src/ftflow/core/`; zero `"llamafactory"`/`"unsloth"` string literals in `src/ftflow/core/` (outside `core/spec.py`); zero circular import `generator.py` ↔ `drift.py`.
- **R2 & immutability:** Data convention is `datasets/source/raw.jsonl`. Every mutation runs `lifecycle.assert_no_symlink_chain` on all touched paths, snapshots `datasets/source/vNNN/raw.jsonl` before atomic `os.replace`, strips stale `sheet`/`mapping` from updated `sources.lock` `id="raw"`, appends `agent/audit/<name>.jsonl` (append-only, never deleted), and NEVER edits `datasets/validated/test.jsonl`.
- **Non-reentrant flock safety:** `runner.execute` (`runner.py:1266`) acquires `project-<name>`; `edits.apply_regeneration` (`edits.py:677-704`) acquires `edit:<name>` unless `lock_held=True`. In `data_workbench.py`, exit `with locks.acquire(...)` **before** calling `runner.execute`. In `generator.apply_visual_config`, hold dual lock `(runner.project_lock(name), f"edit:{name}")` across checks + callback + `apply_regeneration(..., lock_held=True, update_baseline=True)` + `clear_adopted_files` + `.ftflow-new` unlink.
- **Frontend static guards:**
  - `check_m1a_fixes.mjs`: preserve all 9 assertions in `RecommendCard.tsx`, `toApiProjectMethod(` and `<option value="auto">` in `NewProjectModal.tsx`.
  - `check_m1b_onboarding.mjs`: ZERO `/#[0-9a-fA-F]{3,8}\b/` (even `#001`/`#bad` in comments/strings!) and ZERO `/rgba?\(/` in ANY `web/src/**/*.tsx`; token-only CSS outside `:root`/`[data-theme="light"]`/`[data-theme="dark"]`; zero bare `✓`/`✗` in `App.tsx`; zero `any`; preserve `DataReports.tsx:148`, all 6 `HomeView.tsx` anchors, and all 5 ordered step titles in `App.tsx`.
  - `web/src/lib/m1c_helpers.ts`: strictly zero `import` / `export ... from`, Node 22 erasable TS syntax only.
- **Commit hygiene:** Never `git add -A`; explicit file paths only.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (VM baseline notes 2 pre-existing podman tests fail without podman).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs` (plus `node web/scripts/check_m1c_data_selector.mjs` from Task 6 onward).

## Review Focus (Repo-Verified Gotchas — Revision 1)

1. **`PromptIndex.match_all(left)` required for global dedupe (`audit.py:191-217`)**: `_PromptIndex.match(left)` returns only the first hit and short-circuits on `exact`. Expose `match_all(left, *, exclude_index=None) -> list[int]` without exact short-circuit so Union-Find unions every `(i, j)` pair across all `raw.jsonl` rows. → **Task 2**.
2. **Explicit message validation in `edit_sample_row` (`importer.py:283-288`)**: `importer.normalize()` allows empty/whitespace `content`, non-`str` `content`, and arbitrary roles. Validate every message explicitly in `data_workbench.py`. → **Task 2**.
3. **Dual lock + `lock_held=True` in `apply_visual_config` (`edits.py:677-704`, `generator.py:523,553-561`, `lifecycle.py:194-195`)** + **no circular import `generator` ↔ `drift` (`drift.py:31-40`)**: Inject `drift_checker` callback into `ApplyConfigOptions` and run it **inside** the dual lock, then call `edits.apply_regeneration(..., lock_held=True, update_baseline=True)`. → **Task 3**.
4. **`.xlsx` real stream byte counting, encryption/dup members & UTF-16/UTF-32 XXE**: Never trust `ZipInfo.file_size`/`compress_size` or `ws.max_row`/`ws.max_column`. Reject `flag_bits & 0x1`, duplicate names, `vbaProject*.bin`, `xl/macrosheets/`, `.xlm`, UTF-16/UTF-32 BOM/declarations (or decode before scanning); count real decompressed bytes while streaming; coerce `bool` before `int` and check `math.isfinite` before `is_integer()`. → **Task 1**.
5. **`importer.run_import` already at 5 params (`importer.py:973-980`)**: Consolidate into `ImportOptions` (4 params). Resolve default `.xlsx` sheet **before** `_find_registered`, fix `_find_registered` (`id == "raw"` and `sheet == sheet`), use numbered-row streaming for exact 1-based Excel row numbers, update `_ImportMeta.sheet` and `_write_imported_raw` (`<= 5` params), and update stale format strings (`importer.py:3,352,504,515`, `routes_data.py:157`). → **Task 1**.
6. **`data_workbench.py` Phase 2 `reports/leakage.json` write, failure semantics & idempotency release**: `audit.audit_overlaps()` is pure read-only — atomically write `reports/leakage.json` after `assert_no_symlink_chain`. If Phase 2 fails (`17`/non-zero), return `rebuilt=False` + `rebuild_error` while keeping Phase 1 snapshot intact. Release `jobs.idempotency_release` when `POST /data/import`, `POST /data/sample/tutorial`, or `PUT /config` fails on lock/`active_project_jobs`/error. → **Tasks 1, 2 & 3**.
7. **Live `readiness` in `GET /api/projects/{name}/reports`**: Compute from live `datasets/source/raw.jsonl` (or freshly regenerated `profile["rows"]`), never stale `import.json["rows"]`. → **Task 2**.
8. **`tests/test_api_actions.py:19-23` has NO `raw.jsonl`**: `POST /runs` (`data.build`) rejects `422` via `problem_body(..., code=EXIT_QUALITY_GATE)` with `readiness` ONLY when `raw.jsonl` exists and effective rows `< 3`. → **Task 1**.
9. **MPS fixes (`selector.py:76,300,319-331,526-570`, `doctor.py:238`) & resilient `models.is_model_cached`**: Pass `profile` to `_alternatives` (no `qlora` on MPS); forbid `full` on MPS in `_method_of`; keep `"无 MPS 后端"` in `_mps_notes`; update stale `"仅适合 ≤1B 冒烟"` in `doctor.py:238`; catch `(FtwError, OSError)` in `is_model_cached`, ignore local-dir collisions for Hub IDs, fall back to `model_id` on HF when `hf_id=None`, and require `config.json` on HF snapshots. → **Task 3**.
10. **Authenticated template download (`app.py:258-266`) & frontend upload signatures**: When `guarded=True`, `/api/data/templates/{fmt}` requires `Authorization: Bearer <token>` — use `downloadDataTemplate(fmt, token)` (authenticated `fetch` → Blob URL → revoke). Update `ImportDataFormat` (`api.ts:2308`), `UploadDataResult`, `ImportUploadedDataPayload`, `ImportUploadedDataResult`, `NewProjectModal.tsx:59,215,277-291,572-573` (include `sheet` in `payload` + `importKeyRef` `signature`). → **Task 4**.
11. **Do NOT cache-dedupe `POST /recommend/apply` (`tests/test_api_recommend.py:101-108`)**: Put new idempotent writes on `PUT /api/projects/{name}/config`; check `drift_after` on recipe files only; mark new 10 keys detect-only (`unmigrated`) in `drift.resolve_code_wins()`; MPS `422` rejects only **explicit** `patch.method == "qlora"`; use `problem_body` for `409` drift conflict payload. → **Task 3**.
12. **`check_m1b_onboarding.mjs:298-309` hex trap & `App.tsx` tick refresh**: Zero `#` + 3–8 hex chars in ANY `.tsx` (comments/strings included); `DataLabPanel.onDataMutated` bumps **both** `detailTick` AND `recommendRefreshKey`; mount `ModelConfigPanel` in both Simple `#step-2` and Dev mode. → **Tasks 4–6**.

---

### Task 1: `openpyxl` R4 Dep, Hardened Multi-Sheet `.xlsx` Importer, Templates, Tutorial-Into-Project & Readiness Guard (`REQ-DATA-201`, `REQ-DATA-204`, `OQ-02` backend)

**Files:**
- Modify: `pyproject.toml`, `uv.lock` (add `openpyxl>=3.1.5,<4` runtime, `types-openpyxl>=3.1.5,<4` dev)
- Modify: `src/ftflow/core/importer.py:3,39,155-178,337,352,496-518,650-685,764-775,835-1010`
- Modify: `src/ftflow/core/tutorial.py:23-28,94-99` (expose `load_tutorial_bytes() -> bytes`, update `run_import` to `ImportOptions`, add `import_tutorial_into_project(root: Path, name: str) -> dict[str, Any]`)
- Modify: `src/ftflow/api/routes_data.py:49,100-106,154-176,500-632` (allow `.xlsx`, update error text at line 157, add `GET .../uploads/{upload_id}/preview?sheet=<name>`, `GET /api/data/templates/{fmt}`, `POST .../data/sample/tutorial`, dual-lock + `active_project_jobs` guard + `jobs.idempotency_release` on lock/busy failure, pass `ImportOptions`)
- Modify: `src/ftflow/api/routes_projects.py:400-445` (pre-build guard on `kind == "data.build"` using `problem_body` with `code=EXIT_QUALITY_GATE` and `readiness`)
- Update callers: `tests/test_tutorial.py:51`, `tests/test_import.py:534,563,571,597,601`
- Test: `tests/test_import.py`, `tests/test_api_onboarding.py`, `tests/test_api_actions.py`

**Interfaces & Signatures (`<= 5` params):**
- `importer.py`:
  - Constants: `SUPPORTED_FORMATS = ("jsonl", "json", "csv", "xlsx")`, `XLSX_MAX_MEMBERS = 1000`, `XLSX_MAX_UNCOMPRESSED_BYTES = 150 * 1024 * 1024`, `XLSX_MAX_MEMBER_BYTES = 100 * 1024 * 1024`, `XLSX_RATIO_FLOOR_BYTES = 4096`, `XLSX_MAX_COMPRESSION_RATIO = 100`, `XLSX_MAX_SHEETS = 50`, `XLSX_MAX_COLUMNS = 128`, `XLSX_MAX_ROWS = 200_000`, `XLSX_MAX_CELL_BYTES = 1024 * 1024`, `READINESS_MIN_ROWS = 3`, `READINESS_RECOMMENDED_ROWS = 20`.
  - `@dataclass(frozen=True) class ImportOptions`: `mapping: Mapping[str, str] | None = None`, `origin: str | None = None`, `sheet: str | None = None`.
  - `_ImportMeta`: adds `sheet: str | None = None`.
  - `assess_readiness(row_count: int) -> dict[str, Any]` → `{status: "blocked"|"low"|"ready", rows, min_required: 3, recommended_min: 20, message, advice}`.
  - `count_effective_rows(path: Path, *, stop_at: int = READINESS_MIN_ROWS) -> int` (streaming non-blank count, stops at `stop_at`).
  - `_validate_xlsx_archive(path: Path) -> None`: `is_zipfile`, reject encrypted (`flag_bits & 0x1`), duplicate member names, symlinks (`0o120000`), `..`/abs/`\`/`\x00`, `vbaProject*.bin`, `xl/macrosheets/`, `.xlm`, `>1000` members; **stream-read each member in 64 KiB chunks** tracking real `member_bytes` (`<= 100 MiB`), `total_bytes` (`<= 150 MiB`), ratio `> 100:1` above `4096` B (real bytes / `max(info.compress_size, 1)`); reject UTF-16/UTF-32 BOM or XML encoding declarations and scan `.xml`/`.rels` (with overlap tail) case-insensitively for `b"<!doctype"` / `b"<!entity"`.
  - `_coerce_xlsx_cell(value: Any) -> str`: check `isinstance(value, bool)` **before** `(int, float)`, check `math.isfinite(value)` **before** `value.is_integer()`, `datetime`/`date` → `.isoformat()`, `None` → `""`, enforce `XLSX_MAX_CELL_BYTES`.
  - `_normalize_xlsx_headers(cells: Sequence[Any]) -> list[str]`: coerce non-string headers, fill empty/`None` as `col_<1-based>`, deduplicate collisions with `_2`/`_3` suffix.
  - `resolve_xlsx_sheet(path: Path, sheet: str | None = None) -> str` (returns explicit sheet after verifying existence, or first non-empty sheet; falls back to first sheet if all empty).
  - `_iter_xlsx_rows(path: Path, sheet: str | None) -> Iterator[tuple[int, dict[str, Any]]]` (`wb.close()` in `finally`, `read_only=True, data_only=True`, enforces `XLSX_MAX_SHEETS`/`XLSX_MAX_COLUMNS`/`XLSX_MAX_ROWS`/`XLSX_MAX_CELL_BYTES` during iteration without trusting `ws.max_row`/`ws.max_column`, preserves real 1-based Excel row numbers across blank rows).
  - `_stream_numbered_import_rows(rows: Iterator[tuple[int, dict[str, Any]]], temp: Path, *, mapping: dict[str, str] | None) -> tuple[int, int, list[dict[str, Any]], str]` (4 params; `_stream_import_rows` delegates or wraps with `enumerate(rows, 1 + offset)` so Excel row numbers stay exact and each `rejected_samples` entry carries truncated `"raw"`).
  - `_write_imported_raw(project_dir: Path, source: Path, resolved_fmt: str, options: ImportOptions) -> tuple[Path, int, int, list[dict[str, Any]], str, str | None]` (4 params).
  - `preview_upload(path: Path, *, fmt: str | None = None, max_rows: int = PREVIEW_DEFAULT_MAX_ROWS, sheet: str | None = None) -> dict[str, Any]` (4 params; adds `sheets`, `selected_sheet`, `readiness`).
  - `_find_registered(project_dir: Path, digest: str, mapping: dict[str, str] | None = None, *, sheet: str | None = None) -> dict[str, Any] | None` (4 params; requires `item.get("id") == "raw" and item.get("sheet") == sheet`).
  - `run_import(project_dir: Path, source: Path, fmt: str | None = None, *, options: ImportOptions | None = None) -> dict[str, Any]` (4 params; resolves default `.xlsx` `effective_sheet` **before** `_find_registered`, persists `"sheet"` into `sources.lock` & `import.json` when non-`None`, keeps `rejected: int`, attaches `"readiness"`).
  - `build_template_bytes(fmt: str) -> tuple[bytes, str, str]` (`"csv"`, `"jsonl"`, `"xlsx"`; else `FtwError(..., code=EXIT_PARSE)`).
- `tutorial.py`: `load_tutorial_bytes() -> bytes`, `import_tutorial_into_project(root: Path, name: str) -> dict[str, Any]`.

**HTTP Contracts:**
- `POST /api/projects/{name}/data/upload` (singular, preserved): accepts `.jsonl`/`.json`/`.csv`/`.xlsx`; adds `sheets`, `selected_sheet`, `readiness`.
- `GET /api/projects/{name}/data/uploads/{upload_id}/preview?sheet=<name>`: re-samples staged file; invalid `upload_id` → `400`, missing → `404`, unknown sheet → `422`.
- `POST /api/projects/{name}/data/import`: `DataImportRequest` adds `sheet: str | None = None` and `"xlsx"` in `format`; acquires `(runner.project_lock(name), f"edit:{name}")` + checks `not jobs.active_project_jobs(root, name)` — on lock/`active_project_jobs` conflict calls `jobs.idempotency_release(root, scope, key)` and returns `409` (code 17); returns existing fields plus `readiness`, `sheet`, `status`, `rejected_samples`.
- `GET /api/data/templates/{fmt}`: `200` attachment (`csv`/`jsonl`/`xlsx`); guarded by standard Bearer middleware when `guarded=True`; invalid `fmt` → `422`.
- `POST /api/projects/{name}/data/sample/tutorial`: requires `Idempotency-Key` (scope `f"data:tutorial:{name}"`), dual-lock + `active_project_jobs` guard with `jobs.idempotency_release` on `409`/17, calls `tutorial.import_tutorial_into_project(root, name)` → `200`.
- `POST /api/projects/{name}/runs` (`kind == "data.build"`): if `(proj_dir / "datasets/source/raw.jsonl").is_file()` and `count_effective_rows(raw_path) < 3`, release claim and return `JSONResponse(status_code=422, content={**problem_body(422, ..., request.url.path, code=EXIT_QUALITY_GATE), "readiness": readiness})`.

**Test Cases:**
- [ ] `test_xlsx_multisheet_default_resolution_coercion_headers_and_row_numbers`: empty cover sheet + `Data` sheet (`bool`/`int`/`float`/`nan`/`inf`/`date`/formula/blank row/empty & dup headers/1 bad row) + `Other` sheet; `sheet=None` resolves to `"Data"` matching explicit `sheet="Data"` in `_find_registered`; `rejected_samples[0]` carries exact Excel row number and truncated `"raw"`.
- [ ] `test_xlsx_security_stream_bomb_encrypted_dup_macro_symlink_and_utf16_xxe`: tests non-zip, `flag_bits & 0x1`, duplicate member name, symlink `0o120000`, `..` traversal, `xl/vbaProject2.bin`, `xl/macrosheets/sheet1.xml`, `.xlm`, spoofed `ZipInfo.file_size` bomb (caught by real stream counting), UTF-16/UTF-32 BOM `<!ENTITY`, chunk-boundary `<!ENTITY`. All raise `EXIT_PARSE (3)`.
- [ ] `test_find_registered_checks_active_raw_id_and_sheet`: Sheet1 → Sheet2 → Sheet1 re-imports as `"imported"`; consecutive identical import stays `"duplicate"` (`test_import.py:161-175,563-579`).
- [ ] `test_templates_download_and_tutorial_into_project_lock_release`: all 3 formats valid; guarded mode rejects unauthenticated template download (`401`); tutorial into project returns `409`/17 when active job exists and releases idempotency claim (so retry succeeds after job ends!).
- [ ] `test_readiness_tiers_and_prebuild_guard`: 2 rows import succeeds with `readiness.status="blocked"`, `POST /runs` returns `422` (`EXIT_QUALITY_GATE` + `readiness`); absent `raw.jsonl` returns `202` (`test_api_actions.py`).

**Verification & Commit:**
- Run: `uv run pytest tests/test_import.py tests/test_tutorial.py tests/test_api_onboarding.py tests/test_api_actions.py tests/test_build_data_split.py -v`
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(importer): 新增 openpyxl 多 Sheet 安全导入、模板下载、示例加载与低样本守卫`

---

### Task 2: `audit.py` `match_all`, `data_workbench.py`, Live `/reports` & Global R2 Auto-Dedupe (`REQ-DATA-202`, `REQ-DATA-203` backend)

**Files:**
- Modify: `src/ftflow/core/audit.py:110-306` (export `build_prompt`, `compare_prompts`, `PromptIndex`, `find_all_overlaps`; add `PromptIndex.match_all(left, *, exclude_index=None) -> list[int]` without exact short-circuit; keep `match()` and `MAX_OVERLAPS=50` inside `audit_overlaps()` untouched)
- Modify: `src/ftflow/core/lifecycle.py:164` (expose public `append_project_audit(root, slug, record)` with `_append_project_audit` alias)
- Create: `src/ftflow/core/data_workbench.py` (zero reverse imports!)
- Modify: `src/ftflow/api/routes_data.py:492-498` (extend `GET /api/projects/{name}/reports`, add sample/reject/overlap/edit/delete/dedupe endpoints — every route handler `<= 5` params!)
- Test: `tests/test_audit_report.py` (extended for `find_all_overlaps` > 50 and `match_all` non-short-circuit), `tests/test_data_workbench.py` (new), `tests/test_api_data_workbench.py` (new)

**Interfaces & Signatures (`<= 5` params):**
- `audit.py`:
  - `build_prompt(row: dict[str, Any]) -> Prompt`
  - `compare_prompts(left: Prompt, right: Prompt) -> tuple[str, float] | None`
  - `PromptIndex = _PromptIndex` with new `match_all(self, left: Prompt, *, exclude_index: int | None = None) -> list[int]` (checks `exact`, `variant_exact`, `shingles`, `short_tokens` ALL without short-circuit, verifies via `_compare`, excludes `exclude_index`, returns sorted unique indices)
  - `find_all_overlaps(splits: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]` (untruncated)
- `core/data_workbench.py`:
  - `@dataclass(frozen=True) class SampleEdit`: `row_index: int`, `messages: list[dict[str, str]]`, `actor: str = "web"`, `rebuild: bool = True`
  - `@dataclass(frozen=True) class MutationOptions`: `confirm: bool = False`, `actor: str = "web"`, `rebuild: bool = True`
  - `_validate_edit_messages(messages: Any) -> list[dict[str, str]]` (explicit per-item check: non-empty `list`, each item `dict`, `role in {"system", "user", "assistant"}`, `isinstance(content, str) and content.strip() != ""`, both `"user"` and `"assistant"` present — NEVER rely on `importer.normalize()`!)
  - `_write_leakage_report(project_dir: Path, root: Path, report: dict[str, Any]) -> None` (`assert_no_symlink_chain` + temp file + `os.replace` to `reports/leakage.json`)
  - `_run_phase2_rebuild(root: Path, project_dir: Path, name: str, row_count: int) -> dict[str, Any]` (runs **after** exiting dual lock; if `row_count < 3` skips build; catches `FtwError` from `runner.execute` and returns `{"rebuilt": False, "rebuild_error": {...}, "leakage": None}` while keeping Phase 1 snapshot intact; on build success runs `audit.audit_overlaps(project_dir, require_splits=True)` and calls `_write_leakage_report`)
  - `read_workbench_reports(project_dir: Path) -> dict[str, Any]` (computes `readiness` from **live** `datasets/source/raw.jsonl` row count — or refreshed `profile["rows"]` — never stale `import.json["rows"]`!)
  - `list_samples(project_dir: Path, *, offset: int = 0, limit: int = 20, query: str = "", split: str = "raw") -> dict[str, Any]` (`casefold()` substring search; empty list when `validated/*.jsonl` absent; `readonly=True` for `train`/`valid`/`test`)
  - `list_overlap_conflicts(project_dir: Path, *, limit: int = 200) -> dict[str, Any]` (uses `audit.find_all_overlaps`, maps normalized prompt to `raw_rows`)
  - `edit_sample_row(root: Path, name: str, edit: SampleEdit) -> dict[str, Any]` (validates messages, checks `1 <= row_index <= total` else `422`, snapshots `vNNN`, strips stale `sheet`/`mapping` in `sources.lock` `id="raw"`, refreshes `profile.json`, appends audit via `lifecycle.append_project_audit`, releases dual lock, runs Phase 2)
  - `delete_sample_rows(root: Path, name: str, row_indices: Sequence[int], *, options: MutationOptions | None = None) -> dict[str, Any]` (R4 `confirm=False` → `EXIT_APPROVAL=6`; rejects `bool` in `row_indices` and out-of-range indices with `422`; rejects deleting all rows with `EXIT_PARSE=3`; strips stale `sheet`/`mapping`; two-phase unlock before Phase 2)
  - `auto_dedupe_project(root: Path, name: str, *, options: MutationOptions | None = None) -> dict[str, Any]` (R4 `confirm=False` → `EXIT_APPROVAL=6`; Union-Find over ALL `raw.jsonl` rows using `index.match_all(p, exclude_index=i)` — NO `match()` short-circuit; representative priority `validated/test.jsonl` > `validated/valid.jsonl` > earliest `raw.jsonl` row; tolerates missing/corrupt lines in `validated/{test,valid}.jsonl`; preserves empty-prompt rows; never edits `validated/test.jsonl`; two-phase unlock before Phase 2)
  - `assert_no_symlink_chain` enforced on every touched file (`raw.jsonl`, `vNNN`, `sources.lock`, `profile.json`, `generation.md`, `leakage.json`, `agent/audit/<name>.jsonl`, `validated/*.jsonl`).

**HTTP Contracts (all handlers `<= 5` params!):**
- `GET /api/projects/{name}/reports`: preserves `leakage`, `evaluation`; adds `profile`, `import_report`, `data_quality`, `rejects_count`, live `readiness`.
- `GET /api/projects/{name}/data/samples` (`name, offset=0, limit=20, query="", split="raw"` — **5 params, no `Request`!**) → `200` paginated samples (`limit ∈ [1,100]`, `offset >= 0`).
- `GET /api/projects/{name}/data/rejects` (`name, limit=50`) → `200 {import_rejected_count, import_rejected_samples, build_rejects_count, build_rejects}`.
- `GET /api/projects/{name}/data/overlaps` (`name, limit=200`) → `200` full conflict list with `raw_rows`.
- `PATCH /api/projects/{name}/data/samples/{row_index}` (`Idempotency-Key`, body `{messages, rebuild?: true}`) → `200 {ok, snapshot, rows, readiness, rebuilt, rebuild_error, leakage, audit_ref}`; releases idempotency claim on error.
- `POST /api/projects/{name}/data/samples/delete` (`Idempotency-Key`, body `{row_indices: list[int], confirm: bool = false, rebuild?: true}`) → `200`; `!confirm` → `409` (code 6); active job → `409` (code 17); releases idempotency claim on error.
- `POST /api/projects/{name}/data/dedupe` (`Idempotency-Key`, body `{confirm: bool = false, rebuild?: true}`) → `200 {ok, removed_count, cluster_count, kept_rows, snapshot, readiness, rebuilt, rebuild_error, leakage, audit_ref}`; releases idempotency claim on error.

**Test Cases:**
- [ ] `test_match_all_no_exact_short_circuit_and_find_all_overlaps_gt_50`: exact + near dupes indexed together return ALL indices excluding self; 60 overlaps capped at 50 in `audit_overlaps()` while `find_all_overlaps()` returns 60.
- [ ] `test_edit_validation_rejects_empty_non_str_and_invalid_role_and_bool_delete`: `content=""`, `content="   "`, `content=123`, `role="tool"`, `row_indices=[True]`, out-of-range row all raise `422`.
- [ ] `test_two_phase_unlock_leakage_write_and_phase2_failure_keeps_snapshot`: asserts `project-<name>` lock NOT held when `runner.execute` starts; atomic `reports/leakage.json` written on Phase 2 success; `runner.execute` raising `EXIT_CONCURRENT (17)` returns `rebuilt=False`, `rebuild_error.code == 17`, keeps `v001` snapshot & updated `profile.json`; `sources.lock` `id="raw"` has no stale `sheet`/`mapping`.
- [ ] `test_global_dedupe_union_find_with_exact_and_near_prefers_test_and_handles_corrupt_validated`: exact + near-duplicate chain inside `raw.jsonl` collapses to single cluster keeping `test.jsonl` row; corrupt line in `valid.jsonl` doesn't crash; `test.jsonl` untouched.
- [ ] `test_reports_readiness_reflects_live_raw_after_delete_not_stale_import_json`: import 20 rows, delete 18 down to 2, verify `/reports` returns `readiness.status == "blocked"` & `rows == 2` even though `import.json["rows"] == 20`.

**Verification & Commit:**
- Run: `uv run pytest tests/test_audit_report.py tests/test_data_workbench.py tests/test_api_data_workbench.py tests/test_api_onboarding.py -v`
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(data): 新增数据工作台、match_all 审计复用与两阶段解锁全局 R2 去重`

---

### Task 3: 5-Family Catalog, Resilient `is_model_cached`, MPS Lift, `doctor.py:238`, Acyclic `drift.py` & `PUT /api/projects/{name}/config` (`REQ-SEL-101`, `REQ-SEL-102` backend)

**Files:**
- Modify: `src/ftflow/core/selector.py:72-135,275-333,526-616` (`CatalogModel`, `MODEL_CATALOG`, `MPS_MAX_BASE_B = None`, keep `SMOKE_MAX_BASE_B = 1.0`, keep `DEFAULT_CANDIDATES` & `LIGER_FAMILIES = ("Qwen2.5", "Qwen3")`, forbid `full` on MPS in `_method_of`, fix `_alternatives(pick, kept, budget, choice, profile)`, keep `"无 MPS 后端"` in `_mps_notes`, add `estimate_duration_minutes`, `plain_explanation`, `preset_configs`, zero engine literals!)
- Modify: `src/ftflow/core/doctor.py:238` (update stale `"仅适合 ≤1B 冒烟"` to reflect `memory_gb * 0.6` LoRA budget on MPS)
- Modify: `src/ftflow/core/models.py` (add `is_model_cached(root: Path, model_id: str, *, hf_id: str | None = None) -> bool` catching `(FtwError, OSError)`, ignoring local-dir collision for Hub IDs, falling back to `model_id` on HF when `hf_id is None`, requiring `config.json` on HF snapshots)
- Modify: `src/ftflow/core/drift.py:124-150,288-308` (extend `_recipe_drift()` for `lora_rank`, `lora_alpha`, `lora_target`, `bf16`, `fp16`, `enable_liger_kernel`, `flash_attn`, `packing`, `neat_packing`, `optim` with zero legacy false drift; explicitly route those 10 keys to `unmigrated` detect-only in `resolve_code_wins()`)
- Modify: `src/ftflow/core/generator.py` (add public `project_sample_count(project_dir: Path) -> int | None`, `VisualConfigPatch`, `ApplyConfigOptions` with `drift_checker` callback, `ConfigDriftConflictError`, `clear_adopted_files(project_dir: Path, files: Collection[str]) -> None`, `apply_visual_config` holding dual lock + calling `drift_checker` inside lock + `edits.apply_regeneration(..., lock_held=True, update_baseline=True)` + `rolled_back` check; **ZERO import of `drift.py`**; keep `apply_recommendation` untouched!)
- Modify: `src/ftflow/api/routes_projects.py:343-399` (add `GET /api/models/catalog`, enrich `GET /recommend` using public `generator.project_sample_count` with `None`/`[]` when `choices == []`, add `PUT /api/projects/{name}/config` injecting `drift.detect_drift` callback and using `problem_body` for `409` conflict + releasing idempotency on every error path; keep `/recommend/apply` untouched!)
- Test: `tests/test_selector.py`, `tests/test_doctor.py`, `tests/test_models_cache.py` (new), `tests/test_drift.py`, `tests/test_generator.py`, `tests/test_api_recommend.py`, `tests/test_api_config.py` (new)

**Interfaces & Signatures (`<= 5` params):**
- `selector.py`: `MPS_MAX_BASE_B: float | None = None`; `CatalogModel` & `MODEL_CATALOG` (Qwen, DeepSeek, Llama, Gemma, GLM — `GLM` strictly NOT in `LIGER_FAMILIES`); `_alternatives(pick, kept, budget, choice, profile)`; `estimate_duration_minutes(params_b, method, sample_count, epochs, accelerator) -> float`; `plain_explanation(choice, profile, sample_count) -> str`; `preset_configs(choice, profile, sample_count) -> list[dict[str, Any]]` (never swaps `model.id`).
- `models.py`: `is_model_cached(root: Path, model_id: str, *, hf_id: str | None = None) -> bool`.
- `generator.py`:
  - `project_sample_count(project_dir: Path) -> int | None` (public wrapper over `_sample_count`).
  - `clear_adopted_files(project_dir: Path, files: Collection[str]) -> None`.
  - `ApplyConfigOptions(force_overwrite: bool = False, actor: str = "web", target_profile: HardwareProfile | None = None, drift_checker: Callable[[Path], Sequence[dict[str, Any]]] | None = None)`.
  - `apply_visual_config(root: Path, name: str, patch: VisualConfigPatch, *, options: ApplyConfigOptions | None = None) -> dict[str, Any]` (4 params): dual lock `(runner.project_lock(name), f"edit:{name}")` → `active_project_jobs` (`17`) → explicit MPS+`qlora` check (`2`) → `validate_mapping` (`2`) → `classify_files` + `adopted_files` + `options.drift_checker(project_dir)` filtered to `RECIPE_FILES = {TRAIN_RECIPE_PATH, RECIPE_PATH}` (excluding clean `SPEC_AHEAD` unless in `adopted_files`) → blocked & `!force_overwrite` raises `ConfigDriftConflictError(EXIT_APPROVAL=6, hand_edited_files, adopted_files, drifts)` → `edits.apply_regeneration(..., lock_held=True, update_baseline=True)` → if `rolled_back` raises `FtwError(..., code=EXIT_VERIFY=12)` → else `clear_adopted_files` + unlink stale `.ftflow-new` → returns `drift_after` scoped to `RECIPE_FILES` only.

**HTTP Contracts:**
- `GET /api/models/catalog?series=&tier=&q=&target=local`: returns `{models, series, budget_gb, accelerator}`.
- `GET /api/projects/{name}/recommend?target=<alias>`: adds `hardware`, `budget_gb`, `explanation`, `estimated_minutes`, `presets`, `cached_models` (`None`/`[]` when `choices == []`).
- `POST /api/projects/{name}/recommend/apply`: **UNCHANGED**.
- `PUT /api/projects/{name}/config` (`Idempotency-Key`, scope `f"config:update:{name}"`; **release claim on EVERY error path**):
  - `ConfigUpdateRequest` (`extra="forbid"`): `epochs ∈ [1,20]`, `lr ∈ [1e-7,1e-2]`, `batch_size ∈ [1,64]`, `grad_accum ∈ [1,128]`, `cutoff_len ∈ [128,32768]` with `cutoff_len % 64 == 0`, `lora_rank ∈ [1,256]`, `lora_alpha ∈ [1,512]`, `warmup_ratio ∈ [0.0,0.5]`, `scheduler ∈ {"linear","cosine","cosine_with_restarts","polynomial","constant","constant_with_warmup"} | None`, `efficiency: EfficiencyPatch | None` (`extra="forbid"`, only `liger`/`flash_attn`/`packing`/`offload_optimizer`), `method: Literal["full","lora","qlora"] | None`, `precision: Literal["bf16","fp16"] | None`, `model_source: Literal["modelscope","hf","local","http"] | None`, `force_overwrite: bool = False`.
  - MPS check: `422` **only** when `payload.method == "qlora"` (explicit!) and target `accelerator == "mps"`. When `payload.method is None` and effective Spec method is still `"qlora"` on MPS, allow save and return clear Chinese `warnings: [...]`.
  - Drift/hand-edit conflict: `JSONResponse(status_code=409, content={**problem_body(409, ..., request.url.path, type_uri=ERROR_APPROVAL_REQUIRED, code=EXIT_APPROVAL), "hand_edited_files": ..., "adopted_files": ..., "drifts": ...})`.
  - `200`: `{ok, changes, warnings, edit_id, overwritten, drift_after: {has_drift: false, count: 0}, spec}`.

**Test Cases:**
- [ ] `test_mps_budget_lifts_1b_cap_forbids_qlora_and_full_and_doctor_copy`: 24 GB MPS recommends >1B LoRA with zero `qlora` in choices/alternatives; 64 GB MPS with 60k samples stays `lora`; `"无 MPS 后端"` preserved; `doctor.py:238` no longer claims `≤1B`.
- [ ] `test_catalog_five_series_glm_not_liger_and_presets_keep_model`: 5 series present, `GLM` excluded from `LIGER_FAMILIES`, presets keep `model.id`, `fitness_check.sh` passes.
- [ ] `test_is_model_cached_resilient_and_no_local_collision`: corrupt `settings.json` / `OSError` returns `False`; relative cwd folder matching `org/name` is NOT reported cached; `hf_id=None` falls back to `model_id` on HF; HF dir without `config.json` returns `False`.
- [ ] `test_drift_ten_new_keys_zero_legacy_false_drift_and_detect_only_code_wins`: legacy project clean; each of the 10 new keys detected; `resolve_code_wins()` puts them in `unmigrated`.
- [ ] `test_put_config_validation_explicit_mps_qlora_acyclic_lock_and_cleanup`: bad `cutoff_len`/`scheduler`/unknown `efficiency` key → `422`; MPS explicit `qlora` → `422` vs `method=None` → `200` with `warnings`; hand-edit/adopted/drift → `409` (`problem_body`) + idempotency released + zero writes; `SPEC_AHEAD` passes; unrelated `pipeline` drift does NOT fail `drift_after`; `force_overwrite=True` clears `adopted`/`.ftflow-new` (`GENERATED_CLEAN`, `has_drift=False`); `rolled_back=True` returns `422` (code 12) and preserves `adopted`/`.ftflow-new`; `generator.py` contains zero `drift` import; `GET /recommend` handles `choices == []`.

**Verification & Commit:**
- Run: `uv run pytest tests/test_selector.py tests/test_doctor.py tests/test_models_cache.py tests/test_drift.py tests/test_generator.py tests/test_api_recommend.py tests/test_api_config.py tests/test_cli_select.py -v`
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(selector): 扩展五系列目录、解除 MPS 1B 上限、消除漂移环依赖并支持安全写回`

---

### Task 4: `m1c_helpers.ts`, `api.ts` Wrappers (Auth Blob Download), Multi-Sheet `.xlsx` `NewProjectModal.tsx` & Token-Only CSS (`REQ-DATA-201`, `REQ-DATA-204`, `OQ-02` frontend)

**Files:**
- Create: `web/src/lib/m1c_helpers.ts` (strictly ZERO `import`/`export ... from`, Node 22 erasable TS only)
- Modify: `web/src/lib/api.ts:2255-2358` (update `UploadDataResult`, `ImportDataFormat` at line 2308 to include `"xlsx"`, `ImportUploadedDataPayload` to add `sheet?: string | null`, `ImportUploadedDataResult` to add `readiness`/`sheet`/`status`/`rejected_samples`; add `previewUploadedSheet`, `downloadDataTemplate(fmt, token)` using authenticated `fetch` → Blob URL → revoke, `loadTutorialIntoProject`, `getWorkbenchReports`, `listDataSamples`, `listDataRejects`, `listDataOverlaps`, `editDataSample`, `deleteDataSamples`, `autoDedupeData`, `getModelCatalog`, `updateProjectConfig`; preserve `errorText()` lines 44–50 verbatim!)
- Modify: `web/src/components/NewProjectModal.tsx:20,47,59,215,230,277-291,295,539,572-573` (allow `.xlsx` in `ALLOWED_EXTENSIONS`/`accept`, update `asImportFormat` line 59, error text line 215, dropzone hint lines 572–573; add Sheet selector calling `previewUploadedSheet`; **include `sheet` in `payload` AND `importKeyRef` `signature` at lines 277–291**; show readiness warning banner & authenticated template download buttons; preserve `toApiProjectMethod(` and `<option value="auto">`, zero `#hex`/`rgb(`, zero `any`!)
- Modify: `web/src/styles.css` (token-only CSS outside `:root`/`[data-theme="light"]`/`[data-theme="dark"]`)

**Interfaces (`web/src/lib/m1c_helpers.ts`, zero imports):**
- `readinessMeta(status: string): { label: string; tone: "ok" | "warn" | "bad" }`
- `filterCatalogModels(models: CatalogFilterItem[], series: string, tier: string, query: string): CatalogFilterItem[]`
- `presetLabel(id: string): string`
- `validateConfigDraft(draft: ConfigDraftInput): string | null` (matches backend `PUT /api/projects/{name}/config`, including `cutoff_len % 64 === 0` and allowed `scheduler` values)
- `templateFormats(): readonly { fmt: "csv" | "jsonl" | "xlsx"; label: string }[]`
- `formatEtaMinutes(minutes: number | null | undefined): string`

**Verification & Commit:**
- Gate: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs`
- Commit: `feat(web): 新增 m1c_helpers、鉴权模板下载 API、多 Sheet 上传向导与令牌化样式`

---

### Task 5: `DataLabPanel.tsx` Interactive Data Workbench (`REQ-DATA-202`, `REQ-DATA-203`, `REQ-DATA-204` frontend)

**Files:**
- Create: `web/src/components/DataLabPanel.tsx` (sibling to `DataReports.tsx`; zero `#hex`/`rgb(` even in comments/strings, zero `any`, semantic tokens & `Icons.tsx`, `FriendlyErrorBanner`)

**Behavior & Sections:**
1. **Top Action & Readiness Strip**: Authenticated template download buttons (`downloadDataTemplate(fmt, token)` — NO bare `<a href>`!), «加载内置客服样例» (`loadTutorialIntoProject` with `Idempotency-Key`), live `readiness` badge & advice banner.
2. **Profile Overview (`reports.profile`)**: total rows, character/estimated-token stats (p50/p95/avg), duplicate/short/long/reject counts, quality open questions.
3. **Tabbed Inspector**:
   - **样本抽样与编辑**: `split` toggle (`raw` / `train` / `valid` / `test`, `validated/*` badged read-only), search box, pagination, inline edit row editor (`PATCH /data/samples/{row_index}`), multi-select delete with R4 confirmation dialog (`POST /data/samples/delete` with `confirm=true`), and surfacing `rebuilt === false` + `rebuild_error` cleanly when Phase 2 fails after Phase 1 snapshot commit.
   - **导入坏行 (`rejects`)**: `import_rejected_samples` (`line`, `reason`, truncated `raw`) and `build_rejects`.
   - **泄漏冲突与去重 (`overlaps`)**: full `GET /data/overlaps` table with `raw_rows` jump, plus «一键自动去重» R4 confirmation dialog explaining `test > valid > earliest raw` priority & `vNNN` snapshot retention (`POST /data/dedupe` with `confirm=true`).
4. Invokes `onDataMutated()` so `App.tsx` bumps **both** `detailTick` and `recommendRefreshKey`.

**Verification & Commit:**
- Gate: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs`
- Commit: `feat(web): 新增 DataLabPanel 数据工作台（画像、坏行、编辑删除与一键去重）`

---

### Task 6: `ModelConfigPanel.tsx`, `ModelCatalogModal.tsx`, `DriftConflictModal.tsx`, Wiring & `check_m1c_data_selector.mjs` (`REQ-SEL-101`, `REQ-SEL-102` frontend)

**Files:**
- Create: `web/src/components/ModelConfigPanel.tsx` (plain explanation, VRAM headroom bar, ETA, «速度优先 / 平衡 / 效果优先» preset pills without swapping `model.id`, manual ModelScope/HF model ID input, hyperparam controls & efficiency switches, saves via `PUT /api/projects/{name}/config` with `Idempotency-Key`, displays `warnings` when MPS default `qlora` remains active; zero `#hex`/`rgb(`, zero `any`)
- Create: `web/src/components/ModelCatalogModal.tsx` (5-series filter tabs Qwen/DeepSeek/Llama/Gemma/GLM, tier filter, search, params/VRAM/download GB/Chinese score/`已缓存` badge/feasibility; zero `#hex`/`rgb(`, zero `any`)
- Create: `web/src/components/DriftConflictModal.tsx` (`hand_edited_files`, `adopted_files`, field-level `drifts` table with `spec_value` vs `code_value`, explicit «放弃手改并覆盖写入» → `force_overwrite=true` vs «取消保留手改»; zero `#hex`/`rgb(`, zero `any`)
- Modify: `web/src/components/HomeView.tsx:110` (mention Excel `.xlsx` while keeping ALL 6 `check_m1b_onboarding.mjs` anchors intact)
- Modify: `web/src/App.tsx:1986-2034,2159-2167` (mount `DataLabPanel` as sibling alongside `DataReports` in `#step-1` with `onDataMutated={() => { setDetailTick((t) => t + 1); setRecommendRefreshKey((k) => k + 1); }}`; update line 1991 copy to mention Excel `.xlsx`; mount `ModelConfigPanel` in **both** Simple `#step-2` and Dev mode — keeping `RecommendCard` inside collapsed `<details>` in Simple mode and directly visible in Dev mode; zero bare `✓`/`✗`, zero `any`, preserve all 5 ordered step titles!)
- Create: `web/scripts/check_m1c_data_selector.mjs` (verifies `m1c_helpers.ts` zero-import & pure functions, recursive `.tsx` zero `#hex`/`rgb(` and zero `any`, authenticated Blob template download — no bare `<a href>` to `/api/data/templates`, `NewProjectModal` `sheet` signature, `DataLabPanel`/`ModelConfigPanel`/`ModelCatalogModal`/`DriftConflictModal` anchors, and `App.tsx` dual-mode & `recommendRefreshKey` wiring)

**Verification & Commit:**
- Gate: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs`
- Full backend re-check: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(web): 新增可视化选型配置面板、五系列模型目录与漂移冲突确认弹窗`
