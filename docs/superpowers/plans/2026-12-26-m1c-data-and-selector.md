# M1-C Data Workbench & Visual Selector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M1-C (`REQ-DATA-201~204`, `REQ-SEL-101~102`, `OQ-02`): hardened multi-sheet `.xlsx` import with templates & tutorial-into-project loading, low-sample readiness & pre-build guard, interactive data workbench with immutable snapshots & deadlock-free global R2 auto-dedupe, 5-family model catalog with read-only cache detection & MPS LoRA budget lift (fixing the `_alternatives()` QLoRA bug), drift-safe visual config writeback (`PUT /api/projects/{name}/config`), and sibling React components preserving all M1-A/M1-B static guardrails.

**Architecture:** Strictly preserve `AGENTS.md §3.1` plane boundaries (`web → api → core`), keep `templates/project/*`, `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, and `src/ftflow/core/assets/tutorial/raw.jsonl` byte-identical (`template_hash() == "ab139ca29442b1bf"`), add ONLY `openpyxl` (runtime) and `types-openpyxl` (dev) in Task 1 with zero new npm deps, release non-reentrant `project_lock` before invoking `runner.execute` in `data_workbench.py`, keep `selector.py` 100% pure (zero IO, zero engine literals), and compose sibling frontend panels alongside `DataReports.tsx` and `RecommendCard.tsx` with strictly zero-import `web/src/lib/m1c_helpers.ts`.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, PyYAML, FastAPI, `openpyxl>=3.1.5,<4`, `types-openpyxl>=3.1.5,<4`, pytest, ruff, mypy), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm`), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md` (`REQ-DATA-201~204`, `REQ-SEL-101~102`, `OQ-02`) · **ADR:** `docs/adr/0026-m1c-data-workbench-and-visual-selector.md`

## Global Constraints

- **Frozen files:** Zero edits to `templates/project/*` (`build_data.py.tpl`, `train/recipe.yaml.tpl`, etc.), `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, `src/ftflow/core/assets/tutorial/raw.jsonl` (SHA-256 `468a83ea16b7f70970f19fb6bb14eaec8d1c5f48514357700e92b8afc107fe61`), `web/package.json`, `web/pnpm-lock.yaml`, and `web/src/lib/api.ts:errorText()` (lines 44–50).
- **Dependencies:** Only `openpyxl>=3.1.5,<4` (`[project.dependencies]`) and `types-openpyxl>=3.1.5,<4` (`[dependency-groups].dev`) in **Task 1**. Note sandbox uv vars from `AGENTS.md §1.1`: set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` if `~/.cache/uv` is unwritable.
- **Function limits (`AGENTS.md §4 #2`):** Every new/refactored function signature `<= 5` parameters and body `<= 50` lines. Use frozen option dataclasses (`ImportOptions`, `SampleEdit`, `MutationOptions`, `VisualConfigPatch`, `ApplyConfigOptions`).
- **Layer & engine purity (`scripts/fitness_check.sh`):** Zero reverse imports in `src/ftflow/core/`; zero `"llamafactory"`/`"unsloth"` string literals in `src/ftflow/core/` (outside `core/spec.py`).
- **R2 & immutability:** Every mutation snapshots `datasets/source/vNNN/raw.jsonl` before atomic `os.replace`, appends `agent/audit/<name>.jsonl` (append-only, never deleted), and NEVER edits `datasets/validated/test.jsonl`.
- **Non-reentrant flock safety:** `runner.execute` (`runner.py:1266`) acquires `project-<name>`. Exit `with locks.acquire(...)` **before** calling `runner.execute` or `audit.audit_overlaps`.
- **Frontend static guards:**
  - `check_m1a_fixes.mjs`: preserve all 9 assertions in `RecommendCard.tsx`, `toApiProjectMethod(` and `<option value="auto">` in `NewProjectModal.tsx`.
  - `check_m1b_onboarding.mjs`: ZERO `/#[0-9a-fA-F]{3,8}\b/` (even `#001`/`#bad` in comments/strings!) and ZERO `/rgba?\(/` in ANY `web/src/**/*.tsx`; token-only CSS outside `:root`/`[data-theme="light"]`/`[data-theme="dark"]`; zero bare `✓`/`✗` in `App.tsx`; zero `any`; preserve `DataReports.tsx:148` (`"请先在第 1 步完成「构建数据」"`) and all 6 `HomeView.tsx` anchors and all 5 ordered step titles in `App.tsx`.
  - `web/src/lib/m1c_helpers.ts`: strictly zero `import` / `export ... from`, Node 22 erasable TS syntax only (no `enum`, no `namespace`, no parameter properties).
- **Commit hygiene:** Never `git add -A`; explicit file paths only.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`.
  - *VM baseline note (`AGENTS.md §1.1`):* 2 pre-existing podman container tests fail in environments without podman; all other tests must pass 0 failures.
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs` (plus `node web/scripts/check_m1c_data_selector.mjs` from Task 6 onward).

## Review Focus (Repo-Verified Gotchas)

1. **`importer.run_import` is already at 5 params (`importer.py:973-980`)**: Consolidate `mapping`/`origin`/`sheet` into `ImportOptions` (4 params total). Update ALL callers: `src/ftflow/core/tutorial.py:94`, `src/ftflow/api/routes_data.py:604`, `tests/test_tutorial.py:51`, `tests/test_import.py:534,563,571,597,601`. → **Task 1**.
2. **`importer._find_registered` misses `id == "raw"` and `sheet` (`importer.py:764-774`)**: Without checking both, switching back to Sheet1 (moved to `raw_v001`) or reloading after edits falsely returns `status="duplicate"`. Restrict to `item.get("id") == "raw" and item.get("sheet") == sheet` while keeping `tests/test_import.py:161-175,563-579` green. → **Task 1**.
3. **Excel blank rows skew `rejected_samples[].line`**: `_stream_import_rows` uses `number + offset` (`importer.py:876`), which drifts if blank rows are skipped. Yield `(excel_row_number, row_dict)` from the `.xlsx` reader so `line` tracks real 1-based Excel row numbers. → **Task 1**.
4. **`tests/test_api_actions.py:19-23` has NO `datasets/source/raw.jsonl`**: `POST /api/projects/{name}/runs` (`kind == "data.build"`) must ONLY reject with `422` (`EXIT_QUALITY_GATE`) when `raw.jsonl` **exists** AND effective non-empty rows `< 3`. Meanwhile `importer.run_import` keeps accepting 1–2 rows (`tests/test_import.py`, `tests/test_api_onboarding.py:277,301`). → **Task 1**.
5. **`audit.py:21,278,303` caps overlaps at `MAX_OVERLAPS = 50`**: Keep `MAX_OVERLAPS` inside `audit_overlaps()` for backward compat, and expose `find_all_overlaps()` without truncation for `data_workbench.py`. → **Task 2**.
6. **Non-reentrant flock deadlock between `data_workbench.py` and `runner.execute` (`runner.py:1266`)**: Release `locks.acquire(root, (runner.project_lock(name), f"edit:{name}"))` BEFORE calling `runner.execute` for `data.build` and `audit.audit_overlaps`. Also add dual-lock + `jobs.active_project_jobs` guard to `POST /data/import` and `POST /data/sample/tutorial`. → **Tasks 1 & 2**.
7. **Global dedupe across ALL `raw.jsonl` rows**: Removing only old cross-split pairs leaks again after `build_data.py` re-shuffles. Build Union-Find clusters over all rows of `raw.jsonl`, keeping representative `test.jsonl > valid.jsonl > earliest raw.jsonl row`. → **Task 2**.
8. **Latent MPS bug in `selector._alternatives` (`selector.py:526-546`) & `full` on high-RAM MPS (`selector.py:319-331`)**: Pass `profile` as 5th param to `_alternatives`, forbid `method="qlora"` alternatives on MPS; forbid `method="full"` on MPS in `_method_of`; keep `"无 MPS 后端"` substring in `_mps_notes` (`tests/test_selector.py:122,124`); keep `DEFAULT_CANDIDATES` intact (`tests/test_selector.py:170`, `tests/test_api_recommend.py:51`, `tests/test_cli_select.py:51`). → **Task 3**.
9. **`settings.effective_cache_root(root)` raises `FtwError` on corrupt `settings.json` (`settings.py:321-369`)**: Catch `FtwError` inside `models.is_model_cached(root, model_id, *, hf_id=None)` so `GET /api/models/catalog` stays resilient. → **Task 3**.
10. **Do NOT add caching idempotency to `POST /recommend/apply` (`tests/test_api_recommend.py:101-108`)**: That test expects second call to recompute `changes == []`. Keep `/recommend/apply` untouched and put new idempotent config writes on `PUT /api/projects/{name}/config`. → **Task 3**.
11. **`edits.baseline_update` (`edits.py:305-318`) preserves `baseline["adopted"]`**: After `apply_regeneration` succeeds (`not result["rolled_back"]`), `apply_visual_config` MUST remove overwritten recipe paths from `baseline["adopted"]` and unlink stale `.ftflow-new` sidecars so post-write `has_drift == False` and `FileState.GENERATED_CLEAN`. → **Task 3**.
12. **Existing-file regex trap in `check_m1b_onboarding.mjs:298-309`**: Any `#` followed by 3–8 hex chars (even `#001`, `#bad`, `#def`, `#fff` inside comments or strings!) fails ANY `.tsx` file under `web/src/`. Write `"第 1 行"` / `"编号 1"` instead of `"#001"`. → **Tasks 4–6**.

---

### Task 1: `openpyxl` R4 Dep, Multi-Sheet `.xlsx` Importer, Templates, Tutorial-Into-Project & Readiness Guard (`REQ-DATA-201`, `REQ-DATA-204`, `OQ-02` backend)

**Files:**
- Modify: `pyproject.toml`, `uv.lock` (add `openpyxl>=3.1.5,<4` runtime, `types-openpyxl>=3.1.5,<4` dev)
- Modify: `src/ftflow/core/importer.py:39,155-178,337,496-518,650-685,764-775,835-1010`
- Modify: `src/ftflow/core/tutorial.py:23-28,94-99` (expose public `load_tutorial_bytes() -> bytes`, update `run_import` call to `ImportOptions`, add `import_tutorial_into_project(root: Path, name: str) -> dict[str, Any]`)
- Modify: `src/ftflow/api/routes_data.py:49,100-106,154-176,500-632` (allow `.xlsx`, add `GET /api/projects/{name}/data/uploads/{upload_id}/preview?sheet=<name>`, add `GET /api/data/templates/{fmt}`, add `POST /api/projects/{name}/data/sample/tutorial`, add dual-lock + `active_project_jobs` guard to `POST /data/import` and `POST /data/sample/tutorial`, pass `ImportOptions`)
- Modify: `src/ftflow/api/routes_projects.py:400-445` (pre-build guard on `kind == "data.build"` when `raw.jsonl` exists and effective non-empty rows `< 3`)
- Update callers: `tests/test_tutorial.py:51`, `tests/test_import.py:534,563,571,597,601`
- Test: `tests/test_import.py` (new `.xlsx`, zip-bomb/XXE/macro/symlink, multi-sheet, `_find_registered`, `raw` in `rejected_samples`, `readiness`), `tests/test_api_onboarding.py` (`.xlsx` upload/preview sheet switch/import, templates, tutorial-into-project, dual-lock `409`), `tests/test_api_actions.py` (`raw.jsonl` with 2 rows → `422` code 5; absent `raw.jsonl` still `202`)

**Interfaces & Signatures (`<= 5` params):**
- `importer.py`:
  - Constants:
    - `SUPPORTED_FORMATS = ("jsonl", "json", "csv", "xlsx")`
    - `XLSX_MAX_MEMBERS = 1000`
    - `XLSX_MAX_UNCOMPRESSED_BYTES = 150 * 1024 * 1024`
    - `XLSX_RATIO_FLOOR_BYTES = 4096`
    - `XLSX_MAX_COMPRESSION_RATIO = 100`
    - `XLSX_MAX_SHEETS = 50`, `XLSX_MAX_COLUMNS = 128`, `XLSX_MAX_ROWS = 200_000`, `XLSX_MAX_CELL_BYTES = 1024 * 1024`
    - `READINESS_MIN_ROWS = 3`, `READINESS_RECOMMENDED_ROWS = 20`
  - `@dataclass(frozen=True) class ImportOptions`: `mapping: Mapping[str, str] | None = None`, `origin: str | None = None`, `sheet: str | None = None`
  - `assess_readiness(row_count: int) -> dict[str, Any]` → `{"status": "blocked"|"low"|"ready", "rows": n, "min_required": 3, "recommended_min": 20, "message": str, "advice": str}`
  - `count_effective_rows(path: Path, *, stop_at: int = READINESS_MIN_ROWS) -> int` (streams non-blank lines, stops at `stop_at`, O(1) memory)
  - `_validate_xlsx_archive(path: Path) -> None` (rejects non-zip, symlink `0o120000`, `..`/abs/`\`/`\x00` paths, `vbaProject.bin`/`.xlm`, `>1000` members, `>150 MiB` uncompressed, ratio `>100:1` above `4096` B, case-insensitive `b"<!doctype"`/`b"<!entity"` across chunked `.xml`/`.rels` reads with overlap tail)
  - `_iter_xlsx_rows(path: Path, sheet: str | None) -> Iterator[tuple[int, dict[str, Any]]]` (always `wb.close()` in `finally`, `read_only=True, data_only=True`, coerces scalars to `str`, tracks real 1-based Excel row numbers across blank rows)
  - `preview_upload(path: Path, *, fmt: str | None = None, max_rows: int = PREVIEW_DEFAULT_MAX_ROWS, sheet: str | None = None) -> dict[str, Any]` (4 params; adds `sheets: list[{name, estimated_rows, is_empty}]`, `selected_sheet: str | None`, `readiness` for `.xlsx` & existing formats)
  - `_find_registered(project_dir: Path, digest: str, mapping: dict[str, str] | None = None, *, sheet: str | None = None) -> dict[str, Any] | None` (4 params; requires `item.get("id") == "raw" and item.get("sheet") == sheet`)
  - `run_import(project_dir: Path, source: Path, fmt: str | None = None, *, options: ImportOptions | None = None) -> dict[str, Any]` (4 params; persists `"sheet"` into `sources.lock` & `import.json` when non-`None`, includes truncated `"raw"` in each `rejected_samples` item while keeping `rejected: int`, attaches `"readiness"`)
  - `build_template_bytes(fmt: str) -> tuple[bytes, str, str]` (`(payload, media_type, filename)` for `"csv"`, `"jsonl"`, `"xlsx"`; raises `FtwError(..., code=EXIT_PARSE)` otherwise)
- `tutorial.py`:
  - `load_tutorial_bytes() -> bytes`
  - `import_tutorial_into_project(root: Path, name: str) -> dict[str, Any]` (writes temp file from `load_tutorial_bytes()`, calls `run_import(..., fmt="jsonl", options=ImportOptions(origin=TUTORIAL_ORIGIN))`, regenerates `profile.json`, returns `{ok, origin, rows, bad_rows, format, sha256, snapshot, readiness, status}`)

**HTTP Contracts:**
- `POST /api/projects/{name}/data/upload` (singular, preserved!): accepts `.jsonl`/`.json`/`.csv`/`.xlsx`; for `.xlsx` returns existing fields plus `sheets`, `selected_sheet`, `readiness` (defaulting to first non-empty sheet).
- `GET /api/projects/{name}/data/uploads/{upload_id}/preview?sheet=<name>`: validates `UPLOAD_ID_PATTERN`, locates staged file in `agent/uploads/{name}/{upload_id}/` (rejects traversal/`404`), re-samples with `importer.preview_upload(src, sheet=sheet)`; unknown sheet → `422` (`EXIT_PARSE`).
- `POST /api/projects/{name}/data/import`: `DataImportRequest` adds `sheet: str | None = None`, expands `format` Literal with `"xlsx"`; acquires `locks.acquire(root, (runner.project_lock(name), f"edit:{name}"))` and checks `not jobs.active_project_jobs(root, name)` (`409` / `EXIT_CONCURRENT=17` — releasing idempotency claim); returns existing keys plus `readiness`, `sheet`, `status`, `rejected_samples`.
- `GET /api/data/templates/{fmt}`: `fmt ∈ {"csv", "jsonl", "xlsx"}` → `200` attachment (`text/csv`, `application/x-ndjson`, `application/vnd.openxmlformats-officedocument.spreadsheetml.sheet`); invalid `fmt` → `422`.
- `POST /api/projects/{name}/data/sample/tutorial`: requires `Idempotency-Key` (scope `f"data:tutorial:{name}"`), acquires `(runner.project_lock(name), f"edit:{name}")`, rejects active jobs (`409`/code 17), calls `tutorial.import_tutorial_into_project(root, name)` → `200`.
- `POST /api/projects/{name}/runs` (`kind == "data.build"`): when `(proj_dir / "datasets/source/raw.jsonl").is_file()` and `importer.count_effective_rows(raw_path) < 3`, release idempotency claim and return `422` Problem Details (`code=EXIT_QUALITY_GATE`, `readiness: {...}`).

**Test Cases:**
- [ ] `test_xlsx_multisheet_first_nonempty_scalar_coercion_and_row_numbers`: workbook with empty cover sheet, `Data` sheet (int/float/bool/date/formula/blank row/1 bad row), `Other` sheet → default picks `Data`, switching to `Other` re-previews, `rejected_samples[0]` has exact Excel row number and truncated `"raw"`, `sources.lock` records `sheet`.
- [ ] `test_xlsx_security_rejects_nonzip_symlink_traversal_macro_zipbomb_and_xxe`: each attack vector raises `EXIT_PARSE (3)`. Also test chunk-boundary split `<!ENTITY` across 64 KiB boundary.
- [ ] `test_find_registered_checks_active_raw_id_and_sheet`: Sheet1 → Sheet2 → Sheet1 re-imports as `status="imported"` (not `duplicate`); consecutive identical file+mapping+sheet remains `duplicate` (`test_import.py:161-175,563-579`).
- [ ] `test_templates_download_and_tutorial_into_existing_project`: all 3 formats valid (`.xlsx` readable by `openpyxl`); tutorial loads into existing project with `origin="builtin://tutorial/raw.jsonl"`, returns `409`/17 when project has active job, keeps `assets/tutorial/raw.jsonl` & `template_hash()` untouched.
- [ ] `test_readiness_tiers_and_prebuild_guard`: 2 rows import succeeds with `readiness.status="blocked"`, 5 rows `"low"`, 20 rows `"ready"`; `POST /runs` (`data.build`) returns `422` (code 5 + `readiness`) when `raw.jsonl` has 2 rows, and still returns `202` when `raw.jsonl` is absent (`test_api_actions.py`).

**Verification & Commit:**
- Run: `uv run pytest tests/test_import.py tests/test_tutorial.py tests/test_api_onboarding.py tests/test_api_actions.py tests/test_build_data_split.py -v`
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(importer): 新增 openpyxl 多 Sheet 安全导入、模板下载、示例加载与低样本守卫`

---

### Task 2: `audit.py` Public Helpers, `data_workbench.py`, Extended `/reports` & Global R2 Auto-Dedupe (`REQ-DATA-202`, `REQ-DATA-203` backend)

**Files:**
- Modify: `src/ftflow/core/audit.py:110-306` (export `build_prompt`, `compare_prompts`, `PromptIndex`, `find_all_overlaps` with NO `MAX_OVERLAPS=50` cap; preserve `audit_overlaps()` behavior intact)
- Modify: `src/ftflow/core/lifecycle.py:164` (expose public `append_project_audit(root, slug, record)` wrapping/renaming `_append_project_audit` with alias)
- Create: `src/ftflow/core/data_workbench.py` (zero reverse imports!)
- Modify: `src/ftflow/api/routes_data.py:492-498` (extend `GET /api/projects/{name}/reports`, add sample/reject/overlap/edit/delete/dedupe endpoints)
- Test: `tests/test_audit_report.py` (extended for `find_all_overlaps` > 50 overlaps), `tests/test_data_workbench.py` (new), `tests/test_api_data_workbench.py` (new)

**Interfaces & Signatures (`<= 5` params):**
- `audit.py`:
  - `build_prompt(row: dict[str, Any]) -> Prompt`
  - `compare_prompts(left: Prompt, right: Prompt) -> tuple[str, float] | None`
  - `PromptIndex = _PromptIndex`
  - `find_all_overlaps(splits: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]` (returns `{split, other_split, row, test_row, kind, score, prompt}` without `MAX_OVERLAPS` cap)
- `core/data_workbench.py`:
  - `@dataclass(frozen=True) class SampleEdit`: `row_index: int` (1-based), `messages: list[dict[str, str]]`, `actor: str = "web"`, `rebuild: bool = True`
  - `@dataclass(frozen=True) class MutationOptions`: `confirm: bool = False`, `actor: str = "web"`, `rebuild: bool = True`
  - `read_workbench_reports(project_dir: Path) -> dict[str, Any]` → `{leakage, evaluation, profile, import_report, data_quality, rejects_count, readiness}`
  - `list_samples(project_dir: Path, *, offset: int = 0, limit: int = 20, query: str = "", split: str = "raw") -> dict[str, Any]` (`split ∈ {"raw", "train", "valid", "test"}`; `limit ∈ [1, 100]`, `offset >= 0`; returns `{split, readonly, total, offset, limit, items: [{row, prompt, response, messages}]}`; `validated/*` strictly `readonly=True`)
  - `list_overlap_conflicts(project_dir: Path, *, limit: int = 200) -> dict[str, Any]` (calls `audit.find_all_overlaps` across current `validated/{train,valid,test}.jsonl`, maps each conflict's normalized prompt to 1-based `raw_rows: list[int]` in `raw.jsonl`, returns `{total, truncated, items}`)
  - `edit_sample_row(root: Path, name: str, edit: SampleEdit) -> dict[str, Any]` (validates `messages` has non-empty `user` + `assistant` via `importer.normalize`, snapshots `vNNN`, atomic `os.replace`, updates `sources.lock` preserving `origin`, refreshes `profile.json`, appends audit, **exits lock block**, then runs `build_data.py` + `audit_overlaps` if `rebuild` and `>= 3` rows)
  - `delete_sample_rows(root: Path, name: str, row_indices: Sequence[int], *, options: MutationOptions | None = None) -> dict[str, Any]` (R4 `confirm=False` → `EXIT_APPROVAL=6`; prevents deleting all rows → `EXIT_PARSE=3`; two-phase lock release before rebuild/audit)
  - `auto_dedupe_project(root: Path, name: str, *, options: MutationOptions | None = None) -> dict[str, Any]` (R4 `confirm=False` → `EXIT_APPROVAL=6`; Union-Find global cluster dedupe across ALL `raw.jsonl` rows using `audit.build_prompt` + `PromptIndex` + `compare_prompts`; representative priority `validated/test.jsonl` > `validated/valid.jsonl` > earliest `raw.jsonl` row; leaves empty-prompt rows intact; never edits `validated/test.jsonl`; two-phase lock release before rebuild/audit)

**HTTP Contracts:**
- `GET /api/projects/{name}/reports`: preserves `leakage`, `evaluation`; adds `profile`, `import_report`, `data_quality`, `rejects_count`, `readiness`.
- `GET /api/projects/{name}/data/samples?offset=0&limit=20&query=&split=raw` → `200` paginated samples (`limit ∈ [1,100]`, `offset >= 0`, unknown `split` → `422`).
- `GET /api/projects/{name}/data/rejects?limit=50` → `200 {import_rejected_count, import_rejected_samples, build_rejects_count, build_rejects}` (reads `import.json` + bounded tail of `datasets/source/rejects.jsonl`).
- `GET /api/projects/{name}/data/overlaps?limit=200` → `200` full conflict list with `raw_rows` pointers.
- `PATCH /api/projects/{name}/data/samples/{row_index}` (`Idempotency-Key`, body `{messages, rebuild?: true}`) → `200 {ok, snapshot, rows, readiness, rebuilt, leakage, audit_ref}`; out-of-range/bad messages → `422`; active job → `409` (code 17).
- `POST /api/projects/{name}/data/samples/delete` (`Idempotency-Key`, body `{row_indices: list[int], confirm: bool = false, rebuild?: true}`) → `200`; `!confirm` → `409` (code 6, `approval-required`); active job → `409` (code 17).
- `POST /api/projects/{name}/data/dedupe` (`Idempotency-Key`, body `{confirm: bool = false, rebuild?: true}`) → `200 {ok, removed_count, cluster_count, kept_rows, snapshot, readiness, rebuilt, leakage, audit_ref}`; `!confirm` → `409` (code 6); active job → `409` (code 17).

**Test Cases:**
- [ ] `test_find_all_overlaps_exceeds_max_overlaps_50`: generate 60 overlapping rows, assert `audit_overlaps()` still caps at 50 while `find_all_overlaps()` returns all 60.
- [ ] `test_edit_and_delete_snapshot_lock_release_and_no_deadlock`: real workspace with `build_data.py` (or fake runner verifying `project-<name>` lock is NOT held when `runner.execute` is entered!), assert `v001/raw.jsonl` created, `sources.lock` updated, `profile.json` refreshed, `agent/audit/<name>.jsonl` appended, `reports/leakage.json` updated, `test.jsonl` never hand-edited.
- [ ] `test_delete_and_dedupe_enforce_r4_r1_r6_and_readiness`: `confirm=False` → `EXIT_APPROVAL (6)` / `409`; active job → `EXIT_CONCURRENT (17)` / `409`; deleting down to 2 rows skips `build_data.py` and returns `readiness.status="blocked"`.
- [ ] `test_global_auto_dedupe_prevents_reshuffle_leakage_and_prefers_test`: seed `raw.jsonl` with duplicate pairs inside `train` + cross `train`/`test` near-dupes (Jaccard >= 0.8), verify Union-Find drops duplicates across ALL `raw.jsonl`, keeps the `test.jsonl` representative over `valid`/`train`, rebuilds cleanly with `leakage.ok is True` and `0` overlaps.
- [ ] `test_extended_reports_and_samples_pagination_readonly_validated`: verifies additive `/reports` keys, `validated/test.jsonl` returns `readonly: true`, rejects invalid `offset`/`limit`/`split` with `422`.

**Verification & Commit:**
- Run: `uv run pytest tests/test_audit_report.py tests/test_data_workbench.py tests/test_api_data_workbench.py tests/test_api_onboarding.py -v`
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(data): 新增数据工作台、无截断审计复用与两阶段解锁全局 R2 去重`

---

### Task 3: 5-Family Catalog, `is_model_cached`, MPS Cap Lift, `_alternatives` Fix, `drift.py` & `PUT /api/projects/{name}/config` (`REQ-SEL-101`, `REQ-SEL-102` backend)

**Files:**
- Modify: `src/ftflow/core/selector.py:72-135,275-333,526-616` (`CatalogModel`, `MODEL_CATALOG`, lift `MPS_MAX_BASE_B = None`, keep `SMOKE_MAX_BASE_B = 1.0`, keep `DEFAULT_CANDIDATES` & `LIGER_FAMILIES = ("Qwen2.5", "Qwen3")` untouched, forbid `full` on MPS in `_method_of`, fix `_alternatives(pick, kept, budget, choice, profile)`, keep `"无 MPS 后端"` in `_mps_notes`, add `estimate_duration_minutes`, `plain_explanation`, `preset_configs`, zero engine literals!)
- Modify: `src/ftflow/core/models.py` (add `is_model_cached(root: Path, model_id: str, *, hf_id: str | None = None) -> bool` catching `FtwError` from `settings.effective_cache_root`)
- Modify: `src/ftflow/core/drift.py:124-150` (extend `_recipe_drift()` for `lora_rank`, `lora_alpha`, `bf16`, `fp16`, `enable_liger_kernel`, `flash_attn`, `packing` with zero false drift on legacy projects)
- Modify: `src/ftflow/core/generator.py` (add `VisualConfigPatch`, `ApplyConfigOptions`, `clear_adopted_files`, `apply_visual_config` with combined drift/hand-edit check + `edits.apply_regeneration` + `rolled_back` check + `.ftflow-new` unlink; keep `apply_recommendation` untouched!)
- Modify: `src/ftflow/api/routes_projects.py:343-399` (add `GET /api/models/catalog`, enrich `GET /api/projects/{name}/recommend` additively with `hardware`, `budget_gb`, `explanation`, `estimated_minutes`, `presets`, `cached_models`, add `PUT /api/projects/{name}/config`; do NOT change `/recommend/apply`!)
- Test: `tests/test_selector.py` (MPS >1B LoRA, MPS no `qlora` in choices OR alternatives, MPS no `full`, `MODEL_CATALOG` 5 series, `GLM` not in `LIGER_FAMILIES`, presets never swap `model.id`), `tests/test_models_cache.py` (new, including corrupt `settings.json`), `tests/test_drift.py` (+7 keys & zero false legacy drift), `tests/test_api_recommend.py` (enriched keys + `/recommend/apply` unchanged), `tests/test_api_config.py` (new)

**Interfaces & Signatures (`<= 5` params):**
- `selector.py`:
  - `MPS_MAX_BASE_B: float | None = None` (keep `SMOKE_MAX_BASE_B = 1.0`, `LIGER_FAMILIES = ("Qwen2.5", "Qwen3")`)
  - `class CatalogModel(Strict)`: `id`, `hf_id`, `series: Literal["Qwen", "DeepSeek", "Llama", "Gemma", "GLM"]`, `family`, `params_b`, `tier: Literal["lite", "balanced", "high"]`, `download_gb`, `min_vram_lora_gb`, `min_vram_qlora_gb`, `chinese_score: int`, `summary`, `tags: tuple[str, ...]`
  - `MODEL_CATALOG: tuple[CatalogModel, ...]` (covers Qwen, DeepSeek, Llama, Gemma, GLM; `GLM` strictly NOT in `LIGER_FAMILIES`)
  - `_alternatives(pick: ModelCandidate, kept: list[ModelCandidate], budget: float, choice: Choice, profile: HardwareProfile) -> list[Note]` (5 params; forbids `method="qlora"` when `profile.accelerator == "mps"`)
  - `estimate_duration_minutes(params_b: float, method: str, sample_count: int | None, epochs: int, accelerator: str) -> float` (5 params)
  - `plain_explanation(choice: Choice, profile: HardwareProfile, sample_count: int | None) -> str`
  - `preset_configs(choice: Choice, profile: HardwareProfile, sample_count: int | None) -> list[dict[str, Any]]` (`speed`, `balanced`, `quality`; never changes `choice.model`!)
- `models.py`:
  - `is_model_cached(root: Path, model_id: str, *, hf_id: str | None = None) -> bool` (catches `FtwError` on corrupt `settings.json`)
- `generator.py`:
  - `@dataclass(frozen=True) class VisualConfigPatch`: `model_id`, `model_source`, `method`, `precision`, `lora_rank`, `lora_alpha`, `lr`, `epochs`, `batch_size`, `grad_accum`, `cutoff_len`, `scheduler`, `warmup_ratio`, `efficiency`, `target`
  - `@dataclass(frozen=True) class ApplyConfigOptions`: `force_overwrite: bool = False`, `actor: str = "web"`, `target_profile: HardwareProfile | None = None`
  - `apply_visual_config(root: Path, name: str, patch: VisualConfigPatch, *, options: ApplyConfigOptions | None = None) -> dict[str, Any]` (4 params; checks active jobs → `EXIT_CONCURRENT=17`, checks MPS+`qlora` → `EXIT_CONFIG=2`, builds validated YAML, performs combined check of `HAND_EDITED_STATES` + `adopted_files` + `drift.detect_drift` excluding pure `SPEC_AHEAD` → if blocked & `!force_overwrite` raises `ConfigDriftConflictError(EXIT_APPROVAL=6, hand_edited_files, adopted_files, drifts)` with zero writes; writes via `edits.apply_regeneration(..., update_baseline=True)`; if `result["rolled_back"]` raises `FtwError(..., code=EXIT_VERIFY=12)`; else removes overwritten recipes from `baseline["adopted"]` and unlinks stale `.ftflow-new` sidecars)

**HTTP Contracts:**
- `GET /api/models/catalog?series=&tier=&q=&target=local`: returns `{models: [...with cached: bool, fits_lora: bool, fits_qlora: bool], series: [...], budget_gb, accelerator}`. `cached` via `models.is_model_cached`.
- `GET /api/projects/{name}/recommend?target=<alias>`: keeps all existing keys; adds `hardware`, `budget_gb`, `explanation`, `estimated_minutes`, `presets`, `cached_models`.
- `POST /api/projects/{name}/recommend/apply`: **UNCHANGED** (no response-caching idempotency).
- `PUT /api/projects/{name}/config` (`Idempotency-Key`, scope `f"config:update:{name}"`):
  - Strict Pydantic bounds: `epochs: int [1,20]`, `lr: float [1e-7,1e-2]`, `batch_size: int [1,64]`, `grad_accum: int [1,128]`, `cutoff_len: int [128,8192]`, `lora_rank: int [1,256]`, `lora_alpha: int [1,512]`, `warmup_ratio: float [0.0,0.5]`, `scheduler: str | None`, `method: Literal["full","lora","qlora"] | None`, `precision: Literal["bf16","fp16"] | None`, `model_source: Literal["modelscope","hf","local","http"] | None`, `efficiency: dict[str, bool] | None`, `force_overwrite: bool = False`.
  - Errors: `422` invalid bounds or `qlora` on MPS target or `rolled_back` (`EXIT_VERIFY=12`); `409` active job (`code=17`); `409` drift/hand-edit conflict (`code=6`, `urn:ftflow:error:approval-required`, body includes `hand_edited_files`, `adopted_files`, `drifts`).
  - `200`: `{ok, changes, edit_id, overwritten, drift_after: {has_drift: false, count: 0}, spec: ...}`.

**Test Cases:**
- [ ] `test_mps_budget_lifts_1b_cap_and_forbids_qlora_and_full_in_choices_and_alternatives`: on 24 GB MPS (`14.4 GB`), `Qwen/Qwen3-4B` (`10 GB`) LoRA succeeds; no choice or alternative has `qlora`; on 64 GB MPS with 60k samples, `_method_of` still returns `lora` (not `full`); `"无 MPS 后端"` present; `DEFAULT_CANDIDATES` still picks `Qwen/Qwen3-4B` on 12 GB CUDA.
- [ ] `test_catalog_five_series_glm_not_liger_and_presets_keep_model`: all 5 series present, `GLM` absent from `LIGER_FAMILIES`, presets keep `choice.model` identical, `fitness_check.sh` passes.
- [ ] `test_is_model_cached_handles_corrupt_settings_and_hf_id`: corrupt `settings.json` returns `False` without crashing; finds ModelScope & HF cached snapshots.
- [ ] `test_drift_detects_seven_new_recipe_keys_with_zero_legacy_false_drift`: legacy project reports `has_drift == False`; hand-editing each of `lora_rank`, `lora_alpha`, `bf16`, `fp16`, `enable_liger_kernel`, `flash_attn`, `packing` is detected cleanly.
- [ ] `test_put_config_bounds_mps_qlora_spec_ahead_drift_conflict_and_adopted_cleanup`:
  - bad bounds / MPS `qlora` → `422`; active job → `409` (code 17);
  - hand-edited/adopted/drifted + `force_overwrite=False` → `409` (code 6) with zero disk changes;
  - `SPEC_AHEAD` (clean disk) succeeds without `force_overwrite`;
  - `force_overwrite=True` updates spec + recipes, clears `adopted`, removes stale `.ftflow-new`, leaves `has_drift == False` & `FileState.GENERATED_CLEAN`;
  - mocked `rolled_back=True` returns `422` (code 12) and preserves `adopted`/`.ftflow-new`.

**Verification & Commit:**
- Run: `uv run pytest tests/test_selector.py tests/test_models_cache.py tests/test_drift.py tests/test_generator.py tests/test_api_recommend.py tests/test_api_config.py tests/test_cli_select.py -v`
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(selector): 扩展五系列目录、解除 MPS 1B 上限、修复备选 bug 并支持漂移安全写回`

---

### Task 4: `m1c_helpers.ts`, `api.ts` Wrappers, Multi-Sheet `.xlsx` `NewProjectModal.tsx` & Token-Only CSS (`REQ-DATA-201`, `REQ-DATA-204`, `OQ-02` frontend)

**Files:**
- Create: `web/src/lib/m1c_helpers.ts` (strictly ZERO `import`/`export ... from`, Node 22 erasable TS only)
- Modify: `web/src/lib/api.ts` (add M1-C typed interfaces & wrappers: `previewUploadedSheet`, `templateDownloadUrl`, `downloadDataTemplate`, `loadTutorialIntoProject`, `getWorkbenchReports`, `listDataSamples`, `listDataRejects`, `listDataOverlaps`, `editDataSample`, `deleteDataSamples`, `autoDedupeData`, `getModelCatalog`, `updateProjectConfig`; preserve `errorText()` lines 44–50 verbatim!)
- Modify: `web/src/components/NewProjectModal.tsx:20,47,230,295,539` (allow `.xlsx`, Sheet selector dropdown backed by `previewUploadedSheet`, readiness warning banner, template download links; preserve `toApiProjectMethod(` and `<option value="auto">`, zero `#hex`/`rgb(`, zero `any`!)
- Modify: `web/src/styles.css` (token-only CSS outside `:root`/`[data-theme="light"]`/`[data-theme="dark"]` for DataLab, ModelConfig, CatalogModal, DriftModal, sheet picker, readiness badges — zero hardcoded `rgb()/rgba()/#hex` outside theme blocks!)

**Interfaces (`web/src/lib/m1c_helpers.ts`, zero imports):**
- `readinessMeta(status: string): { label: string; tone: "ok" | "warn" | "bad" }`
- `filterCatalogModels(models: CatalogFilterItem[], series: string, tier: string, query: string): CatalogFilterItem[]`
- `presetLabel(id: string): string`
- `validateConfigDraft(draft: ConfigDraftInput): string | null` (bounds matching backend `PUT /api/projects/{name}/config`)
- `templateFormats(): readonly { fmt: "csv" | "jsonl" | "xlsx"; label: string }[]`
- `formatEtaMinutes(minutes: number | null | undefined): string`

**Verification & Commit:**
- Gate: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs`
- Commit: `feat(web): 新增 m1c_helpers、API 封装、多 Sheet Excel 上传向导与令牌化样式`

---

### Task 5: `DataLabPanel.tsx` Interactive Data Workbench (`REQ-DATA-202`, `REQ-DATA-203`, `REQ-DATA-204` frontend)

**Files:**
- Create: `web/src/components/DataLabPanel.tsx` (sibling to `DataReports.tsx` — zero `#hex`/`rgb(` even in comments/strings, zero `any`, uses semantic tokens & `Icons.tsx`, uses `FriendlyErrorBanner`)

**Behavior & Sections:**
1. **Top Action & Readiness Strip**: Download CSV/JSONL/Excel templates, «加载内置客服样例» (`loadTutorialIntoProject` with `Idempotency-Key`), low-sample `readiness` badge & advice banner (`blocked` / `low` / `ready`).
2. **Profile Overview (`reports.profile`)**: total rows, character/estimated-token stats (p50/p95/avg), duplicate/short/long/reject counts, quality open questions / warnings.
3. **Tabbed Inspector**:
   - **样本抽样与编辑**: `split` toggle (`raw` / `train` / `valid` / `test`, with `validated/*` clearly badged read-only), search box, pagination, inline edit modal/row editor (`PATCH /data/samples/{row_index}`), multi-select delete with R4 confirmation dialog (`POST /data/samples/delete` with `confirm=true`).
   - **导入坏行 (`rejects`)**: displays `import_rejected_samples` (`line`, `reason`, truncated `raw` preview) and `build_rejects`.
   - **泄漏冲突与去重 (`overlaps`)**: displays full `GET /data/overlaps` table with `raw_rows` jump button, plus «一键自动去重» R4 confirmation dialog explaining `test > valid > earliest raw` priority and `vNNN` snapshot retention (`POST /data/dedupe` with `confirm=true`).
4. Calls `onDataMutated()` callback so `App.tsx` refreshes `detailTick` (keeping `DataReports.tsx` and step 2 recommendations in sync).

**Verification & Commit:**
- Gate: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs`
- Commit: `feat(web): 新增 DataLabPanel 数据工作台（画像、坏行、编辑删除与一键去重）`

---

### Task 6: `ModelConfigPanel.tsx`, `ModelCatalogModal.tsx`, `DriftConflictModal.tsx`, Wiring & `check_m1c_data_selector.mjs` (`REQ-SEL-101`, `REQ-SEL-102` frontend)

**Files:**
- Create: `web/src/components/ModelConfigPanel.tsx` (plain explanation, VRAM headroom bar, ETA, «速度优先 / 平衡 / 效果优先» preset pills without swapping `model.id`, manual ModelScope/HF model ID input, intuitive hyperparam controls + efficiency switches, saves via `PUT /api/projects/{name}/config` with `Idempotency-Key`; zero `#hex`/`rgb(`, zero `any`)
- Create: `web/src/components/ModelCatalogModal.tsx` (5-series filter tabs Qwen/DeepSeek/Llama/Gemma/GLM, tier filter, search, cards showing params/VRAM/download GB/Chinese score/`已缓存` badge/feasibility; zero `#hex`/`rgb(`, zero `any`)
- Create: `web/src/components/DriftConflictModal.tsx` (shows `hand_edited_files`, `adopted_files`, field-level `drifts` table with `spec_value` vs `code_value`, explicit «放弃手改并覆盖写入» triggering `force_overwrite=true` vs «取消保留手改»; zero `#hex`/`rgb(`, zero `any`)
- Modify: `web/src/components/HomeView.tsx:110` (mention Excel `.xlsx` while keeping ALL 6 `check_m1b_onboarding.mjs` anchors intact)
- Modify: `web/src/App.tsx:1986-2034,2159-2167` (mount `DataLabPanel` as sibling alongside `DataReports` in `#step-1`; update line 1991 copy to mention Excel `.xlsx`; mount `ModelConfigPanel` in `#step-2` while keeping `RecommendCard` inside collapsed `<details>` in simple mode and live directly in dev mode; zero bare `✓`/`✗`, zero `any`, preserve all 5 ordered step titles!)
- Create: `web/scripts/check_m1c_data_selector.mjs` (verifies `m1c_helpers.ts` zero-import & pure functions, recursive `.tsx` zero `#hex`/`rgb(` and zero `any`, template/tutorial/readiness/catalog/drift modal anchors, and `App.tsx` sibling wiring)

**Verification & Commit:**
- Gate: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs`
- Full backend re-check before final handoff: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(web): 新增可视化选型配置面板、五系列模型目录与漂移冲突确认弹窗`
