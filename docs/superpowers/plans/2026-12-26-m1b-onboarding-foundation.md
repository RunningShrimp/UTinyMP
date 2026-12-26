# M1-B Onboarding Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M1-B onboarding foundation (`REQ-ONB-001` through `REQ-ONB-005` and `OQ-07`): workspace settings center with `0600` secret storage & zero-leakage runtime wiring, Web environment doctor API with R1/R4/R7 guards, Spec `display_name` + two-stage trash project lifecycle + slug-reuse isolation, bundled one-click tutorial sample, light-default dual-theme offline frontend with modular `App.tsx` & natural 5-step flow, and stale docs/CLI help cleanup.

**Architecture:** Preserve `AGENTS.md §3.1` plane boundaries (`web → api → core`, `agent/supervisor → core`, `deploy → core`) and zero new dependencies (`pyproject.toml`, `uv.lock`, `web/package.json`, `web/pnpm-lock.yaml` untouched). Split non-secret preferences (`state/settings.json`) from atomic `0600` secrets (`state/secrets.json`), pass secret names only to container argv (`-e HF_TOKEN`), keep `templates/project/*` frozen (`paths.template_hash()` unchanged), use additive nullable SQLite migrations (`archived_at`, `trash_id`) with zero changes to chat enum/summary contracts, and preserve all `web/scripts/check_m1a_fixes.mjs` slice anchors during `App.tsx` modularization.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, PyYAML, FastAPI, sqlite3, pytest, ruff, mypy), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm`), Node.js 22 native TS check scripts (`.mjs`), Podman.

**Spec:** `docs/spec/prd-v1.0.md` (`REQ-ONB-001~005`, `NFR-01`, `OQ-07`) · **ADR:** `docs/adr/0025-m1b-onboarding-settings-doctor-lifecycle.md`

## Global Constraints

- Zero changes to `pyproject.toml`, `uv.lock`, `web/package.json`, `web/pnpm-lock.yaml`, and `templates/project/*` (keep `paths.template_hash()` byte-identical).
- Keep all new/refactored function signatures `<= 5` params and functions `<= 50` lines (`AGENTS.md §4 #2`).
- Keep `ConversationState`, `ConversationStage`, `ApprovalKind`, and `routes_chat.py:_conversation_summary()` 7-key contract untouched (`tests/test_chat_contract.py`, `tests/test_api_chat.py:353-355`).
- Keep `remote.container_train_argv()` mounting `MODELSCOPE_CACHE=/cache/modelscope` (`tests/test_remote.py:681`).
- Keep `distill.py:EXECUTABLE_ENV_WHITELIST` untouched (never leak keys into executable seed verification scripts).
- Never emit secret values into `argv`, `cmd.json`, `jobs.db`, `error.json`, logs, or `GET /api/settings`; never write raw workspace secrets into `os.environ`.
- Never delete or move append-only files: `agent/audit/<slug>.jsonl`, `agent/edits/<slug>.jsonl`, `state/signals/<job_id>.jsonl`.
- Keep `AGENTS.md` strictly `<= 400` lines and `< 32,768` bytes (currently `386` lines / `32,668` bytes — only 100 bytes headroom!).
- Never use `git add -A`; commit explicit file paths per task.
- Gate command after every backend task: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`.
- Gate command after every frontend task: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs` (plus `check_m1b_onboarding.mjs` from Task 6 onward).

## Review Focus (Repo-Verified Gotchas)

1. **Monkeypatch safety on `planner.build_backend_from_env` and `jobs.list_jobs`**: `routes_chat.py` uses `ctx.chat_backend` only when `ctx.chat_backend_explicit=True`; otherwise calls `planner.build_backend_for_workspace(ctx.root)`, which falls back to `build_backend_from_env()`. `doctor._running_jobs` checks `jobs.list_jobs is _DEFAULT_LIST_JOBS` before calling `jobs.active_jobs(root)`. → Pinned in **Tasks 1 & 2**.
2. **Do NOT call `doctor.register_remote_checker(...)` in `api/app.py:create_app()`**: global mutation breaks `tests/test_doctor.py:62,85` (`register_remote_checker(None)`). Pass `remote_check_fn=remote.doctor_remote_checker` explicitly in `routes_doctor.py`. → Pinned in **Task 2**.
3. **External `cache_root` vs `doctor.plan_fixes` workspace boundary**: `doctor.py:321,383` enforce `resolved.is_relative_to(root_resolved)`; when `effective_cache_root(root)` is outside the workspace, `_check_model_cache` must report writability with `auto_fixable=False`. → Pinned in **Tasks 1 & 2**.
4. **`distill.py:_judge_trace` currently reuses teacher `api_key_env`** (`distill.py:1144-1145`): separate `eval_judge` auth headers so the teacher key is never sent to the judge endpoint. → Pinned in **Task 1**.
5. **Existing param-count limits checked directly in repo**:
   - `doctor.apply_fixes` (`doctor.py:423`): currently 5 params, only 4 callers (`cli/main.py:2150`, `tests/test_doctor.py:113,128,147`) → refactor to `FixOptions` (3 params).
   - `runner._stream_to_log` (`runner.py:1107`): currently 7 params → refactor to `StreamOptions` (5 params).
   - `api/app.py:create_app` (`app.py:238`): currently 4 params → add `chat_backend=None` (5 params).
   - `importer.run_import` (`importer.py:882`): currently 4 params → add `origin: str | None = None` (5 params).
   - `workspace.new_project` (`workspace.py:234`) & `_build_project` (`workspace.py:178`): currently 7 params, only 3 callers pass kwargs (`routes_projects.py:221`, `agent/tools.py:816`, `tests/test_workspace.py:276`) → refactor to `NewProjectOptions` (5 params).
6. **`agent/proposals.py:57` docstring mismatch**: docstring reads `agent/<project>/proposals/`, whereas code (`proposals.py:58`, `apply.py:95`, `code_proposals.py:196`) writes `agent/proposals/<slug>/`. Lifecycle trash moves `agent/proposals/<slug>/`. → Pinned in **Task 3**.
7. **`api/common.py:project_summary` key assertion**: `tests/test_api.py:43` asserts exact key set `{"name", "valid", "version", "goal", "error_count"}` — add `"display_name"` in the same commit as `project_summary()`. → Pinned in **Task 3**.
8. **`POST /api/projects` idempotency scope when slug is auto-derived**: do NOT bind scope to collision-suffixed slug; use a stable scope so replaying returns the original project instead of creating `-2`. → Pinned in **Task 3**.
9. **`web/scripts/check_m1a_fixes.mjs` exact slice markers**: preserve verbatim function names, block order, class names, and literals in `RecommendCard.tsx`, `PlaygroundPanel.tsx`, `EditConfirmCard.tsx`, `NewProjectModal.tsx`, and `ChatView.tsx`. → Pinned in **Tasks 5 & 6**.
10. **`AGENTS.md` 100-byte headroom**: currently 386 lines / 32,668 bytes (`wc -lc AGENTS.md`); keep `< 32,768` bytes after Task 7 edits. → Pinned in **Task 7**.

---

### Task 1: Settings Center, `0600` Secret Store, Redaction & Runtime Wiring (`REQ-ONB-003`)

**Files:**
- Create: `src/ftflow/core/settings.py`
- Create: `src/ftflow/api/routes_settings.py`
- Modify: `src/ftflow/api/common.py:153-192` (`AppContext.chat_backend_explicit`, `scrub`, `scrub_obj`)
- Modify: `src/ftflow/api/app.py:238-315` (`create_app` optional 5th param `chat_backend`, mount `routes_settings`)
- Modify: `src/ftflow/api/routes_chat.py:195-210,280-292` (per-turn `_resolve_chat_backend(ctx)`)
- Modify: `src/ftflow/api/routes_projects.py:151-155` (`GET /api/health` add `"auth_required": ctx.guarded`)
- Modify: `src/ftflow/agent/planner.py:783-868,955-984` (Anthropic `/v1/messages`, `build_backend_for_workspace(root)`, secret getter without `os.environ`)
- Modify: `src/ftflow/cli/main.py:2381,2777` (`_cmd_pull` cache root, `_chat_runtime` shared backend)
- Modify: `src/ftflow/runtime/distill.py:333-400,894-920,1127-1150,1695-1718` (teacher & judge fallback + separate judge auth headers; `EXECUTABLE_ENV_WHITELIST` untouched)
- Modify: `src/ftflow/adapters/container.py:187-233` (`ContainerTrainOptions.forward_env` & `extra_env`, name-only `-e <VAR>`)
- Modify: `src/ftflow/core/models.py:69-74` (`platform_cache` uses `settings.effective_cache_root`)
- Modify: `src/ftflow/core/runner.py:237-246,446,732,908-932,1107-1180,1235-1244,1400-1415` (`StreamOptions`, child `env`, secret scrubbing in log & `error.json`, `forward_env` names only)
- Modify: `src/ftflow/supervisor/worker.py:149-164,596-635` (read workspace secrets inside worker child `env`, scrub log & error lines)
- Test: `tests/test_settings.py` (new), `tests/test_api.py` (`auth_required` check), `tests/test_chat_backends.py` (Anthropic + hot-reload), `tests/test_distill.py` (workspace fallback + judge key isolation + whitelist check)

**Interfaces & Signatures (`<= 5` params):**
- `core/settings.py`:
  - `load_settings(root: Path) -> WorkspaceSettings`
  - `load_secrets(root: Path) -> WorkspaceSecrets`
  - `public_settings_view(root: Path) -> dict[str, Any]` (never emits raw secrets; `has_*` + masked preview + `effective_cache_root` + `secrets_mode_warning`)
  - `update_settings(root: Path, patch: SettingsPatch) -> dict[str, Any]` (atomic `mkstemp` + `fsync` + `chmod(0o600)` + `os.replace` for `secrets.json`)
  - `effective_cache_root(root: Path) -> Path`
  - `hub_env_values(root: Path) -> tuple[dict[str, str], tuple[str, ...]]` (returns `(secret_env_map, non_secret_pairs)` — secret names go to `ContainerTrainOptions.forward_env`, values only to subprocess `env`)
  - `scrub_secrets(text: str, extra_values: Iterable[str] = ()) -> str` (strips exact values >= 4 chars + regex `Bearer\s+\S+`, `sk-[A-Za-z0-9_-]{8,}`, `hf_[A-Za-z0-9]{8,}`)
  - `probe_endpoint(req: EndpointProbe) -> dict[str, Any]` (scrubs error details before return)
- `api/routes_settings.py`:
  - `GET /api/settings` → `200` masked view (relative paths scrubbed via `scrub_obj`)
  - `PUT /api/settings` (`Idempotency-Key`, body: `SettingsUpdateRequest` with optional `chat_llm`, `distill_teacher`, `eval_judge`, `hub`, `cache_root`, `clear_*` flags) → `200` masked view; omitted/`null` unchanged, `""`/clear flag clears, non-empty updates; invalid URL/control chars → `422`
  - `POST /api/settings/test` (`Idempotency-Key`, body: `{slot: "chat_llm"|"distill_teacher"|"eval_judge", overrides?: ...}`) → `200 {ok, latency_ms, detail}` (errors scrubbed, never echoes key)
- `GET /api/health` adds `"auth_required": bool` (`ctx.guarded`).
- `planner.build_backend_for_workspace(root: Path) -> ChatBackend`
- `adapters/container.py:ContainerTrainOptions(model_source="", cache_dir=None, name=None, forward_env=(), extra_env=())`
- `core/runner.py:StreamOptions(fds=(), append=False, header="", env=None, secrets=())` → `_stream_to_log(argv, cwd, kind, log_path, *, options=None)`

**Test Cases:**
- [ ] `test_secrets_file_atomic_0600_and_never_echoed`: save keys, check `stat.S_IMODE == 0o600`, assert `GET /api/settings` returns `has_*=True` & masked preview only, no raw secret substring.
- [ ] `test_put_settings_tri_state_semantics`: omitted/`None` leaves existing key intact, `""` and `clear_*=True` clear key, non-empty updates; bad URL/newline returns `422`.
- [ ] `test_chat_hot_reload_and_monkeypatch_compat`: save OpenAI/Anthropic `chat_llm` settings without restarting `TestClient(create_app(ws))`, assert next conversation turn switches backend; verify `chat_backend` explicit param overrides settings; verify empty settings calls monkeypatched `planner.build_backend_from_env`.
- [ ] `test_anthropic_messages_payload_and_response`: mock `httpx.post`, verify `/v1/messages`, `x-api-key`, `anthropic-version: 2023-06-01`, top-level `system`, and `content[0].text` parsing.
- [ ] `test_container_argv_forwards_secret_names_only`: set `hf_token` & `modelscope_token`, assert `argv`/`cmd.json`/`jobs.db` contain `-e HF_TOKEN` and `-e MODELSCOPE_API_TOKEN` WITHOUT raw token values, while subprocess `env` receives them.
- [ ] `test_stream_error_and_settings_test_scrub_secrets`: inject secret + `Bearer sk-test123456789` + `hf_abcdef123456` into subprocess output & probe failure, assert scrubbed in log, `error.json`, and HTTP response.
- [ ] `test_distill_teacher_and_judge_workspace_fallback_isolated`: unset env vars, configure distinct teacher & judge keys in settings, assert teacher uses teacher key, judge uses judge key (not teacher key!), and `EXECUTABLE_ENV_WHITELIST` contains zero secret/token vars.
- [ ] `test_health_reports_auth_required`: unguarded → `False`, guarded with token → `True`.
- [ ] `test_effective_cache_root_used_by_models_and_pull`: override `cache_root`, assert `models.platform_cache` and CLI pull target resolve to custom root.

**Verification & Commit:**
- Run: `uv run pytest tests/test_settings.py tests/test_api.py tests/test_chat_backends.py tests/test_distill.py tests/test_train_prepare.py tests/test_container.py tests/test_pull.py -v`
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(settings): 新增工作区设置中心、0600 机密库、全链路脱敏与运行时接线`

---

### Task 2: Web Environment Doctor API & R1/R4/R7 Hardening (`REQ-ONB-004`)

**Files:**
- Modify: `src/ftflow/core/jobs.py` (add `active_jobs(root: Path) -> list[Job]`, zero side-effect when DB absent)
- Modify: `src/ftflow/deploy/remote.py` (move `_doctor_remote_checker` here as `doctor_remote_checker(root: Path, alias: str) -> list[doctor.DoctorCheck]`)
- Modify: `src/ftflow/core/doctor.py:34,46,237-277,369-465` (add `FixOptions`, use `jobs.active_jobs` when `list_jobs` unpatched, use `settings.effective_cache_root(root)` with `auto_fixable=False` when outside workspace, shrink `apply_fixes` to 3 params, honor `options.approved_by` and `options.remote_check_fn`)
- Modify: `src/ftflow/cli/main.py:1993-2107,2150,3061` (remove local `_doctor_remote_checker`, register `remote.doctor_remote_checker`, pass `doctor.FixOptions(...)`)
- Create: `src/ftflow/api/routes_doctor.py`
- Modify: `src/ftflow/api/app.py` (mount `routes_doctor`; do **NOT** call `doctor.register_remote_checker(...)`)
- Test: `tests/test_doctor.py` (update 3 `apply_fixes` calls to `FixOptions`, add >200-row active job guard test & external `cache_root` non-autofixable test), `tests/test_api_doctor.py` (new)

**Interfaces & Signatures (`<= 5` params):**
- `jobs.active_jobs(root: Path) -> list[Job]` (`WHERE status IN ('running', 'lost')`)
- `remote.doctor_remote_checker(root: Path, alias: str) -> list[doctor.DoctorCheck]`
- `doctor.FixOptions(yes: bool = False, actor: str = "human", approved_by: str | None = None, target: str = "", remote_check_fn: RemoteChecker | None = None)`
- `doctor.apply_fixes(root: Path, checks: list[DoctorCheck], *, options: FixOptions | None = None) -> dict[str, Any]`
- `api/routes_doctor.py`:
  - `GET /api/doctor?target=<alias>`: regex-validate `target` (`^[A-Za-z0-9._-]{1,64}$` if provided, else `422`); call `doctor.run_checks(root, target=target, remote_check_fn=remote.doctor_remote_checker)`; return `{ok, target, checks, plan}` with `scrub_obj(root, ...)` applied.
  - `POST /api/doctor/fix`: require `Idempotency-Key`; body `{confirm: bool = False, target?: str = ""}`; call `apply_fixes(..., options=FixOptions(yes=payload.confirm, actor="web", approved_by="web:confirmed", target=target, remote_check_fn=remote.doctor_remote_checker))`. Exit 17 → HTTP `409`; Exit 6 → HTTP `409` (`urn:ftflow:error:approval-required`); `200` returns `{ok, applied, audit_ref, before, after}` scrubbed relative to `root`.

**Test Cases:**
- [ ] `test_active_jobs_catches_running_beyond_200_limit`: create 1 `running` job, then 205 `succeeded` jobs, assert `doctor.apply_fixes(..., options=FixOptions(yes=True))` still raises `EXIT_CONCURRENT` (17).
- [ ] `test_external_cache_root_not_autofixable`: set `cache_root` outside workspace, verify `_check_model_cache` checks external path and sets `auto_fixable=False` without creating dirs.
- [ ] `test_api_doctor_readonly_and_scrubbed`: verify zero filesystem side-effects, no workspace abs path in response, invalid `target` regex returns `422`, global `doctor._REMOTE_CHECKER` stays `None` after `create_app()`.
- [ ] `test_api_doctor_fix_guards_and_audit`: missing `confirm` → `409` (code 6); running/lost job → `409` (code 17); `confirm=True` repairs missing `cache/` & `agent/audit/`, writes `agent/audit/doctor.jsonl` with `approved_by == "web:confirmed"`, idempotent replay works.

**Verification & Commit:**
- Run: `uv run pytest tests/test_doctor.py tests/test_api_doctor.py tests/test_cli_m12.py -v`
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(doctor): 新增 Web 环境体检 API 并加固 200 行上限与 R1/R4/R7 守卫`

---

### Task 3: Spec `display_name`, DB Archive Migrations, Project Lifecycle & Tutorial Sample (`REQ-ONB-005`, `REQ-ONB-001`)

**Files:**
- Modify: `src/ftflow/core/spec.py:32-36,363-390` (`Metadata.display_name`, semantic non-blank/no-ctrl-char check)
- Regenerate: `tests/golden/project_schema.json`
- Modify: `src/ftflow/core/overview.py:26-42` (add `display_name` to `_spec_summary`)
- Modify: `src/ftflow/core/workspace.py:178-267` (add `NewProjectOptions`, shrink `new_project` & `_build_project` to 5 params; update callers in `src/ftflow/api/routes_projects.py:221`, `src/ftflow/agent/tools.py:816`, `tests/test_workspace.py:276`)
- Modify: `src/ftflow/core/jobs.py:41-58,100-110,173-201,349-405` (add `archived_at`, `trash_id` migration + `active_project_jobs` + archive/restore/purge/idempotency-clean helpers + `AND archived_at IS NULL` filters)
- Modify: `src/ftflow/core/chat.py:343-357,417-435,518-542,611-643,1203-1210` (add `archived_at`, `trash_id` via new `_ensure_columns` + `idx_conversations_project`, filter `AND archived_at IS NULL`, keep enums & `_conversation_summary()` untouched)
- Modify: `src/ftflow/core/registry.py` (add `remove_record` / `restore_record` for trash sidecar handling)
- Modify: `src/ftflow/core/importer.py:882-960` (add `origin: str | None = None` — 5 params total)
- Create: `src/ftflow/core/assets/tutorial/raw.jsonl` (byte-exact copy of `examples/tutorial/raw.jsonl`, SHA-256 `468a83ea16b7f70970f19fb6bb14eaec8d1c5f48514357700e92b8afc107fe61`)
- Create: `src/ftflow/core/tutorial.py` (`create_tutorial_project(root: Path) -> dict[str, Any]`)
- Create: `src/ftflow/core/lifecycle.py` (slug derivation, rename `display_name`, clone reusing `export.py` exclusions + `git init` + `edits.baseline_init`, disk usage stats, safe `checkpoint-<digits>` cleanup, two-stage trash/restore/purge)
- Create: `src/ftflow/api/routes_lifecycle.py`
- Modify: `src/ftflow/api/common.py:327-331,353-364` (`project_names` skip dot-prefixed dirs, `project_summary` add `display_name`)
- Modify: `src/ftflow/api/routes_projects.py:59-67,187-243` (optional `display_name` + auto-slug with stable idempotency scope)
- Modify: `src/ftflow/api/app.py` (mount `routes_lifecycle`)
- Test: `tests/test_api.py:43` (add `"display_name"`), `tests/test_spec_task_brief.py` (golden auto-verified), `tests/test_lifecycle.py` (new), `tests/test_tutorial.py` (new), `tests/test_api_lifecycle.py` (new)

**Interfaces & Signatures (`<= 5` params):**
- `spec.Metadata.display_name: str | None = Field(default=None, max_length=80)`
- `workspace.NewProjectOptions(brief=None, method=None, auto_method=False, display_name=None)` → `new_project(root, name, goal, model, *, options=None)`
- `importer.run_import(project_dir, source, fmt=None, *, mapping=None, origin=None)`
- `core/lifecycle.py`:
  - `derive_slug(display_name: str, existing: Collection[str]) -> str` (maps Chinese/ASCII to `^[a-z][a-z0-9-]{1,38}$`, collision suffix `-2`, `-3`)
  - `rename_display_name(root: Path, slug: str, display_name: str) -> dict[str, Any]` (acquires `edit:<slug>`, updates `metadata.display_name`, zero template regen)
  - `clone_project(root: Path, source_slug: str, options: CloneOptions) -> dict[str, Any]` (reuses `export.EXCLUDED_DIRS` / `EXCLUDED_PREFIXES` / `EXCLUDED_PATTERNS`, rewrites `name`/`display_name`, `git init`, `edits.baseline_init`)
  - `disk_usage(root: Path, slug: str) -> dict[str, Any]` (total, datasets, artifacts, adapters, checkpoints list with `protected_resumable: bool`)
  - `clean_checkpoints(root: Path, slug: str, *, confirm: bool = False, keep_latest_resumable: bool = True) -> dict[str, Any]` (dual locks, `active_project_jobs`, non-symlink `checkpoint-<digits>` only, audit append)
  - `trash_project(root: Path, slug: str, *, confirm: bool = False) -> dict[str, Any]` (dual locks, `active_project_jobs`, atomic `os.replace` to `state/trash/<trash_id>/{meta.json,project/,sidecars/}`, archive DB rows, audit append)
  - `list_trash(root: Path) -> list[dict[str, Any]]`
  - `restore_project(root: Path, trash_id: str) -> dict[str, Any]` (409 if slug exists, restore project/sidecars/registry/DB rows)
  - `purge_trash(root: Path, trash_id: str, *, confirm: bool = False, keep_idempotency_key: str = "") -> dict[str, Any]` (delete trash dir, set `trash_id=NULL` leaving `archived_at`, clear stale `idempotency` rows except active key, audit append)
- Movable sidecars: `state/recommend/<slug>.json`, `agent/edits/<slug>/`, `agent/proposals/<slug>/`, `agent/snapshots/<slug>/`, `agent/uploads/<slug>/`, `agent/<slug>/plans/`, `registry/projects.yaml` entry.
- Immutable append-only (NEVER move/delete): `agent/audit/<slug>.jsonl`, `agent/edits/<slug>.jsonl`, `state/signals/<job_id>.jsonl`.
- `api/routes_lifecycle.py`:
  - `PATCH /api/projects/{name}` (`Idempotency-Key`, `{display_name}`) → `200`
  - `POST /api/projects/{name}/clone` (`Idempotency-Key`, `{display_name?, name?}`) → `201`
  - `GET /api/projects/{name}/disk` → `200`
  - `POST /api/projects/{name}/checkpoints/clean` (`Idempotency-Key`, `{confirm, keep_latest_resumable?}`) → `200` (409 on code 6/17)
  - `DELETE /api/projects/{name}` (`Idempotency-Key`, `{confirm}` body or `?confirm=true`) → `200` (409 on code 6/17)
  - `GET /api/trash` → `200`
  - `POST /api/trash/{trash_id}/restore` (`Idempotency-Key`) → `200` (409 on slug collision)
  - `DELETE /api/trash/{trash_id}` (`Idempotency-Key`, `{confirm}` or `?confirm=true`) → `200` (409 on code 6)
  - `POST /api/projects/tutorial` (`Idempotency-Key`) → `201`

**Test Cases:**
- [ ] `test_display_name_validation_and_golden_schema`: rejects blank / control-char `display_name` with `/metadata/display_name`; accepts Chinese; `tests/golden/project_schema.json` matches; `paths.template_hash()` unchanged.
- [ ] `test_project_names_skips_dot_dirs`: `.tmp-foo` and `.hidden` excluded from `project_names()`.
- [ ] `test_rename_zero_drift_and_clone_excludes_data_and_runs_baseline_init`: rename causes zero drift; clone excludes `datasets/`, `artifacts/`, `experiments/`, `reports/`, `distill/{cache,traces,reports}`, `.git`, creates new git repo + `agent/edits/<new>/baseline.json`.
- [ ] `test_clean_checkpoints_protects_symlinks_resumable_and_final_adapter`: symlink `checkpoint-999` skipped; latest resumable `failed` checkpoint kept when `keep_latest_resumable=True`; `artifacts/adapters/exp-001/` root & final weights untouched; active job → code 17; `confirm=False` → code 6.
- [ ] `test_trash_restore_purge_and_slug_reuse_isolation`: trash moves project + all 6 sidecars + registry entry into `state/trash/<trash_id>/`, leaves `agent/audit/<slug>.jsonl`, `agent/edits/<slug>.jsonl`, `state/signals/<job_id>.jsonl` untouched; restore brings back DB rows & sidecars; purge sets `trash_id=NULL` with `archived_at` kept and clears stale idempotency rows; recreating same slug shows zero old jobs or conversations.
- [ ] `test_post_projects_auto_slug_idempotent_replay`: replaying `POST /api/projects` with Chinese `display_name` only and same `Idempotency-Key` returns original project (`replayed=True`), does NOT create `-2`.
- [ ] `test_tutorial_asset_byte_equal_and_clean_origin`: `src/ftflow/core/assets/tutorial/raw.jsonl` byte-equals `examples/tutorial/raw.jsonl`; `create_tutorial_project` writes `origin="builtin://tutorial/raw.jsonl"` (no path leak), generates `profile.json`, cleans directory on injected failure.

**Verification & Commit:**
- Run: `uv run pytest tests/test_spec_task_brief.py tests/test_api.py tests/test_api_chat.py tests/test_chat_contract.py tests/test_lifecycle.py tests/test_tutorial.py tests/test_api_lifecycle.py tests/test_workspace.py -v`
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(lifecycle): 支持 display_name、二阶段回收站、同 slug 隔离与内置教程示例`

---

### Task 4: Dual Theme, Local Fonts, Inline SVG Icons, Helpers & API Client (`REQ-ONB-002` frontend foundation)

**Files:**
- Modify: `web/index.html` (remove Google Fonts `<link>` lines 10-15; add tiny inline FOUC-free theme script defaulting to `"light"`, reading `localStorage["ftflow.theme"]`; update `color-scheme` & `theme-color`)
- Modify: `web/src/styles.css` (default `[data-theme="light"]` with WCAG `>= 4.5:1` darkened `--accent`/`--ok`/`--bad`/`--warn`/`--muted`, `[data-theme="dark"]` palette, replace all 9 hardcoded dark `rgba(...)` at lines `403,667,879,1314,1326,1365,1558,1618,1657` with tokens, `.topbar` line 78 `flex-wrap: wrap`, `.layout` line 194 flexible `min-height`, remove stray `.badge.ok` line 331; add styles for HomeView, 5-step stepper, SettingsPanel, DoctorPanel, ProjectManageModal, FriendlyErrorBanner)
- Create: `web/src/components/Icons.tsx` (crisp 24×24 inline SVG icons, zero external deps)
- Create: `web/src/lib/m1b_helpers.ts` (strictly ZERO imports, Node 22 erasable TS only)
- Modify: `web/src/lib/api.ts` (keep `errorText()` verbatim at lines 44-50; add typed clients for settings, doctor, lifecycle, trash, tutorial, and `auth_required` on `HealthResponse`, `display_name` on `ProjectSummary`)

**Interfaces:**
- `web/src/lib/m1b_helpers.ts` exports:
  - `resolveTheme(stored: string | null): "light" | "dark"` (default `"light"`)
  - `nextTheme(current: "light" | "dark"): "light" | "dark"`
  - `maskSecretPreview(raw: string): string`
  - `formatBytes(bytes: number): string`
  - `NATURAL_STEPS`: `["data", "select", "train", "eval", "export"]` with Chinese labels (`准备数据`, `选型配置`, `训练监控`, `评测验证`, `导出使用`)
  - `parseFriendlyError(status: number | null, detail: string, hint: string | null, code: number | null): {title: string; suggestion: string}` (three-part friendly error model)
  - `shouldShowTokenPrompt(authRequired: boolean, lastStatus: number | null): boolean`
- `web/src/lib/api.ts`: `getSettings`, `putSettings`, `testSettings`, `getDoctor`, `fixDoctor`, `renameProject`, `cloneProject`, `getProjectDisk`, `cleanCheckpoints`, `trashProject`, `listTrash`, `restoreTrash`, `purgeTrash`, `createTutorialProject`.

**Verification & Commit:**
- Run: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs`
- Commit: `feat(web): 新增亮暗双主题、离线字体、内联 SVG 图标、纯函数助手与 M1-B API 客户端`

---

### Task 5: Settings Center, Doctor Panel, Project Manager & Chinese `NewProjectModal` (`REQ-ONB-003/004/005` frontend)

**Files:**
- Create: `web/src/components/SettingsPanel.tsx` (`chat_llm`, `distill_teacher`, `eval_judge`, `hub` mirrors & tokens, `cache_root`, masked `type="password"` inputs, `has_*` badges, clear toggle, test-connection button, isolated Control-Plane Token section)
- Create: `web/src/components/DoctorPanel.tsx` (health cards grouped by ok/warn/error, optional target alias selector, R1/R4/R7 confirmation modal before `POST /api/doctor/fix`, readable `409` code 6/17 banners)
- Create: `web/src/components/ProjectManageModal.tsx` (rename `display_name`, clone project config, disk usage breakdown, checkpoint cleanup with `keep_latest_resumable` default checked, two-stage trash move + Trash tab with restore & confirmed purge)
- Modify: `web/src/components/NewProjectModal.tsx` (accept Chinese `display_name` with live hint that slug auto-maps cleanly; preserve `toApiProjectMethod(` and `<option value="auto">` anchors required by `check_m1a_fixes.mjs:191-193`!)

**Verification & Commit:**
- Run: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_m1a_fixes.mjs`
- Commit: `feat(web): 新增设置中心、环境体检面板、项目生命周期管理弹窗与中文新建表单`

---

### Task 6: Dual-Entry HomeView, Natural 5-Step Shell, `App.tsx` Modularization & `check_m1b_onboarding.mjs` (`REQ-ONB-001/002` frontend)

**Files:**
- Create: `web/src/components/HomeView.tsx` (dual-entry cards: 「我有数据，直接微调」 & 「我只有想法，AI 帮我规划和造数据」, plus 「一键试用示例数据」 button calling `createTutorialProject`)
- Create: `web/src/components/TopBar.tsx` (brand, connection dot, health version, theme toggle Light/Dark, Settings & Doctor triggers, Refresh button; NO unconditional plaintext `placeholder="token（可选）"`; shows masked unlock button/prompt only when `shouldShowTokenPrompt(authRequired, lastStatus)`)
- Create: `web/src/components/Sidebar.tsx` (project list preferring `display_name || name`, New button, manage icon trigger, Trash entry)
- Modify: `web/src/components/DataReports.tsx:148` (update step number prose from old step 2 reference to match natural 5-step sequence)
- Modify: `web/src/App.tsx` (compose `TopBar`, `Sidebar`, `HomeView`, `SettingsPanel`, `DoctorPanel`, `ProjectManageModal`, natural 5-step Simple mode `准备数据 → 选型配置 → 训练监控 → 评测验证 → 导出使用`, update step prose at lines `741,783,1726,1740,1751,1789,1831`, three-part friendly error banner with collapsible `errorText()` technical details, Developer mode toggle preserved)
- Create: `web/scripts/check_m1b_onboarding.mjs` (verifies zero-import `m1b_helpers.ts`, all helper behaviors, no Google Fonts in `web/index.html`, no `placeholder="token（可选）"` in `web/src/`, light default theme + FOUC script, no hardcoded dark `rgba(` outside theme blocks, natural 5-step order, zero new npm deps)

**Verification & Commit:**
- Run: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs`
- Commit: `feat(web): 新增双起点首页、自然 5 步主线、App.tsx 模块化拆分与 M1-B 自检脚本`

---

### Task 7: `OQ-07` Stale Docs & CLI Help Cleanup

**Files:**
- Modify: `src/ftflow/cli/main.py:113,277,1456` (replace `"M0 骨架"` and `"只读 API"` with accurate current platform/console descriptions)
- Modify: `docs/design/architecture.md` (update status/baseline note to point to `prd-v1.0.md` and ADR-0024/0025)
- Modify: `docs/spec/prd-v0.2.md` (add superseded banner pointing to `prd-v1.0.md`)
- Modify: `AGENTS.md` (§1.1 facts: update test count, baseline date, M1-B settings/doctor/lifecycle notes while **compressing** text to keep `<= 400` lines and `< 32,768` bytes — current headroom is only 100 bytes!)

**Verification & Commit:**
- Run: `wc -lc AGENTS.md` (must assert lines `<= 400` AND bytes `< 32768`!)
- Run: `grep -nE '尽量|适当|合理|优雅|强大|完美|高质量|简洁|完善|丰富' AGENTS.md` (must match only the self-scan line itself!)
- Run: `uv run ftflow --help && uv run ftflow web --help` (no `"M0 骨架"` or `"只读 API"`)
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh && pnpm -C web build`
- Commit: `docs: 清理 M0/只读 API 陈旧文案并同步架构文档与 AGENTS.md 事实表（OQ-07）`
