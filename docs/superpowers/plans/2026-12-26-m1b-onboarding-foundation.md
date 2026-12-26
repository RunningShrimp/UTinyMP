# M1-B Onboarding Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M1-B onboarding foundation (`REQ-ONB-001` through `REQ-ONB-005` and `OQ-07`): workspace settings center with `0600` secret storage & zero-leakage runtime wiring, Web environment doctor API with R1/R4/R7 guards, Spec `display_name` + two-stage trash project lifecycle + slug-reuse isolation, bundled one-click tutorial sample, light-default dual-theme offline frontend with modular `App.tsx` & natural 5-step flow, and stale docs/CLI help cleanup.

**Architecture:** Preserve `AGENTS.md §3.1` plane boundaries (`web → api → core`, `agent/supervisor → core`, `deploy → core`) and zero new dependencies (`pyproject.toml`, `uv.lock`, `web/package.json`, `web/pnpm-lock.yaml` untouched). Make `core/settings.py` a strict leaf module (`core/errors` + `core/paths` only). Split non-secret preferences (`state/settings.json`) from atomic `0600` secrets (`state/secrets.json`), pass secret names only to container argv (`-e HF_TOKEN`), scrub subprocess output line-by-line via `PIPE` in both `runner.py` and `worker.py`, keep `templates/project/*` frozen (`paths.template_hash()` unchanged), use additive nullable SQLite migrations (`archived_at`, `trash_id`) executed **before** indexes referencing them with zero changes to chat enum/summary contracts, and preserve all `web/scripts/check_m1a_fixes.mjs` slice anchors during `App.tsx` modularization.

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

1. **`rename_display_name` vs `spec.patch_spec()` self-deadlock**: `spec.patch_spec()` (`src/ftflow/core/spec.py:403`) already acquires non-reentrant `edit:<name>` flock (`locks.py:40-49`, errno 35 / exit 17 on second fd in same process). `rename_display_name` MUST delegate locking solely to `spec.patch_spec()` — NEVER pre-acquire `edit:<slug>` (contrast `edits.py:694-702` `lock_held` pattern). → Pinned in **Task 3**.
2. **`distill.py:_post_json` judge auth, Anthropic response & error scrubbing**: line 1144-1145 unconditionally injects teacher `api_key_env`; lines 1155, 1161, 1185 return raw error text. Guard with `use_teacher_auth: bool = True` + case-insensitive header check (`authorization`, `x-api-key`), extend `VerifyConfig` for judge `provider`/auth, reuse `_anthropic_payload`/`_anthropic_response` (`distill.py:1224-1255`) for Anthropic judge, and scrub error text with `scrub_secrets`. → Pinned in **Task 1**.
3. **`supervisor/worker.py:_run_child` direct fd write bypasses scrubbing**: switching `worker.py:149-163` from `subprocess.run(..., stdout=log)` to `subprocess.Popen(..., stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", pass_fds=_lock_fds(), env=merged_env)` scrubs every line before writing `log` (keeping `_write_diagnosis` at 6 params untouched!). Also scrub `job.command` (`597`), `FtwError` (`609`), and `traceback` (`612`). → Pinned in **Task 1**.
4. **`core/settings.py` must be a leaf module**: import ONLY stdlib, Pydantic, `core/errors.py`, and `core/paths.py` so `models.py`, `doctor.py`, `runner.py`, `distill.py`, and `planner.py` can all import it without circular dependencies. → Pinned in **Task 1**.
5. **Monkeypatch safety on `planner.build_backend_from_env` and `jobs.list_jobs`**: `routes_chat.py` uses `ctx.chat_backend` only when `ctx.chat_backend_explicit=True`; otherwise calls `planner.build_backend_for_workspace(ctx.root)`, which falls back to `build_backend_from_env()`. `doctor._running_jobs` checks `jobs.list_jobs is _DEFAULT_LIST_JOBS` before calling `jobs.active_jobs(root)`, keeping `doctor.JOBS_SCAN_LIMIT = 200` for the monkeypatched fallback. → Pinned in **Tasks 1 & 2**.
6. **Do NOT call `doctor.register_remote_checker(...)` in `api/app.py:create_app()`**: global mutation breaks `tests/test_doctor.py:62,85` (`register_remote_checker(None)`). Pass `remote_check_fn=remote.doctor_remote_checker` explicitly in `routes_doctor.py`, and forward `remote_check_fn=opts.remote_check_fn` into `after = run_checks(...)` at `doctor.py:457`. → Pinned in **Task 2**.
7. **In-workspace vs external `cache_root` boundary**: `doctor.py:321,383` enforce `resolved.is_relative_to(root_resolved)`. In-workspace custom `cache_root` is included in `plan_fixes` & `_check_model_cache`; external `cache_root` is checked read-only with `auto_fixable=False`. `settings.effective_cache_root(empty)` has zero filesystem side-effects. → Pinned in **Tasks 1 & 2**.
8. **`runner.py` merging, pre-tail scrubbing & non-workspace `write_error_report`**: `StreamOptions.env` merges onto `os.environ.copy()` (never drops `PATH`); scrub `header`, `OSError` `message`, and each `line` BEFORE both `log_file.write(...)` and `_append_tail(...)`; pass `StreamOptions` in `resume_job` (`runner.py:1401`) too; guard `workspace_root(project_dir)` in `write_error_report` (`runner.py:908`) for non-workspace dirs (`tests/test_diagnose.py:171,205`; callers `deploy/dispatch.py:202,400`, `core/sweep.py:259`). → Pinned in **Task 1**.
9. **`chat.py` migration order & `get_conversation` filtering**: execute `_ensure_columns(connection)` **before** creating `idx_conversations_project` or any index referencing `archived_at`; `chat.get_conversation(root, cid)` filters `AND archived_at IS NULL` while `jobs.get_job` stays unfiltered. → Pinned in **Task 3**.
10. **Exact `idempotency` matching in `clear_project_idempotency`**: no `project` column exists — never use naive `LIKE '%:{slug}%'` (hits `demo-2`). Match exact `slug`, `:{slug}:`, or `:{slug}` suffix, `scope = 'project:create:auto' AND job_id = ?`, and `stop:{job_id}` / `heal:{job_id}` for archived `jobs.id` rows matching `trash_id`, excluding the active request's `(scope, key)`. → Pinned in **Task 3**.
11. **Existing param-count limits checked directly in repo**:
    - `doctor.apply_fixes` (`doctor.py:423`): 5 params, 4 callers (`cli/main.py:2150`, `tests/test_doctor.py:113,128,147`) → `FixOptions` (3 params).
    - `runner._stream_to_log` (`runner.py:1107`): 7 params → `StreamOptions` (5 params).
    - `api/app.py:create_app` (`app.py:238`): 4 params → add `chat_backend=None` (5 params).
    - `importer.run_import` (`importer.py:882`): 4 params → add `origin: str | None = None` (5 params); `_duplicate_report` (`importer.py:835`) also takes `origin=None` (3 params).
    - `workspace.new_project` (`workspace.py:234`) & `_build_project` (`workspace.py:178`): 7 params, 3 kwarg callers (`routes_projects.py:221`, `agent/tools.py:816`, `tests/test_workspace.py:276`) → `NewProjectOptions` (5 params).
    - `planner.LlmChatBackend.__init__` (`planner.py:822`, 8 params) & `_http_complete` (`planner.py:783`, 5 params) → `LlmEndpoint` + `LlmBackendConfig` dataclasses (`<= 5` params).
    - `models.pull` (`models.py:112`): 3 params → add `*, root: Path | None = None` (4 params).
12. **`agent/proposals.py:57` docstring mismatch**: docstring reads `agent/<project>/proposals/`, whereas code (`proposals.py:58`, `apply.py:95`, `code_proposals.py:196`) writes `agent/proposals/<slug>/`. Lifecycle trash moves `agent/proposals/<slug>/`. → Pinned in **Task 3**.
13. **`api/common.py:project_summary` key assertion & `POST /api/projects` pure-Chinese slug**: `tests/test_api.py:43` asserts exact keys `{"name", "valid", "version", "goal", "error_count"}` — add `"display_name"` in the same commit; `CreateProjectRequest.name: str | None = None` (require `name` or `display_name`), deterministic `proj-<sha256[:8]>` fallback when `display_name` has no ASCII chars, `"cli"` uses resolved slug, stable scope `"project:create:auto"` when auto-derived. → Pinned in **Task 3**.
14. **`web/scripts/check_m1a_fixes.mjs` exact slice markers**: preserve verbatim function names, block order, class names, and literals in `RecommendCard.tsx`, `PlaygroundPanel.tsx`, `EditConfirmCard.tsx`, `NewProjectModal.tsx`, and `ChatView.tsx`. → Pinned in **Tasks 5 & 6**.
15. **`styles.css` `:root`, tint vs dark `rgba(` & `AGENTS.md` 100-byte headroom**: flip `:root` `color-scheme` to `light`; `check_m1b_onboarding.mjs` strips comments & excludes `:root`/`[data-theme="light"]`/`[data-theme="dark"]` blocks and walks `web/src/` recursively; Task 7 tightens verbose `AGENTS.md §1.1` notes (line 63 remote-dispatch parentheticals/commit SHAs, lines 52 & 64) to stay `<= 400` lines and `< 32,768` bytes. → Pinned in **Tasks 4, 6 & 7**.

---

### Task 1: Settings Center, `0600` Secret Store, Redaction & Runtime Wiring (`REQ-ONB-003`)

**Files:**
- Create: `src/ftflow/core/settings.py` (strict leaf module: imports ONLY stdlib, Pydantic, `core/errors.py`, `core/paths.py`)
- Create: `src/ftflow/api/routes_settings.py`
- Modify: `src/ftflow/api/common.py:153-192` (`AppContext.chat_backend_explicit`, `scrub`, `scrub_obj`)
- Modify: `src/ftflow/api/app.py:238-315` (`create_app` optional 5th param `chat_backend`, mount `routes_settings`)
- Modify: `src/ftflow/api/routes_chat.py:195-210,280-292` (per-turn `_resolve_chat_backend(ctx)`)
- Modify: `src/ftflow/api/routes_projects.py:151-155` (`GET /api/health` add `"auth_required": ctx.guarded`)
- Modify: `src/ftflow/agent/planner.py:783-868,955-984` (`LlmEndpoint`, `LlmBackendConfig`, `LlmChatBackend.from_config`, Anthropic `/v1/messages`, `build_backend_for_workspace(root)`, closure `secret_getter` without `os.environ`)
- Modify: `src/ftflow/cli/main.py:2381,2777` (`_cmd_pull` passes `root=_project_root()` and uses `effective_cache_root`, `_chat_runtime` uses `build_backend_for_workspace`)
- Modify: `src/ftflow/runtime/distill.py:192-203,333-400,894-920,1127-1190,1216-1255,1695-1718` (`VerifyConfig` judge provider/auth fields, `_post_json(..., use_teacher_auth=True)` + case-insensitive `authorization`/`x-api-key` guard, scrub errors at lines `1155,1161,1185`, judge OpenAI + Anthropic `_anthropic_payload`/`_anthropic_response`; `EXECUTABLE_ENV_WHITELIST` untouched)
- Modify: `src/ftflow/adapters/container.py:187-233` (`ContainerTrainOptions.forward_env` & `extra_env`, name-only `-e <VAR>`)
- Modify: `src/ftflow/core/models.py:69-74,112-147` (`platform_cache` uses `settings.effective_cache_root`; `pull(..., *, root=None)` merges `settings.hub_env_values(root)` into `os.environ.copy()` and scrubs `stderr`/`stdout` at line 142)
- Modify: `src/ftflow/core/runner.py:237-246,446,732,908-932,1107-1180,1235-1244,1400-1415` (`StreamOptions`, merge `env` onto `os.environ.copy()`, scrub `header`/`OSError`/each `line` BEFORE both `log_file.write` and `_append_tail`, pass `StreamOptions` in `resume_job` line 1401, guard `workspace_root(project_dir)` in `write_error_report` line 908, `forward_env` names only)
- Modify: `src/ftflow/supervisor/worker.py:149-164,596-635` (`_run_child` uses `subprocess.Popen(..., stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", pass_fds=_lock_fds(), env=merged_env)` scrubbing every line; keep `_write_diagnosis` line 166 untouched; scrub `job.command` line 597, `FtwError` line 609, `traceback` line 612)
- Test: `tests/test_settings.py` (new), `tests/test_api.py` (`auth_required`), `tests/test_chat_backends.py` (Anthropic + hot-reload), `tests/test_distill.py` (workspace fallback + judge isolation/Anthropic + error scrub + whitelist), `tests/test_diagnose.py` (non-workspace `write_error_report`)

**Interfaces & Signatures (`<= 5` params):**
- `core/settings.py`:
  - `load_settings(root: Path) -> WorkspaceSettings`
  - `load_secrets(root: Path) -> WorkspaceSecrets`
  - `public_settings_view(root: Path) -> dict[str, Any]` (never emits raw secrets; `has_*` + masked preview + `effective_cache_root` + `secrets_mode_warning`)
  - `update_settings(root: Path, patch: SettingsPatch) -> dict[str, Any]` (atomic `mkstemp` + `fsync` + `chmod(0o600)` + `os.replace` for `secrets.json`)
  - `effective_cache_root(root: Path) -> Path` (zero filesystem side-effects)
  - `hub_env_values(root: Path) -> tuple[dict[str, str], tuple[tuple[str, str], ...]]` (`(secret_env_map, non_secret_pairs)` — secret names go to `ContainerTrainOptions.forward_env`, values only to subprocess `env`)
  - `scrub_secrets(text: str, extra_values: Iterable[str] = ()) -> str` (strips exact values >= 4 chars + regex `Bearer\s+\S+`, `sk-[A-Za-z0-9_-]{8,}`, `hf_[A-Za-z0-9]{8,}`)
  - `probe_endpoint(req: EndpointProbe) -> dict[str, Any]` (scrubs error details before return)
- `agent/planner.py`:
  - `LlmEndpoint(provider: str, model: str, base_url: str | None = None, api_key_env: str | None = None, secret_getter: Callable[[], str] | None = None)`
  - `LlmBackendConfig(endpoint: LlmEndpoint, timeout_s: int = LLM_TIMEOUT_S, fallback: ChatBackend | None = None, caller: Callable[[str], str] | None = None)`
  - `_http_complete(endpoint: LlmEndpoint, prompt: str, timeout_s: int = LLM_TIMEOUT_S) -> str` (OpenAI `/chat/completions` & Anthropic `/v1/messages`)
  - `LlmChatBackend.from_config(cfg: LlmBackendConfig) -> LlmChatBackend`
  - `build_backend_for_workspace(root: Path) -> ChatBackend`
- `core/models.py`: `pull(model_id: str, source: str, cache_root: Path, *, root: Path | None = None) -> dict[str, Any]`
- `runtime/distill.py`: `_post_json(ctx, payload, url=None, headers_extra=None, *, use_teacher_auth: bool = True) -> HttpOutcome` (5 params; checks `authorization`/`x-api-key` case-insensitively)
- `adapters/container.py`: `ContainerTrainOptions(model_source="", cache_dir=None, name=None, forward_env=(), extra_env=())`
- `core/runner.py`: `StreamOptions(fds=(), append=False, header="", env=None, secrets=())` → `_stream_to_log(argv, cwd, kind, log_path, *, options=None)`
- `api/routes_settings.py`:
  - `GET /api/settings` → `200` masked view (`scrub_obj`)
  - `PUT /api/settings` (`Idempotency-Key`, body: `SettingsUpdateRequest` with optional `chat_llm`, `distill_teacher`, `eval_judge`, `hub`, `cache_root`, `clear_*` flags) → `200` masked view; omitted/`null` unchanged, `""`/clear flag clears, non-empty updates; invalid URL/control chars → `422`
  - `POST /api/settings/test` (`Idempotency-Key`, body: `{slot: "chat_llm"|"distill_teacher"|"eval_judge", overrides?: ...}`) → `200 {ok, latency_ms, detail}` (errors scrubbed)
- `GET /api/health` adds `"auth_required": bool` (`ctx.guarded`).

**Test Cases:**
- [ ] `test_secrets_file_atomic_0600_and_never_echoed`: save keys, check `stat.S_IMODE == 0o600`, assert `GET /api/settings` returns `has_*=True` & masked preview only.
- [ ] `test_put_settings_tri_state_semantics`: omitted/`None` unchanged, `""` and `clear_*=True` clear, non-empty updates; bad URL/newline → `422`.
- [ ] `test_chat_hot_reload_and_monkeypatch_compat`: save OpenAI/Anthropic `chat_llm` without restarting app, verify next turn switches backend; explicit `chat_backend` overrides; empty settings hits monkeypatched `planner.build_backend_from_env`.
- [ ] `test_anthropic_messages_payload_and_response`: mock `httpx.post`, verify `/v1/messages`, `x-api-key`, `anthropic-version: 2023-06-01`, top-level `system`, `content[0].text`.
- [ ] `test_container_argv_forwards_secret_names_only`: assert `argv`/`cmd.json`/`jobs.db` contain `-e HF_TOKEN` and `-e MODELSCOPE_API_TOKEN` WITHOUT raw values; child `env` merges onto `os.environ.copy()` (keeps `PATH`!).
- [ ] `test_stream_worker_pull_and_error_json_scrub_secrets`: inject secret + `Bearer sk-test123456789` + `hf_abcdef123456` into `header`, `OSError`, child stdout, `resume_job`, `worker._run_child`, `worker` `job.command`/`FtwError`/`traceback`, `models.pull` stderr, and `POST /api/settings/test`; assert zero raw leaks in logs, `error.json`, or hints.
- [ ] `test_write_error_report_works_outside_workspace`: non-workspace `project_dir` still writes scrubbed `error.json` (preserves `tests/test_diagnose.py:171,205`).
- [ ] `test_distill_teacher_and_judge_isolated_and_scrubbed`: teacher uses teacher key; OpenAI & Anthropic judges use judge key/protocol (case-insensitive header guard prevents teacher key leak even for unauthenticated local judge); lines `1155,1161,1185` errors scrubbed; `EXECUTABLE_ENV_WHITELIST` unchanged.
- [ ] `test_health_reports_auth_required` & `test_effective_cache_root_used_by_models_and_pull` (including zero side-effects when `root` uninitialized).

**Verification & Commit:**
- Run: `uv run pytest tests/test_settings.py tests/test_api.py tests/test_chat_backends.py tests/test_distill.py tests/test_train_prepare.py tests/test_container.py tests/test_pull.py tests/test_diagnose.py -v`
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(settings): 新增工作区设置中心、0600 机密库、全链路脱敏与运行时接线`

---

### Task 2: Web Environment Doctor API & R1/R4/R7 Hardening (`REQ-ONB-004`)

**Files:**
- Modify: `src/ftflow/core/jobs.py` (add `active_jobs(root: Path) -> list[Job]`, zero side-effect when DB absent)
- Modify: `src/ftflow/deploy/remote.py` (move `_doctor_remote_checker` here as `doctor_remote_checker(root: Path, alias: str) -> list[doctor.DoctorCheck]`; note pre-existing `from ftflow.agent.service import build_hash` at line 28 stays untouched)
- Modify: `src/ftflow/core/doctor.py:34,46,237-277,315-367,369-465` (add `FixOptions`, keep `JOBS_SCAN_LIMIT = 200` for monkeypatched `list_jobs` fallback, use `jobs.active_jobs` when unpatched, use `settings.effective_cache_root(root)` — in-workspace custom cache included in `plan_fixes` & `_check_model_cache`, external cache read-only with `auto_fixable=False`, shrink `apply_fixes` to 3 params, honor `options.approved_by`, forward `remote_check_fn=opts.remote_check_fn` into `after = run_checks(...)` at line 457)
- Modify: `src/ftflow/cli/main.py:1993-2107,2150,3061` (remove local `_doctor_remote_checker`, register `remote.doctor_remote_checker`, pass `doctor.FixOptions(...)`)
- Create: `src/ftflow/api/routes_doctor.py`
- Modify: `src/ftflow/api/app.py` (mount `routes_doctor`; do **NOT** call `doctor.register_remote_checker(...)`)
- Test: `tests/test_doctor.py` (update 3 `apply_fixes` calls to `FixOptions`, add >200-row active job guard, in-workspace & external `cache_root` tests, `remote_check_fn` forwarded to `after`), `tests/test_api_doctor.py` (new)

**Interfaces & Signatures (`<= 5` params):**
- `jobs.active_jobs(root: Path) -> list[Job]` (`WHERE status IN ('running', 'lost') AND archived_at IS NULL`)
- `remote.doctor_remote_checker(root: Path, alias: str) -> list[doctor.DoctorCheck]`
- `doctor.FixOptions(yes: bool = False, actor: str = "human", approved_by: str | None = None, target: str = "", remote_check_fn: RemoteChecker | None = None)`
- `doctor.apply_fixes(root: Path, checks: list[DoctorCheck], *, options: FixOptions | None = None) -> dict[str, Any]`
- `api/routes_doctor.py`:
  - `GET /api/doctor?target=<alias>`: regex-validate `target` (`^[A-Za-z0-9._-]{1,64}$` if provided, else `422`); call `doctor.run_checks(root, target=target, remote_check_fn=remote.doctor_remote_checker)`; return `{ok, target, checks, plan}` with `scrub_obj(root, ...)`.
  - `POST /api/doctor/fix`: require `Idempotency-Key`; body `{confirm: bool = False, target?: str = ""}`; call `apply_fixes(..., options=FixOptions(yes=payload.confirm, actor="web", approved_by="web:confirmed", target=target, remote_check_fn=remote.doctor_remote_checker))`. Exit 17 → HTTP `409`; Exit 6 → HTTP `409` (`urn:ftflow:error:approval-required`); `200` returns `{ok, applied, audit_ref, before, after}` scrubbed relative to `root`.

**Test Cases:**
- [ ] `test_active_jobs_catches_running_beyond_200_limit`: create 1 `running` job, then 205 `succeeded` jobs, assert `doctor.apply_fixes(..., options=FixOptions(yes=True))` raises `EXIT_CONCURRENT` (17).
- [ ] `test_in_workspace_and_external_cache_root`: in-workspace custom `cache_root` is planned & auto-fixed; external `cache_root` checks writability read-only with `auto_fixable=False` and creates zero dirs.
- [ ] `test_apply_fixes_forwards_remote_check_fn_to_after`: assert `after` invokes `opts.remote_check_fn`.
- [ ] `test_api_doctor_readonly_and_scrubbed`: zero filesystem side-effects, no workspace abs path in response, invalid `target` regex → `422`, global `doctor._REMOTE_CHECKER` stays `None` after `create_app()`.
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
- Modify: `src/ftflow/core/export.py:62` (expose public `is_excluded(rel: Path) -> bool` wrapping `_excluded`)
- Modify: `src/ftflow/core/workspace.py:178-267` (add `NewProjectOptions`, shrink `new_project` & `_build_project` to 5 params; update callers in `src/ftflow/api/routes_projects.py:221`, `src/ftflow/agent/tools.py:816`, `tests/test_workspace.py:276`)
- Modify: `src/ftflow/core/jobs.py:41-58,100-110,173-201,349-405` (add `archived_at`, `trash_id` migration **before** indexes + `active_project_jobs` + `archive_project_jobs` / `restore_project_jobs` / `mark_project_jobs_purged` / `clear_project_idempotency` + `AND archived_at IS NULL` filters; keep `jobs.get_job` unfiltered)
- Modify: `src/ftflow/core/chat.py:343-357,417-435,518-542,611-643,1203-1210` (add `archived_at`, `trash_id` via new `_ensure_columns` executed **before** `idx_conversations_project` or any index referencing `archived_at`; filter `AND archived_at IS NULL` in `get_conversation`, `list_conversations`, `_conversation_by_job`; add `archive_project_conversations`, `restore_project_conversations`, `mark_project_conversations_purged`; keep enums & `_conversation_summary()` untouched)
- Modify: `src/ftflow/core/registry.py` (add `remove_record` / `restore_record` for trash sidecar handling)
- Modify: `src/ftflow/core/importer.py:835-845,882-960` (add `origin: str | None = None` to `run_import` — 5 params — and `_duplicate_report` — 3 params)
- Create: `src/ftflow/core/assets/tutorial/raw.jsonl` (byte-exact copy of `examples/tutorial/raw.jsonl`, SHA-256 `468a83ea16b7f70970f19fb6bb14eaec8d1c5f48514357700e92b8afc107fe61`)
- Create: `src/ftflow/core/tutorial.py` (`create_tutorial_project(root: Path) -> dict[str, Any]`; fail-clean removes `projects/<slug>/` AND `agent/edits/<slug>/` guarded inside `root`)
- Create: `src/ftflow/core/lifecycle.py` (slug derivation with `proj-<sha256[:8]>` fallback, rename delegating locking solely to `spec.patch_spec()`, staged clone using `export.is_excluded`, disk usage stats, symlink-rejecting `checkpoint-<digits>` cleanup reusing `runner._latest_checkpoint`, regex-validated `trash_id` two-stage trash/restore/purge with reverse-order rollback)
- Create: `src/ftflow/api/routes_lifecycle.py`
- Modify: `src/ftflow/api/common.py:327-331,353-364` (`project_names` skip dot-prefixed dirs, `project_summary` add `display_name`)
- Modify: `src/ftflow/api/routes_projects.py:59-67,187-243` (`CreateProjectRequest.name: str | None = None`, require `name` or `display_name`, auto-slug with stable scope `"project:create:auto"`, `"cli"` formatted with resolved slug)
- Modify: `src/ftflow/api/app.py` (mount `routes_lifecycle`)
- Test: `tests/test_api.py:43` (add `"display_name"`), `tests/test_spec_task_brief.py` (golden auto-verified), `tests/test_lifecycle.py` (new), `tests/test_tutorial.py` (new), `tests/test_api_lifecycle.py` (new)

**Interfaces & Signatures (`<= 5` params):**
- `spec.Metadata.display_name: str | None = Field(default=None, max_length=80)`
- `export.is_excluded(rel: Path) -> bool`
- `workspace.NewProjectOptions(brief=None, method=None, auto_method=False, display_name=None)` → `new_project(root, name, goal, model, *, options=None)`
- `importer.run_import(project_dir, source, fmt=None, *, mapping=None, origin=None)` & `_duplicate_report(source, known, *, origin=None)`
- `jobs.clear_project_idempotency(root, slug, *, archived_job_ids=(), exclude_key=None) -> int`: exact boundary match (`scope == slug`, `f":{slug}:" in scope`, `scope.endswith(f":{slug}")`), `scope = 'project:create:auto' AND job_id = slug`, and `stop:{job_id}` / `heal:{job_id}` for `archived_job_ids`; never naive `LIKE '%:{slug}%'`; skips `exclude_key` `(scope, key)`.
- `chat`: `archive_project_conversations(root, project, trash_id, archived_at)`, `restore_project_conversations(root, trash_id)`, `mark_project_conversations_purged(root, trash_id)`.
- `core/lifecycle.py` (`TRASH_ID_PATTERN = re.compile(r"^trash-\d{8}-\d{6}-[0-9a-f]{6}$")`; symlink check `not path.is_symlink()` on target & ancestors + `is_relative_to(...)` across ALL ops):
  - `derive_slug(display_name: str, existing: Collection[str]) -> str` (pure-Chinese/non-ASCII fallback `proj-<sha256[:8]>`, collision `-2`/`-3`, matches `^[a-z][a-z0-9-]{1,38}$`)
  - `rename_display_name(root: Path, slug: str, display_name: str) -> dict[str, Any]` (**MUST NOT pre-acquire `edit:<slug>`**; delegates locking solely to `spec.patch_spec()`)
  - `clone_project(root: Path, source_slug: str, options: CloneOptions) -> dict[str, Any]` (reuses `export.is_excluded`, stages into `.tmp-<new>-<pid>`, rewrites `name`/`display_name`, `git init` + commit + `edits.baseline_init`, atomic `os.replace`)
  - `disk_usage(root: Path, slug: str) -> dict[str, Any]`
  - `clean_checkpoints(root: Path, slug: str, *, confirm: bool = False, keep_latest_resumable: bool = True) -> dict[str, Any]` (dual locks, `active_project_jobs`, `re.fullmatch(r"checkpoint-\d+", entry.name)` + `is_dir() and not is_symlink()`, reuses `runner._latest_checkpoint(project_dir, run_dir)` for R8 protection, audit append)
  - `trash_project(root: Path, slug: str, *, confirm: bool = False) -> dict[str, Any]` (dual locks, `active_project_jobs`, `meta.json` → `project/` → `sidecars/` → `registry` → DB archive, reverse-order rollback on partial failure, audit append)
  - `list_trash(root: Path) -> list[dict[str, Any]]`
  - `restore_project(root: Path, trash_id: str) -> dict[str, Any]` (validate `trash_id`, dual locks, assert `not target.exists()`, restore `project/` → `sidecars/` → `registry` → DB unarchive → remove `trash_dir`, reverse-order rollback on partial failure)
  - `purge_trash(root: Path, trash_id: str, *, confirm: bool = False, keep_idempotency_key: tuple[str, str] | None = None) -> dict[str, Any]` (validate `trash_id`, delete trash dir, set `trash_id=NULL` leaving `archived_at`, call `clear_project_idempotency`, audit append)
- Movable sidecars: `state/recommend/<slug>.json`, `agent/edits/<slug>/`, `agent/proposals/<slug>/` (actual code path at `proposals.py:58` & `apply.py:95`; note stale docstring at `proposals.py:57`), `agent/snapshots/<slug>/`, `agent/uploads/<slug>/`, `agent/<slug>/plans/`, `registry/projects.yaml` entry.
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
- [ ] `test_legacy_chat_db_migration_runs_ensure_columns_before_index`: create legacy `chat.db` missing `archived_at`/`trash_id`, open via `chat.get_conversation` / `list_conversations`, verify zero `no such column` error and archived rows return `EXIT_CONVERSATION_NOT_FOUND`.
- [ ] `test_project_names_skips_dot_dirs` & `test_derive_slug_pure_chinese_and_collisions`: pure Chinese gives `proj-<sha256[:8]>`, collisions yield `-2`/`-3`.
- [ ] `test_rename_no_self_deadlock_zero_drift_and_staged_clone`: rename succeeds without deadlock & zero drift; clone reuses `export.is_excluded`, excludes data/weights/`.git`, cleans temp dir on injected failure, runs `git init` + `baseline_init`.
- [ ] `test_clean_checkpoints_protects_symlinks_resumable_and_final_adapter`: symlink `checkpoint-999` & ancestor symlink rejected; latest resumable `failed` checkpoint kept via `runner._latest_checkpoint`; final adapter untouched; active job → 17; `confirm=False` → 6.
- [ ] `test_trash_restore_purge_rollback_and_exact_idempotency_clean`: invalid `trash_id` rejected; partial failure rolls back cleanly; restore requires dual locks + empty slug; purge preserves `agent/audit/<slug>.jsonl`, `agent/edits/<slug>.jsonl`, `state/signals/<job_id>.jsonl`, sets `trash_id=NULL` keeping `archived_at`, clears `demo` idempotency keys without deleting `demo-2` keys, skips active delete/purge key.
- [ ] `test_post_projects_chinese_only_auto_slug_idempotent_replay`: `name=None, display_name="客服机器人"` returns resolved slug in `"cli"` and replays `replayed=True` without creating `-2`.
- [ ] `test_tutorial_asset_byte_equal_duplicate_origin_and_fail_clean`: byte-equal with `examples/tutorial/raw.jsonl`; both fresh and duplicate import return `origin="builtin://tutorial/raw.jsonl"`; injected failure removes both `projects/<slug>/` and `agent/edits/<slug>/`.

**Verification & Commit:**
- Run: `uv run pytest tests/test_spec_task_brief.py tests/test_api.py tests/test_api_chat.py tests/test_chat_contract.py tests/test_lifecycle.py tests/test_tutorial.py tests/test_api_lifecycle.py tests/test_workspace.py tests/test_export.py -v`
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- Commit: `feat(lifecycle): 支持 display_name、二阶段回收站、同 slug 隔离与内置教程示例`

---

### Task 4: Dual Theme, Local Fonts, Inline SVG Icons, Helpers & API Client (`REQ-ONB-002` frontend foundation)

**Files:**
- Modify: `web/index.html` (remove Google Fonts `<link>` lines 10-15; add tiny inline FOUC-free theme script defaulting to `"light"`, reading `localStorage["ftflow.theme"]`; update `color-scheme` to `light` & `theme-color`)
- Modify: `web/src/styles.css` (flip `:root` `color-scheme` to `light` with WCAG `>= 4.5:1` darkened `--accent`/`--ok`/`--bad`/`--warn`/`--muted`; `[data-theme="dark"]` overrides `color-scheme: dark`; replace all 9 hardcoded `rgba(...)` outside `:root` — 6 dark surfaces/shadows at lines `667,1314,1326,1365,1558,1618` and 3 tints at lines `403,879,1657` — with tokens; `.topbar` line 78 `flex-wrap: wrap`; `.layout` line 197 flexible `min-height` replacing `calc(100vh - 45px)`; remove stray `.badge.ok` line 331; add styles for HomeView, 5-step stepper, SettingsPanel, DoctorPanel, ProjectManageModal, FriendlyErrorBanner)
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
  - `parseFriendlyError(status: number | null, detail: string, hint: string | null, code: number | null): {title: string; suggestion: string}`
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
- Modify: `web/src/components/DataReports.tsx:148` (update step number prose to match natural 5-step sequence)
- Modify: `web/src/App.tsx` (compose `TopBar`, `Sidebar`, `HomeView`, `SettingsPanel`, `DoctorPanel`, `ProjectManageModal`, natural 5-step Simple mode `准备数据 → 选型配置 → 训练监控 → 评测验证 → 导出使用`, update step prose at lines `741,783,1726,1740,1751,1789,1831`, three-part friendly error banner with collapsible `errorText()` technical details, Developer mode toggle preserved)
- Create: `web/scripts/check_m1b_onboarding.mjs` (verifies zero-import `m1b_helpers.ts`, all helper behaviors, no Google Fonts in `web/index.html`, recursively walks `web/src/` ensuring zero `placeholder="token（可选）"`, light `:root` `color-scheme: light` + FOUC script, strips CSS comments and excludes `:root`/`[data-theme="light"]`/`[data-theme="dark"]` blocks when checking hardcoded dark `rgba(`, natural 5-step order, zero new npm deps)

**Verification & Commit:**
- Run: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs`
- Commit: `feat(web): 新增双起点首页、自然 5 步主线、App.tsx 模块化拆分与 M1-B 自检脚本`

---

### Task 7: `OQ-07` Stale Docs & CLI Help Cleanup

**Files:**
- Modify: `src/ftflow/cli/main.py:113,277,1456` (replace `"M0 骨架"` and `"只读 API"` with accurate current platform/console descriptions)
- Modify: `docs/design/architecture.md` (update status/baseline note to point to `prd-v1.0.md` and ADR-0024/0025)
- Modify: `docs/spec/prd-v0.2.md` (add superseded banner pointing to `prd-v1.0.md`)
- Modify: `AGENTS.md` (§1.1 facts: update test count, baseline date, M1-B settings/doctor/lifecycle notes while **tightening existing verbose entries** so `AGENTS.md` stays strictly `<= 400` lines and `< 32,768` bytes — current headroom is only 100 bytes!):
  - Concrete byte-budget trim plan:
    - Line 63 (`远端派发`): replace verbose parentheticals/commit SHAs (`bc7164e`, `a003864`, inline sampling prose) with a concise summary + pointer to `docs/guide/remote-real-data-run.md`.
    - Line 52 (`测试`): keep `~~旧值~~ → 新值` marker per `§0.3` and trim redundant sandbox narrative (`沙箱内 /bin/ps 挂一条`).
    - Line 64 (`对话闭环`): tighten parentheticals (`detached 卡片靠它落库，cb332cd`) to pointer `guide/chat-e2e.md`.
    - Re-run `wc -lc AGENTS.md` confirming target headroom (`< 32,768` bytes, ideally `<= 32,300` bytes).

**Verification & Commit:**
- Run: `wc -lc AGENTS.md` (assert lines `<= 400` AND bytes `< 32768`)
- Run: `grep -nE '尽量|适当|合理|优雅|强大|完美|高质量|简洁|完善|丰富' AGENTS.md` (must match only the self-scan line itself!)
- Run: `uv run ftflow --help && uv run ftflow web --help` (no `"M0 骨架"` or `"只读 API"`)
- Gate: `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh && pnpm -C web build`
- Commit: `docs: 清理 M0/只读 API 陈旧文案并同步架构文档与 AGENTS.md 事实表（OQ-07）`
