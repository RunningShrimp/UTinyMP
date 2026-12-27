# M1-D Persistent Pipeline, Live Monitoring & Crash Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M1-D (`REQ-RUN-101~104`): SQLite-backed persistent auto-pipelines driven idempotently by both `ftflow web` lifespan and `supervisor/daemon.py`, bounded 64 KiB tail monitoring with `active_jobs()` + direct terminal signals + `eval_loss`/`lr`/`grad_norm`/`epoch` series + on-demand `rules.evaluate` health summary, enforced OOM auto-heal cap (`<= 2` retries, `30s/120s` backoff) with MPS `method_qlora` ban + `switch_model` + legacy-compatible `rerun` decision endpoint, auth-guarded streaming scrubbed log download, named SSE `streamJobEvents` with `Last-Event-ID`, sibling monitoring/recovery/pipeline React components, viewport-visible dismissible error notifications, and inline stop confirmation replacing `window.confirm`.

**Architecture:** Preserve `AGENTS.md §3.1` plane boundaries (`scripts/fitness_check.sh` must exit 0: `core/` never imports `api`/`supervisor`/`deploy`/`agent`/`runtime`/`cli`, and `deploy/` never imports `supervisor/`). Store `pipelines` inside existing `state/jobs.db` with `_ensure_columns()` executed before indexes; inject `PipelineExecutors` callbacks from `api/app.py` (local + remote) and `supervisor/daemon.py` (local only). Keep `llamafactory.parse_metric_series` train-only (`tests/test_llamafactory.py:70`, `tests/test_metrics.py:82`) and drive `runner.job_series` from `llamafactory.parse_metric_rows`. Preserve `ADR-0019/0021`'s strict 9-event `ALL_SIGNAL_EVENTS` contract. Keep all M1-A/M1-B/M1-C frontend anchors and token-only styling intact.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, PyYAML, FastAPI, SQLite WAL, pytest, ruff, mypy — zero new Python deps), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm` — zero new npm deps), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md` (`REQ-RUN-101~104`) · **ADR:** `docs/adr/0027-m1d-persistent-pipeline-and-recovery.md`

## Global Constraints

- **Frozen files (zero diff vs `96930b0`):** `pyproject.toml`, `uv.lock` (35 packages), `web/package.json`, `web/pnpm-lock.yaml`, `templates/project/*`, `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, `src/ftflow/core/assets/tutorial/raw.jsonl`, and `web/src/lib/api.ts:errorText()` (`lines 49-55`).
- **Environment:** If `~/.cache/uv` is unwritable, set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` (`AGENTS.md §1.1`).
- **Function limits (`AGENTS.md §4 #2`):** Every new/refactored function and route handler stays `<= 5` parameters (use frozen option dataclasses when needed) and `<= 50` lines.
- **Layer & engine purity (`scripts/fitness_check.sh`):** Zero reverse imports in `src/ftflow/core/` (so `core/pipelines.py` accepts injected `PipelineExecutors`), zero `supervisor` imports in `src/ftflow/deploy/`, zero `"llamafactory"`/`"unsloth"` string literals in `src/ftflow/core/` (outside `core/spec.py`).
- **R1 / R4 / R6 / R8 / R9 red lines:**
  - `ftflow web` lifespan shutdown and `POST /pipelines/{id}/cancel` NEVER kill active background build/training jobs (R1).
  - Never hold SQLite transactions or `project_lock` across `start_detached`, `dispatch_train`, `apply_recommendation`, `audit_overlaps`, or SSH/HTTP calls.
  - OOM auto-heal cap `<= 2` retries (`30s/120s` default backoff); exhausted OOM emits `train.heal.approval_required` + ranked options without silently changing method/precision/model (R4).
  - Changing method/precision/model requires explicit approval and marks `requires_new_run=True` (`exp-NNN+1`, R8/R9).
- **Backward compatibility locks:**
  - `llamafactory.parse_metric_series` stays train-only (`tests/test_llamafactory.py:70-87`, `tests/test_metrics.py:82-92`).
  - `ALL_SIGNAL_EVENTS` stays the exact 9 events (`tests/test_monitor.py:411`).
  - `heal/decision` omits `"rerun"` from `fp_payload` unless `payload.rerun` is `True` (`tests/test_api_ops.py:303,416`).
  - `web/src/lib/chart.ts` keeps `bounds` and `toPolyline` untouched (`check_chart.mjs`).
  - `web/src/lib/api.ts:streamJobLogs` contract stays intact (`check_sse_frames.mjs`).
- **Frontend static guards:**
  - `check_m1a_fixes.mjs`, `check_m1b_onboarding.mjs`, `check_m1c_data_selector.mjs` must all keep passing: zero `/#[0-9a-fA-F]{3,8}\b/` (even in comments/strings) and zero `/rgba?\(/` in ANY `web/src/**/*.tsx`; token-only CSS outside `:root`/`[data-theme="light"]`/`[data-theme="dark"]`; zero bare `✓`/`✗` in `App.tsx`; zero `any`; preserve all 5 ordered step titles, `DataLabPanel`, `ModelConfigPanel`, `RecommendCard` 9 anchors, `DataReports.tsx:148`, `HomeView` 6 anchors, `detail?.name === selected` guards, `handleDataOrConfigChanged` bumping both `detailTick` and `recommendRefreshKey`, `handleChildAuthError` forwarding 401, and `recommendDetailsOpen` lazy-mount.
  - `web/src/lib/m1d_helpers.ts`: strictly zero `import` / `export ... from`, Node 22 erasable TS syntax only.
- **Commit hygiene:** Never `git add -A`; explicit file paths only.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (VM baseline notes 2 pre-existing failures: `tests/test_container.py::test_build_command_mounts_only_project` without podman, `tests/test_supervisor_lifecycle.py::test_stop_job_stops_container_before_signalling_group` SIGTERM registration race).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs` (plus `node web/scripts/check_m1d_monitoring.mjs` in Task 6).

## Review Focus (Repo-Verified Gotchas)

1. **`parse_metric_series` is locked train-only (`tests/test_llamafactory.py:70-87`, `tests/test_metrics.py:82-92`)**: Do NOT emit `eval_loss` rows from `llamafactory.parse_metric_series`. Call `llamafactory.parse_metric_rows` in `runner.job_series` and filter non-finite floats before returning JSON while keeping `parse_metric_rows` preserving `NaN`/`Inf` for `rules._nan_loss`. Also switch `job_metrics_fast` to 64 KiB tail-read + `parse_metric_rows_text` + finite-float sanitization. → **Task 2**.
2. **`core/pipelines.py` cannot import `supervisor`/`deploy`/`api` (`scripts/fitness_check.sh:12-18`)**: Inject `PipelineExecutors` and duck-type `checks = getattr(exc, "checks", None)` (never import `PreflightFailedError` from `deploy.orchestrate`). `supervisor/daemon.py` currently has zero `deploy` imports — skip remote pipelines when `dispatch_train is None` so `ftflow web` handles them. Never hold SQLite tx or `project_lock` across executor calls; keep `create_app` strictly 5 params; gate lifespan ticks with `getattr(app.state, "pipeline_worker_enabled", True)` and `jobs.store_path(root).is_file()`. → **Task 1**.
3. **Pipeline race guards (`cancel`, concurrent `POST /pipelines`, stale `dispatching`, `trash_project`)**: Wrap `create_pipeline` active check + `INSERT` in one `BEGIN IMMEDIATE` tx; briefly hold `locks.acquire(root, (runner.project_lock(name),))` in `POST /pipelines` (zero executor calls inside lock); use `CLAIM_LEASE_S = 180` + background renewal thread + `step_state='dispatching'` before external dispatch (stale `dispatching` checks `active_project_jobs` and fails safely instead of double-submitting!); guard EVERY post-step `UPDATE` with `WHERE id=? AND status='running' AND claim_owner=?` (abort on `rowcount == 0`); re-check `project.yaml` before each step; set `mode="build"` initial `steps_json["recommend"] = "skipped"`. → **Task 1**.
4. **`service.reap` pid cleanup race when switching to `jobs.active_jobs(root)` (`service.py:358-362`)**: `jobs.active_jobs(root)` only returns `running`/`lost` jobs. Keep skipping `lost` in reap, and sweep `state/jobs/*.pid` unlinking ONLY files whose `job_id` is NOT in `active_ids` AND (`jobs.get_job` raises missing OR `job.status in jobs.TERMINAL_STATUSES`). → **Task 2**.
5. **Concurrent terminal signals, leaf `flock`, & `test_recovery.py:499`**: Protect `evaluator.append_signal` (and `append_terminal_signal_once`) with a **blocking** leaf `flock` on `locks.lock_path(root, f"signal:{job_id}")` (never `LOCK_NB`, never DB/`project_lock` inside) so concurrent `worker.py` and `daemon.py` cannot collide `seq` or double-emit. Update `tests/test_recovery.py:499` expectation from `[EVENT_HEAL_APPROVAL]` to `[EVENT_HEAL_APPROVAL, EVENT_JOB_FAILED]` (still no `EVENT_RETRY`). → **Tasks 2 & 3**.
6. **OOM cap (`<= 2`), `oom_heals` counting trap, `group_still_alive` break trap, & `apply_plan` lock rule**: Count `oom_heals` strictly from `recovery.count_oom_heals(run_dir)` (or `job_events` filtered by `reason` prefix `"白名单自愈"` — NEVER `jobs.count_events(actor=ACTOR_SUPERVISOR, to_status="running")`, which double-counts heals, approvals, AND scheduled retries!). Track `group_still_alive = False` on the `_others_in_group()` break in `worker.py:564-569`; run post-loop OOM exhaustion-to-approval ONLY when `exit_code != 0 and not group_still_alive and settings.restart_max > 0`. Respect explicit all-zero `restart_backoff_s` (`tests/test_recovery.py:405,461`). `recovery.apply_plan` must **NOT** acquire `project_lock` (`worker.py` inherits the fd from `service.start_detached`!). → **Task 3**.
7. **Legacy `heal/decision` fingerprint (`tests/test_api_ops.py:303,416`) & `rerun` guards**: Reject `approved=False, rerun=True` with HTTP `422` before side effects; handle `ctx.executors is None` cleanly (returning `rerun_error`, never `TypeError` 500); include `"rerun": True` in `fp_payload` ONLY when `payload.rerun` is `True`. If `approved=True, rerun=True` hits lock conflict (17)/preflight (10)/remote error (13), keep approved config + idempotency binding and return HTTP `200` with `rerun_job: None` + `rerun_error`. → **Task 3**.
8. **Strict 9-event `ALL_SIGNAL_EVENTS` contract (`tests/test_monitor.py:411`) & `switch_model` cache/source**: On `decide_approval(approved=True)` emit `monitor.EVENT_HEAL_APPLIED` (+ audit + `job_events`); on `approved=False` write audit + `job_events` without inventing a 10th signal event. For `switch_model`, check `models.is_model_cached`, use `candidate.hf_id or candidate.id` when `source == "hf"`, emit `Fix("model.source", "local", "modelscope", ...)` when `source == "local"`, and note `selector.params_b_of` falls back to `4.0` for unlisted custom model IDs. → **Task 3**.
9. **Guarded log download symlink order, remote target hardware, & frontend scopes**: Reject absolute `raw_text` up front, call `lifecycle.assert_no_symlink_chain(root / raw_text, root)` **BEFORE** `_safe_log_path` (which calls `.resolve()`!), open file inside the sync generator (`with`), compute `extra = settings.secret_values_for_scrub(root)` once outside the loop, call real private helper `_scrub_with_secrets` (`api/common.py:179`), and bound line length (`readline(MAX_LOG_LINE_BYTES)`). Resolve remote alias via `dispatch.alias_of` instead of hardcoded `"local"`. `streamJobEvents` always uses `fetch` (never `EventSource`). Zero `#` + 3–8 hex chars anywhere in `.tsx`; `window.confirm` assertion excludes untouched `ProjectCodePage.tsx:188,216`. → **Tasks 2, 4–6**.

---

### Task 1: Persistent `pipelines` Table, `core/pipelines.py`, Lifecycle Hooks, Dual Drivers & Routes (`REQ-RUN-101` backend)

**Files:**
- Modify: `src/ftflow/core/jobs.py:41-116,179-239,500-578` (add `PIPELINES_SCHEMA` incl. `step_state TEXT NOT NULL DEFAULT 'idle'`, `MIGRATIONS["pipelines"]`, `PIPELINES_INDEX_STATEMENTS`; add explicit `elif table == "pipelines":` branch in `jobs._ensure_columns()` at `jobs.py:184-210`; enforce `_connect()` order: schemas + `PIPELINES_SCHEMA` → `_ensure_columns()` → `JOBS_INDEX_STATEMENTS` + `PIPELINES_INDEX_STATEMENTS`; add `"pipeline:start:"` to `_EXACT_PROJECT_SCOPE_PREFIXES`; add optional `archived_pipeline_ids: Sequence[str] = ()` to `clear_project_idempotency` matching `f"pipeline_cancel:{pid}"`)
- Create: `src/ftflow/core/pipelines.py` (zero reverse imports!)
- Modify: `src/ftflow/core/lifecycle.py:178-187,576-672,774-889,893-929` (block trash on active pipelines; archive/restore/purge pipelines with rollback parity; pass `archived_pipeline_ids` to `clear_project_idempotency`)
- Modify: `src/ftflow/supervisor/daemon.py:24-26,304-343` (call `pipelines.advance_pipelines(root, _local_pipeline_executors())` inside `try/except`, skipping remote targets since `dispatch_train=None`)
- Modify: `src/ftflow/api/app.py:241-332` (keep `create_app` **strictly 5 parameters** — NO 6th kwarg; add `lifespan` async background loop polling `advance_pipelines` every `2.0s` when `getattr(app.state, "pipeline_worker_enabled", True)` and `jobs.store_path(root).is_file()`, cancelling cleanly on shutdown without killing jobs; tests disable via `app.state.pipeline_worker_enabled = False` or absent `jobs.db`)
- Modify: `src/ftflow/api/routes_ops.py:1-214` (add `POST /api/projects/{name}/pipelines`, `GET /api/projects/{name}/pipelines`, `GET /api/projects/{name}/pipelines/{pipeline_id}`, `POST /api/projects/{name}/pipelines/{pipeline_id}/cancel`)
- Test: `tests/test_pipelines.py` (new), `tests/test_api_pipelines.py` (new)

**Interfaces & Signatures (`<= 5` params):**
- `core/pipelines.py`:
  - Constants: `STATUSES = ("queued", "running", "paused", "succeeded", "failed", "cancelled")`, `ACTIVE_STATUSES = ("queued", "running")`, `STEPS = ("recommend", "build", "audit", "train")`, `CLAIM_LEASE_S = 180`, `LEASE_RENEW_INTERVAL_S = 30`, `POLL_INTERVAL_S = 2.0`.
  - `@dataclass(frozen=True) class PipelineExecutors`: `apply_recommend: Callable[[Path, str], dict[str, Any]]`, `start_build: Callable[[Path, str], jobs.Job]`, `run_audit: Callable[[Path, str], dict[str, Any]]`, `start_train: Callable[[Path, str], jobs.Job]`, `dispatch_train: Callable[[Path, str, str], tuple[bool, jobs.Job | None, dict[str, Any]]] | None = None` (remote returns `(accepted, job, error_or_checks)`).
  - `@dataclass(frozen=True) class PipelineRecord` (includes `step_state: str = "idle"`) with `to_dict() -> dict[str, Any]` (parses `steps_json` and `deploy_checks_json` safely).
  - `next_id() -> str` (`f"pipe-{stamp}-{uuid4[:4]}"`).
  - `create_pipeline(root: Path, project: str, *, mode: str = "build", target: str = "local") -> PipelineRecord`: `mode in {"build", "recommend"}`, validates `target` non-empty; **wraps active-pipeline check (`status IN ('queued','running') AND archived_at IS NULL`) + `INSERT` inside a single `BEGIN IMMEDIATE` transaction**, raising `EXIT_CONCURRENT (17)` on collision; initial `current_step = "recommend" if mode == "recommend" else "build"`, `step_state = "idle"`, and `steps_json["recommend"] = "skipped"` when `mode == "build"` (`"idle"` when `mode == "recommend"`), so custom Step 2 configs are not mislabeled as auto-recommended.
  - `get_pipeline(root: Path, project: str, pipeline_id: str) -> PipelineRecord | None` (excludes `archived_at IS NOT NULL`; returns `None` when `jobs.db` absent).
  - `list_pipelines(root: Path, project: str, *, limit: int = 20) -> list[PipelineRecord]` (latest first; excludes archived; returns `[]` when `jobs.db` absent).
  - `active_project_pipelines(root: Path, project: str) -> list[PipelineRecord]` (`status IN ('queued', 'running') AND archived_at IS NULL`; returns `[]` when `jobs.db` absent).
  - `cancel_pipeline(root: Path, project: str, pipeline_id: str) -> PipelineRecord` (atomic UPDATE from `queued`/`running`/`paused` → `cancelled`, clears `claim_owner`/`claim_until`/`step_state='idle'`, NEVER touches running `jobs`/processes per R1).
  - `archive_project_pipelines(root: Path, project: str, trash_id: str, archived_at: str) -> list[str]`, `restore_project_pipelines(root: Path, trash_id: str) -> int`, `mark_project_pipelines_purged(root: Path, trash_id: str) -> list[str]`.
  - `_claim_next(root: Path, candidate_id: str, owner: str) -> PipelineRecord | None` (short `BEGIN IMMEDIATE` conditional `UPDATE ... WHERE id=? AND archived_at IS NULL AND status IN ('queued','running') AND (claim_until IS NULL OR claim_until <= ?)` verifying `rowcount == 1`, then closes connection immediately).
  - `_update_claimed(root: Path, pipeline_id: str, owner: str, fields: dict[str, Any]) -> bool` (conditional `UPDATE pipelines SET ... WHERE id=? AND status='running' AND claim_owner=?`, returning `rowcount == 1`; called on **EVERY** post-step write — caller aborts immediately if `False` so concurrent `cancel_pipeline()` is never overwritten!).
  - `_LeaseHeartbeat`: lightweight background thread renewing `claim_until` every `LEASE_RENEW_INTERVAL_S = 30` via conditional `UPDATE ... WHERE id=? AND status='running' AND claim_owner=?` during executor calls; stops on exit or `rowcount == 0`.
  - `advance_pipelines(root: Path, executors: PipelineExecutors, *, owner: str = "worker") -> int`: iterates unclaimed active pipelines (skipping `target != "local"` when `executors.dispatch_train is None`), claims atomically, runs **outside** any DB transaction and without holding `project_lock`:
    - Before invoking any step executor, re-check `(root / "projects" / project / "project.yaml").is_file()`; if missing (trashed/deleted), conditionally fail via `_update_claimed` with clear message and return.
    - If reclaimed row has `step_state == "dispatching"` (stale lease from crash/timeout mid-dispatch), **DO NOT blindly re-submit `start_build`/`start_train`/`dispatch_train`**: inspect `jobs.active_project_jobs(root, project)` and fail safely via `_update_claimed` (`status="failed"`, `step_state="idle"`, `error_code=runner.INTERNAL_EXIT`, message noting ambiguous in-flight dispatch and any active job IDs).
    - `recommend` → `executors.apply_recommend(root, project)` → conditionally persists `steps.recommend="done"`, `current_step="build"` (under `_LeaseHeartbeat`; abort if `_update_claimed` returns `False`).
    - `build` → if `build_job_id` is `None`, conditionally sets `step_state="dispatching"` first, calls `executors.start_build(root, project)` under `_LeaseHeartbeat`, then conditionally persists `build_job_id` + `step_state="idle"`; else polls `jobs.get_job(root, build_job_id)`: `succeeded` → `steps.build="done"`, `current_step="audit"`; `failed`/`cancelled`/`lost` → `status="failed"` (or `"cancelled"`), error detail/code saved; active → releases lease so next tick polls again.
    - `audit` → `executors.run_audit(root, project)` (atomic write of `reports/leakage.json` with `require_splits=True`; if `not report["ok"]`, raise `FtwError(..., code=int(report.get("exit_code", EXIT_LEAK)))`) → conditionally sets `steps.audit="done"`, `current_step="train"`.
    - `train` → if `train_job_id` is `None`, conditionally sets `step_state="dispatching"` first; local calls `executors.start_train(root, project)` and remote calls `executors.dispatch_train(root, project, target)` under `_LeaseHeartbeat`; conditionally persists `train_job_id`, `step_state="idle"`, `steps.train="done"`, `status="succeeded"`, `finished_at=now`, clears lease. On `FtwError`: code `EXIT_APPROVAL (6)` → `status="paused"`, step `"paused"`; else `status="failed"`, step `"error"`, recording `error_code`/`error_detail`/`error_hint` (**duck-typing `checks = getattr(exc, "checks", None)` into `deploy_checks_json` — NEVER importing `PreflightFailedError` from `deploy.orchestrate`!**); clears `claim_owner`/`claim_until`/`step_state="idle"` via `_update_claimed`.
- `api/routes_ops.py`:
  - `PipelineCreateRequest(BaseModel)`: `model_config = ConfigDict(extra="forbid")`, `mode: Literal["build", "recommend"] = "build"`, `target: str = Field(default="local", min_length=1, max_length=64)`.
  - `POST /api/projects/{name}/pipelines` (`202`): requires `Idempotency-Key` (scope `f"pipeline:start:{name}"`); briefly acquires `locks.acquire(root, (runner.project_lock(name),))` around project-exists check + `create_pipeline` (DB-only, zero executor calls, serializing cleanly against `trash_project`!), returning `409` / code `17` if an active pipeline exists; binds idempotency key to `pipeline.id`, releases on error; returns `202` immediately so lifespan loop picks it up within `2s`.
  - `GET /api/projects/{name}/pipelines`: returns `{"pipelines": [...], "count": len}`.
  - `GET /api/projects/{name}/pipelines/{pipeline_id}`: returns `{"pipeline": ...}` or `404`.
  - `POST /api/projects/{name}/pipelines/{pipeline_id}/cancel`: requires `Idempotency-Key` (scope `f"pipeline_cancel:{pipeline_id}"`), transitions to `cancelled` clearing lease/`step_state` without killing running jobs (R1), returns `{"pipeline": ..., "replayed": bool}`.

- [ ] **Step 1: Write failing tests in `tests/test_pipelines.py` and `tests/test_api_pipelines.py`**
  - `test_pipelines_table_migration_before_index`: pre-existing `jobs.db` without `pipelines` (and with an older `pipelines` lacking `step_state`/`deploy_checks_json`/`archived_at`/`trash_id`) upgrades cleanly via `jobs._ensure_columns()` before indexes are created.
  - `test_create_pipeline_atomic_concurrent_and_build_mode_skipped`: two concurrent `POST /pipelines` calls with different `Idempotency-Key`s yield exactly one `202` and one `409` (code `17`); `mode="build"` initializes `steps["recommend"] == "skipped"`.
  - `test_advance_pipelines_atomic_claim_cancel_guard_and_dispatching_recovery`: two concurrent threads calling `advance_pipelines` invoke `start_build`/`start_train` **at most once** each; concurrent `cancel_pipeline()` mid-step is never overwritten on post-step writeback; reclaimed stale lease with `step_state="dispatching"` checks `active_project_jobs` and fails safely without re-submitting; simulated restart after `build_job_id` persisted resumes polling without calling `start_build` again.
  - `test_advance_pipelines_r2_r4_r6_duck_typed_checks_and_remote_skip`: `audit` overlap stops at `failed` with `error_code=11`; `EXIT_APPROVAL (6)` stops at `paused`; `EXIT_CONCURRENT (17)` stops at `failed`; duck-typed exception carrying `.checks` persists `deploy_checks_json`; vanished `project.yaml` stops safely without invoking executor; `daemon` with `dispatch_train=None` skips `target="gpu1"` without claiming.
  - `test_pipeline_lifecycle_archive_restore_purge_and_busy_guard`: active pipeline blocks `trash_project` (`EXIT_CONCURRENT`); terminal pipeline archives/restores/purges cleanly and clears `pipeline:start:{slug}` + `pipeline_cancel:{pid}` without colliding with slug `"start"`.
  - `test_api_pipelines_crud_idempotency_cancel_and_lifespan_shutdown`: `POST/GET/cancel` HTTP contracts, `409` on duplicate active pipeline or idempotency conflict, `cancel` leaves running job untouched (R1), `create_app` stays strictly 5 parameters, `app.state.pipeline_worker_enabled = False` suppresses polling, lifespan background task exits cleanly on `TestClient` exit without touching running jobs, and idle workspace creates no `jobs.db`.

- [ ] **Step 2: Run failing tests**
  Run: `uv run pytest tests/test_pipelines.py tests/test_api_pipelines.py -v`
  Expected: FAIL (`ModuleNotFoundError: ftflow.core.pipelines`).

- [ ] **Step 3: Implement `jobs.py`, `core/pipelines.py`, `lifecycle.py`, `supervisor/daemon.py`, `api/app.py`, and `api/routes_ops.py`**
  Ensure every helper stays `<= 5` params and `<= 50` lines; verify `core/pipelines.py` does zero reverse imports and never holds DB tx/locks across executor calls.

- [ ] **Step 4: Run tests and repo gates**
  Run: `uv run pytest tests/test_pipelines.py tests/test_api_pipelines.py tests/test_api_lifecycle.py tests/test_api_ops.py -v && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
  Expected: PASS, 0 errors, fitness check exit 0.

- [ ] **Step 5: Commit**
  ```bash
  git add src/ftflow/core/jobs.py src/ftflow/core/pipelines.py src/ftflow/core/lifecycle.py src/ftflow/supervisor/daemon.py src/ftflow/api/app.py src/ftflow/api/routes_ops.py tests/test_pipelines.py tests/test_api_pipelines.py
  git commit -m "feat(pipeline): 新增 SQLite 持久化流水线表、双驱动幂等推进、生命周期钩子与 API 路由"
  ```

---

### Task 2: 64 KiB Tail Monitoring, `active_jobs()`, Direct Terminal Signals, Extended Series/Health & Scrubbed Log Download (`REQ-RUN-102`, `REQ-RUN-104` log download backend)

**Files:**
- Modify: `src/ftflow/core/logs.py:1-93` (add `read_tail_text(path: Path, limit: int = TAIL_BYTES) -> tuple[str, bool]`)
- Modify: `src/ftflow/adapters/llamafactory.py:591-598` (expose `parse_metric_rows_text(text: str) -> list[dict[str, Any]]`; keep `parse_metric_series` strictly train-only!)
- Modify: `src/ftflow/supervisor/monitor/evaluator.py:252-283,371-397,465-491,494-568` (blocking leaf `flock` `signal:{job_id}` in `append_signal` + `append_terminal_signal_once`; 64 KiB tail window via `logs.read_tail_text` + `parse_metric_rows_text` with tail-relative line note when truncated; `jobs.active_jobs(root)`)
- Modify: `src/ftflow/supervisor/service.py:350-418` (`jobs.active_jobs(root)` + sweep `state/jobs/*.pid` unlinking only IDs not in `active_ids` where `jobs.get_job` is missing or `job.status in jobs.TERMINAL_STATUSES`)
- Modify: `src/ftflow/supervisor/daemon.py:72-94` (`jobs.active_jobs(root)`, keeping `if job.status != "running": continue`)
- Modify: `src/ftflow/supervisor/worker.py:645-665` (when `finished` is `True`, directly emit `EVENT_JOB_FINISHED` or `EVENT_JOB_FAILED` via `monitor.append_terminal_signal_once`)
- Modify: `src/ftflow/core/runner.py:1028-1089` (`job_series` calls `llamafactory.parse_metric_rows`, filters non-finite floats, returns `loss`/`vram`/`eval_loss`/`lr`/`grad_norm`/`epoch`/`eval_epoch`; `job_metrics` unchanged/compatible)
- Modify: `src/ftflow/api/common.py:516-554` (`job_metrics_fast` switches to 64 KiB `logs.read_tail_text` + `llamafactory.parse_metric_rows_text` with `math.isfinite` sanitization preventing NaN/Inf HTTP 500; adds `total_epochs` and target-resolved `vram_total_mib` via `service.is_remote_job` + `dispatch.alias_of` catching `(FtwError, OSError)` -> `None`, never falling back to `"local"` for remote jobs)
- Modify: `src/ftflow/api/routes_projects.py:608-629` (enrich `GET /jobs/{job_id}` with `health`, `error_report`, `pending_approval`; add `GET /jobs/{job_id}/logs/download`)
- Test: `tests/test_monitor.py`, `tests/test_metrics.py`, `tests/test_llamafactory.py`, `tests/test_supervisor_lifecycle.py`, `tests/test_api_monitoring.py` (new)

**Interfaces & Signatures (`<= 5` params):**
- `core/logs.py`: `read_tail_text(path: Path, limit: int = TAIL_BYTES) -> tuple[str, bool]`: if missing returns `("", False)`; if `size <= limit` reads all and returns `(text, False)`; else seeks `size - limit`, reads `limit` bytes — if `\n` exists drops first partial line up to first `\n`, **if NO `\n` exists (single giant line `> limit`) returns decoded tail chunk without dropping it to `""`**, UTF-8 `errors="replace"`, returns `(text, True)`.
- `adapters/llamafactory.py`: `parse_metric_rows_text(text: str) -> list[dict[str, Any]]` (delegates to `_metric_rows(text)`). `parse_metric_rows(log_path)` calls `parse_metric_rows_text(_read_log(log_path))`. `parse_metric_series(log_path)` stays untouched (train-only!).
- `supervisor/monitor/evaluator.py`:
  - Leaf lock helper `_signal_lock(root: Path, job_id: str)`: **blocking** `fcntl.flock(fd, fcntl.LOCK_EX)` (NOT `LOCK_NB`!) on `locks.lock_path(root, f"signal:{job_id}")`. Strictly leaf-only: never acquires SQLite DB or `project_lock` inside!
  - `append_signal(...)` holds `_signal_lock` across `_read_rows` → `seq` calculation → suppression check → append.
  - `append_terminal_signal_once(root: Path, job_id: str, event: str, data: dict[str, Any], ...) -> bool` (using frozen `SignalMeta` if needed to stay `<= 5` params): holds `_signal_lock`, skips and returns `False` if any row in `read_signals(root, job_id)` already has `row.get("event") in JOB_TERMINAL_EVENTS`; otherwise appends atomically.
  - In `evaluate_job`, when `truncated=False`, evidence line numbers are exact 1-based file lines; when `truncated=True`, line numbers are **tail-window-relative** (1-based within the 64 KiB chunk).
- `core/runner.py`: `job_series(root: Path, source: MetricSource) -> dict[str, Any]` returns:
  - `"loss"`: `[{"x": train_step_idx, "y": float(loss), "epoch": float_or_none}, ...]` (sampled `<= SERIES_MAX_POINTS`, finite only)
  - `"vram"`: `[{"x": seconds, "y": mib}, ...]` (unchanged)
  - `"eval_loss"`: `[{"x": aligned_train_step_or_eval_idx, "y": float(eval_loss), "epoch": float_or_none}, ...]` (finite only; `x` uses the count of training steps seen up to that eval row so the overlay aligns directly with `loss`'s x-axis, falling back to 1-based eval index if no train steps preceded it!)
  - `"lr"`: `[{"x": train_step_idx, "y": float(learning_rate)}, ...]`
  - `"grad_norm"`: `[{"x": train_step_idx, "y": float(grad_norm)}, ...]`
  - `"epoch"`: `[{"x": train_step_idx, "y": float(epoch)}, ...]`
- `api/common.py`:
  - `resolve_job_target_alias(proj_dir: Path, job: jobs.Job) -> str | None`: if `service.is_remote_job(job)`, calls `dispatch.alias_of(proj_dir, job)` catching `(FtwError, OSError)` → `None` (never falling back to `"local"`); else returns `"local"`.
  - `job_metrics_fast` uses 64 KiB `logs.read_tail_text` + `llamafactory.parse_metric_rows_text`, sanitizes non-finite floats (`math.isfinite`) so `NaN`/`Inf` never cause HTTP `500`, adds `"total_epochs": max(1, total_epochs)`, and (when resolved target alias has cached CUDA profile with positive `vram_total_mib`) `"vram_total_mib": float(...)`.
- `api/routes_projects.py`:
  - `compute_job_health(root: Path, name: str, job_row: Mapping[str, Any]) -> dict[str, Any]` (reads 64 KiB tail + `vram.read_peak` + target-resolved `vram_total_mib`, runs `rules.evaluate`): returns `{"status": "ok"|"warn"|"error"|"unknown", "summary": str, "alerts": [{"rule_id", "signal", "severity", "message", "suggestion"}]}`. Healthy wording: `"损失稳步下降，训练正常"` when `len(finite_losses) >= 2 and finite_losses[-1] < finite_losses[0]`, `"训练正常运行中"` when `len(finite_losses) >= 1`, `"暂无指标采样"` when no metric points.
  - `GET /api/projects/{name}/jobs/{job_id}` returns existing fields + `"series"` (extended) + `"health"` + `"error_report"` (scrubbed `run_dir/error.json` or `None`) + `"pending_approval"` (scrubbed `recovery.pending_approval(run_dir)` or `None`).
  - `GET /api/projects/{name}/jobs/{job_id}/logs/download`: standard `require_token` auth guard; **strict validation order**: reject empty `raw_text` or `Path(raw_text).is_absolute()` up front (`404`), call `lifecycle.assert_no_symlink_chain(root / raw_text, root)` **BEFORE** `_safe_log_path(root, raw_text)` (which calls `.resolve()`!), return `404` if missing; sync generator opens file **inside** `with log_path.open("r", encoding="utf-8", errors="replace") as handle:` (client disconnect closes fd!), computes `extra = settings.secret_values_for_scrub(root)` **once outside the loop**, calls real private helper `_scrub_with_secrets(root, line, extra)` (`api/common.py:179`), bounds reads via `handle.readline(MAX_LOG_LINE_BYTES)` (`1 MiB`; caveat: secrets spanning a forced split on a `>1 MiB` single line without `\n` are best-effort); `Content-Disposition: attachment; filename="<safe>.log"` (regex `[A-Za-z0-9._-]+`, fallback `"job.log"`), `Cache-Control: no-store`.

- [ ] **Step 1: Write failing tests**
  - `tests/test_monitor.py`:
    - `test_poll_reads_bounded_64kib_tail_window_and_giant_single_line`: 150 KiB log with early junk and late NaN alert parses tail within 64 KiB (`truncated=True`, late alert fires with tail-relative line, full-file read not called); >64 KiB single line with no `\n` returns decoded tail with `truncated=True` (not `""`).
    - `test_poll_uses_active_jobs_beyond_200_history`: seed 205 succeeded jobs + 1 older running job; `poll()` evaluates the running job.
    - `test_emit_terminal_signal_deduplicates_under_concurrent_leaf_lock`: pre-append `job.finished` and run concurrent `append_terminal_signal_once` + `poll()`; exactly one terminal signal and unique monotonic `seq`.
  - `tests/test_metrics.py`:
    - `test_job_series_returns_eval_loss_lr_grad_norm_epoch_and_skips_nan`: verifies extended keys, `eval_loss` x alignment to train steps, NaN/Inf excluded from JSON series, and `llamafactory.parse_metric_series` stays train-only.
  - `tests/test_api_monitoring.py` (new):
    - `test_job_detail_health_total_epochs_remote_vram_nan_safe_and_pending`: verifies `metrics.total_epochs`, remote target alias resolution (never falling back to `"local"` when unresolvable), NaN/Inf log values do not cause HTTP `500` in `job_metrics_fast`, `health` for `"损失稳步下降，训练正常"` / warn / error / unknown, scrubbed `error_report`, and `pending_approval`.
    - `test_log_download_guarded_symlink_order_abs_reject_scrub_and_404`: `guarded=True` rejects unauthenticated (`401`), rejects absolute `log_path` and symlink chain BEFORE `.resolve()`, authenticated download strips secret token & workspace abs path using `_scrub_with_secrets`, closes fd on early generator close, handles giant line >`MAX_LOG_LINE_BYTES`, sanitizes filename header, returns `404` for missing log.
  - `tests/test_supervisor_lifecycle.py`:
    - `test_reap_uses_active_jobs_and_sweeps_only_terminal_or_missing_pids`: seed 105 terminal jobs + 1 dead running job + 1 stale terminal `.pid` + 1 active `running` `.pid` not yet in `active_ids` (simulated race); `reap()` removes stale `.pid` and leaves active `.pid` untouched.

- [ ] **Step 2: Run failing tests**
  Run: `uv run pytest tests/test_monitor.py tests/test_metrics.py tests/test_api_monitoring.py tests/test_supervisor_lifecycle.py -v`
  Expected: FAIL on missing `read_tail_text`, `append_terminal_signal_once`, `health`, `/logs/download`, `eval_loss` series.

- [ ] **Step 3: Implement Task 2 edits**
  Check `tests/test_recovery.py:499` note: updating `test_recovery.py:499` happens right here (if `worker.py` direct terminal signal lands in Task 2) — verify `tests/test_recovery.py` in Step 4 so `worker.py` + `tests/test_recovery.py:499` stay green in this commit!

- [ ] **Step 4: Run tests and repo gates**
  Run: `uv run pytest tests/test_monitor.py tests/test_metrics.py tests/test_llamafactory.py tests/test_api_monitoring.py tests/test_recovery.py -v && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
  Expected: PASS (`test_parse_metric_series_ignores_eval_rows` and `test_parse_metric_rows_preserves_eval_loss_while_series_stays_train_only` PASS untouched!).

- [ ] **Step 5: Commit**
  ```bash
  git add src/ftflow/core/logs.py src/ftflow/adapters/llamafactory.py src/ftflow/supervisor/monitor/evaluator.py src/ftflow/supervisor/service.py src/ftflow/supervisor/daemon.py src/ftflow/supervisor/worker.py src/ftflow/core/runner.py src/ftflow/api/common.py src/ftflow/api/routes_projects.py tests/test_monitor.py tests/test_metrics.py tests/test_recovery.py tests/test_api_monitoring.py tests/test_supervisor_lifecycle.py
  git commit -m "feat(monitor): 64KiB 尾窗与 active_jobs、叶子锁终态直写、扩展曲线健康解读及鉴权脱敏日志下载"
  ```

---

### Task 3: OOM Auto-Heal `<= 2` Cap, MPS `method_qlora` Ban, `switch_model`, Recovery Audit & Legacy-Compatible Rerun (`REQ-RUN-103` backend)

**Files:**
- Modify: `src/ftflow/supervisor/recovery.py:105-155,251-360,490-526,614-743,779-907` (`PlanContext`, MPS `method_qlora` ban, `switch_model` from `selector.MODEL_CATALOG` with `models.is_model_cached`, `hf_id`, `model.source="local"->"modelscope"`, `download_gb`/`cached`, `requires_new_run=True`, `model.id` & `model.source` support in `_validate_fix`/`_apply_to_spec`/`_recipe_values`, `count_oom_heals`, `exhausted_plan`, `read_recovery_state`, `decide_approval` audit/events/signals, target-profile guard rejecting `qlora` on MPS; `apply_plan` must **NOT** acquire `project_lock`!)
- Modify: `src/ftflow/supervisor/worker.py:38-40,552-592` (`OOM_HEAL_MAX_RETRIES = 2`, `OOM_HEAL_BACKOFF_S = (30, 120)`, strict `oom_heals` count from `recovery.count_oom_heals(run_dir)` / `"白名单自愈"`-prefixed events only, `group_still_alive = False` flag guarding post-loop exhaustion/OOM-approval branch with `exit_code != 0 and not group_still_alive and settings.restart_max > 0`, honor explicit all-zero `restart_backoff_s`, resolve target `accelerator` for MPS guard)
- Modify: `src/ftflow/api/routes_ops.py:46-52,130-171` (add `GET /api/projects/{name}/jobs/{job_id}/recovery` using `resolve_job_target_alias`; add `rerun: bool = False` on `HealDecisionRequest`, reject `approved=False, rerun=True` with HTTP `422` before idempotency/side effects, preserve legacy fingerprint when omitted/`False`, guard `ctx.executors is None` cleanly returning `rerun_error`, start new `exp-NNN+1` local or remote on `approved=True, rerun=True` returning `rerun_job`/`rerun_error` without rolling back approved config)
- Test: `tests/test_recovery.py`, `tests/test_api_ops.py`, `tests/test_supervisor_lifecycle.py`

**Interfaces & Signatures (`<= 5` params):**
- `recovery.py`:
  - `@dataclass(frozen=True) class PlanContext`: `model_id: str | None = None`, `model_source: str | None = None`, `profile: hardware.HardwareProfile | None = None`, `root: Path | None = None`.
  - `RecoveryOption`: adds optional `download_gb: float | None = None` and `cached: bool | None = None`; `option_to_dict` includes each when non-`None`.
  - `_method_option(method: Any, *, accelerator: str | None = None) -> RecoveryOption | None`: returns `None` if `method == "lora"` and `accelerator == "mps"`.
  - `_switch_model_option(current_model_id: str | None, *, context: PlanContext | None = None) -> RecoveryOption | None`: chooses largest `selector.MODEL_CATALOG` entry with `params_b < selector.params_b_of(current_model_id)` (prefer same `series`, then highest `chinese_score`; filter by `budget_gb(profile)` when known; **note `selector.params_b_of` (`selector.py:756-764`) falls back to `ESTIMATE_FALLBACK_PARAMS_B = 4.0` for unlisted custom model IDs** — note estimated baseline in description when unlisted). Checks `models.is_model_cached(root, candidate.id, hf_id=candidate.hf_id)` when `root` is provided: cached entries carry `cached=True` and `download_gb=0.0` (no misleading download warning!). Handles `model_source`:
    - `"hf"` → `target_id = candidate.hf_id or candidate.id`, `fixes=(Fix("model.id", current_model_id, target_id, ...),)`
    - `"local"` → emits explicit `Fix("model.source", "local", "modelscope", ...)` alongside `Fix("model.id", current_model_id, candidate.id, ...)`
    - `"modelscope"` (default) → `target_id = candidate.id`, preserves `model.source`.
    Marks `id="switch_model"`, `requires_new_run=True`, placed **after** `reduce_cutoff`.
  - `plan_fix(hyper, options, evidence, *, step_context=None, context: PlanContext | None = None)` — **exact 5 parameters**, backwards compatible with existing `step_context=` callers!
  - `exhausted_plan(hyper, options, evidence, *, step_context=None, context: PlanContext | None = None) -> Plan` — **exact 5 parameters**; always returns `requires_approval=True` with ranked `options` (`method` → `halve_lora_rank` → `precision_fp16` → `reduce_cutoff` → `switch_model`).
  - `count_oom_heals(run_dir: Path | None) -> int`: counts `action == "heal"` entries in `recovery.json` (in `worker.py`, take max only with `job_events` strictly filtered by `reason` prefix `"白名单自愈"` — NEVER `jobs.count_events(actor=ACTOR_SUPERVISOR, to_status="running")`, which double-counts heals, approvals, AND scheduled retries!).
  - `_validate_fix`: adds `field == "model.id"` (validated via `models.is_safe_hub_id`) and `field == "model.source"` (`before` in `("local", "modelscope", "hf")`, `after` in `("modelscope", "hf")`).
  - `_apply_to_spec`: handles `fix.field == "model.id"` on `raw["model"]["id"]` and `fix.field == "model.source"` on `raw["model"]["source"]`.
  - `_recipe_values`: maps `"model.id"` → `"model_name_or_path"` (`model.source` is Spec-only).
  - `apply_plan(project_dir, run_dir, plan, *, accelerator: str | None = None) -> list[dict[str, Any]]`: fails closed with `EXIT_CONFIG` if `accelerator == "mps"` and any fix sets `method == "qlora"`. **MUST NOT acquire `project_lock`** (`worker.py` inherits the `project_lock` fd from `service.start_detached` at `service.py:215,240`; acquiring it would self-deadlock / fail with exit `17`!).
  - `read_recovery_state(root: Path, project_dir: Path, job: jobs.Job, *, accelerator: str | None = None) -> dict[str, Any]`: returns `{"job_id", "run_dir", "recovery_ref", "pending", "attempts", "oom_heal_count", "max_oom_heals": 2, "last_decision", "accelerator"}`.
  - `decide_approval(run_dir, project_dir, job_id, decision, *, accelerator: str | None = None) -> dict[str, Any]`: infers `root = project_dir.parent.parent` when `project_dir.parent.name == "projects"`. After persisting `recovery.json`:
    - `approved=True`: appends `agent/audit/<name>.jsonl` (`lifecycle.append_project_audit`, `action="heal.approved"`), appends `job_events` (if job exists in `jobs.db`), emits `monitor.EVENT_HEAL_APPLIED` to `state/signals/{job_id}.jsonl` with `plan` + `recovery_ref`.
    - `approved=False`: appends `agent/audit/<name>.jsonl` (`action="heal.rejected"`) and `job_events` (if job exists); does NOT add a 10th signal event.
- `api/routes_ops.py`:
  - `GET /api/projects/{name}/jobs/{job_id}/recovery`: resolves target alias via `resolve_job_target_alias(proj_dir, job)` (never defaulting remote jobs to `"local"`), loads `hardware.load_cached(alias)` when `alias is not None`, returns `scrub_obj(root, recovery.read_recovery_state(root, proj_dir, job, accelerator=accel))` (`404` if missing project/job).
  - `POST /api/projects/{name}/jobs/{job_id}/heal/decision`:
    - **Before claiming idempotency or touching disk**, reject `approved=False, rerun=True` with HTTP `422`.
    - `fp_payload` adds `"rerun": True` ONLY when `payload.rerun` is `True`.
    - Resolves target `accelerator` via `resolve_job_target_alias` for the MPS `qlora` guard.
    - On `approved=True, rerun=True`: checks `ctx.executors is None` (or missing `dispatch_train` for remote) returning HTTP `200` with `rerun_job: None` + `rerun_error` (never `TypeError` `500`!). Otherwise starts local (`runner.describe_train` + `ctx.executors.start_detached`) or remote (`dispatch.alias_of` + `ctx.executors.dispatch_train(..., detach=True)`) catching `FtwError` to return HTTP `200` with `rerun_job: None` + `rerun_error: {code, message, hint}` without rolling back approved config or releasing the idempotency key.

- [ ] **Step 1: Write failing tests**
  - `tests/test_recovery.py`:
    - `test_mps_forbids_method_qlora_in_options_and_apply`: MPS `lora` plan excludes `method_qlora`; forcing a pre-seeded `method_qlora` in `decide_approval` raises `EXIT_CONFIG`.
    - `test_switch_model_option_cache_source_hf_local_and_fallback_params`: Qwen3-8B OOM includes `switch_model` strictly smaller than 8B with `requires_new_run=True`; cached model emits `cached=True` / `download_gb=0.0`; `source="hf"` uses `hf_id`; `source="local"` emits explicit `Fix("model.source", "local", "modelscope", ...)`; unlisted custom model ID falls back to `4.0` B; approving updates `project.yaml:model.id`/`model.source` and `model_name_or_path` in recipes, rejects unsafe hub IDs (`../x`).
    - `test_worker_caps_oom_auto_heal_at_two_ignores_retries_and_respects_live_group`: default `Restart.max=3` with `batch_size=8` performs exactly 2 auto-heals, then on 3rd OOM emits `train.heal.approval_required` + ranked `options` (exit code 6, no 3rd restart) and uses `(30, 120)` default backoff helper; scheduled retries do NOT inflate `oom_heals`; when `_others_in_group()` returns non-empty (`group_still_alive=True`), post-loop OOM exhaustion-to-approval does NOT fire!
    - `test_decide_approval_writes_audit_job_events_and_applied_signal`: approved decision appends `agent/audit/<name>.jsonl`, `job_events`, and `train.heal.applied`; rejected decision appends audit + `job_events` without breaking `ALL_SIGNAL_EVENTS`.
  - `tests/test_api_ops.py`:
    - `test_get_job_recovery_state_remote_accelerator_and_unknown_404`
    - `test_heal_decision_rerun_guards_local_remote_and_r6_error_keeps_applied`: verifies `approved=False, rerun=True` returns `422` without claiming idempotency; `ctx.executors=None` returns HTTP `200` with `applied` + `rerun_job: None` + `rerun_error` (no `500`); `rerun=True` spawns new job (mocked `ctx.executors`), remote routes via `dispatch_train`, R6 `EXIT_CONCURRENT (17)` returns HTTP `200` with `applied` + `rerun_job: None` + `rerun_error.code == 17` and keeps idempotency binding; legacy fingerprint tests at lines 303 & 416 stay unchanged and green!

- [ ] **Step 2: Run failing tests**
  Run: `uv run pytest tests/test_recovery.py tests/test_api_ops.py tests/test_supervisor_lifecycle.py -v`
  Expected: FAIL on missing `switch_model`, `OOM_HEAL_MAX_RETRIES`, `GET /recovery`, and `rerun`.

- [ ] **Step 3: Implement `recovery.py`, `worker.py`, and `routes_ops.py`**

- [ ] **Step 4: Run tests and repo gates**
  Run: `uv run pytest tests/test_recovery.py tests/test_api_ops.py tests/test_monitor.py -v && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
  Expected: PASS, 0 errors.

- [ ] **Step 5: Commit**
  ```bash
  git add src/ftflow/supervisor/recovery.py src/ftflow/supervisor/worker.py src/ftflow/api/routes_ops.py tests/test_recovery.py tests/test_api_ops.py tests/test_supervisor_lifecycle.py
  git commit -m "feat(recovery): OOM 自愈 2 次封顶、MPS 禁 qlora、switch_model 方案、审计闭环与重跑 API"
  ```

---

### Task 4: Frontend Foundation (`m1d_helpers.ts`, `chart.ts`, `api.ts`, `MetricChart.tsx`, `LogsPanel.tsx`, `FriendlyErrorBanner.tsx`, `styles.css`)

**Files:**
- Create: `web/src/lib/m1d_helpers.ts` (strictly zero `import`, zero `export ... from`, Node 22 erasable TS syntax)
- Modify: `web/src/lib/chart.ts:1-48` (additive only; keep `bounds` and `toPolyline` untouched!)
- Modify: `web/src/lib/api.ts:389-448,778-813` and append M1-D exports (preserve `errorText()` lines 49–55 and `streamJobLogs` lines 1284–1316 untouched!)
- Modify: `web/src/components/MetricChart.tsx:1-47` (`eval_loss` overlay + hover readout, zero `#hex`/`rgba?(`)
- Modify: `web/src/components/LogsPanel.tsx:1-99` (auto-scroll toggle, keyword filter, error-line highlight, Blob download via `downloadJobLog`)
- Modify: `web/src/components/FriendlyErrorBanner.tsx:1-47` (optional `onDismiss`, `secondaryActionLabel`, `onSecondaryAction`)
- Modify: `web/src/styles.css:471-490` and append token-only styles (incl. `.pill.lost`, progress bar, health badge, dual-chart hover tooltip, log toolbar, error-line highlight, toast/dismissible top banner, heal approval card, auto-pipeline bar, inline confirm bar — ZERO `#hex`/`rgba?(` outside theme blocks!)

**Interfaces & Signatures:**
- `web/src/lib/m1d_helpers.ts`:
  - `jobStatusLabel(status: string): string` (`queued`→`排队中`, `running`→`运行中`, `succeeded`→`已完成`, `failed`→`已失败`, `cancelled`→`已取消`, `lost`→`远端失联`, else status).
  - `healthMeta(status: string | null | undefined): { label: string; tone: "ok" | "warn" | "bad" | "muted" }`.
  - `computeEpochProgress(epoch: number | null, totalEpochs: number | null, epochIndex?: number | null): { pct: number; label: string }`.
  - `filterLogLines(text: string, keyword: string): string[]` and `isErrorLogLine(line: string): boolean` (matches `Error`, `Traceback`, `Exception`, `OOM`, `out of memory`, `failed`, `exit=` non-zero).
  - `pipelineStatusLabel(status: string): string`, `pipelineStepLabel(status: string): string` (distinguishes `"skipped"` → `已跳过（沿用当前配置）` from `"done"` → `已完成` and `"idle"` → `待执行`), `formatDownloadSize(gb: number | null, cached?: boolean | null): string` (`cached === true` or `gb === 0` → `已本地缓存`).
- `web/src/lib/chart.ts` (additive):
  - `export function combinedBounds(seriesList: Point[][]): Bounds | null`
  - `export function toPolylineInBounds(points: Point[], box: Bounds, width: number, height: number, pad = 4): string`
  - `export function nearestPointIndex(points: Point[], box: Bounds, svgX: number, width: number, pad = 4): number | null`
- `web/src/lib/api.ts`:
  - Extended `Metrics` (optional `total_epochs: number | null`, `vram_total_mib: number | null`, `eval_loss: number | null`, `grad_norm: number | null`).
  - Extended `Series` (`loss`, `vram`, `eval_loss: Point[]`, `lr: Point[]`, `grad_norm: Point[]`, `epoch: Point[]`).
  - New types: `JobHealthAlert`, `JobHealth`, `JobDetail`, `JobSignalEvent`, `JobEventHandlers`, `RecoveryFix`, `RecoveryOption` (incl. `download_gb?: number | null`, `cached?: boolean | null`), `RecoveryState`, `HealDecisionPayload`, `HealDecisionResult`, `PipelineRecord` (incl. `step_state?: string`), `StartPipelinePayload`.
  - `fetchJobDetail(name, jobId, token): Promise<JobDetail>` (keeping `fetchJobSeries` intact returning `Series`).
  - `streamJobEvents(name, jobId, token, handlers, signal?): { close: () => void }` (synchronous return matching `web/src/lib/chat.ts:315`; **ALWAYS uses `fetch` even when `token` is empty, matching `streamJobLogs`, never `EventSource`**, avoiding Node check divergence and preserving `Last-Event-ID` header + `?last_event_id=` cursor; named `event:`/`id:`/`data:` parser following `web/src/lib/chat.ts:204-316`, bounded backoff reconnect, immediate close on `job.finished`/`job.failed`/`job.lost`).
  - `fetchJobRecovery(name, jobId, token): Promise<RecoveryState>`.
  - `decideHeal(name, jobId, payload: HealDecisionPayload, token, idempotencyKey?): Promise<HealDecisionResult>`.
  - `downloadJobLog(name, jobId, token): Promise<string>` (reuses `isSafeDownloadFilename` / `parseContentDispositionFilename`, Blob fetch + delayed revoke).
  - `startPipeline(name, payload: StartPipelinePayload, token, idempotencyKey?): Promise<PipelineRecord>`.
  - `fetchPipelines(name, token): Promise<PipelineRecord[]>`.
  - `cancelPipeline(name, pipelineId, token, idempotencyKey?): Promise<PipelineRecord>`.

- [ ] **Step 1: Create `web/src/lib/m1d_helpers.ts` and extend `web/src/lib/chart.ts`**
- [ ] **Step 2: Extend `web/src/lib/api.ts` (preserving `errorText`, `streamJobLogs`, `fetchJobSeries`)**
- [ ] **Step 3: Enhance `MetricChart.tsx`, `LogsPanel.tsx`, `FriendlyErrorBanner.tsx`, and `styles.css` (token-only, zero `#hex`/`rgba?(` in `.tsx`)**
- [ ] **Step 4: Run build and existing web checks**
  Run: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs`
  Expected: EXIT 0 on all commands.
- [ ] **Step 5: Commit**
  ```bash
  git add web/src/lib/m1d_helpers.ts web/src/lib/chart.ts web/src/lib/api.ts web/src/components/MetricChart.tsx web/src/components/LogsPanel.tsx web/src/components/FriendlyErrorBanner.tsx web/src/styles.css
  git commit -m "feat(web): 新增 M1-D 纯助手、命名 SSE、脱敏日志下载、双曲线悬停图与令牌样式"
  ```

---

### Task 5: New Sibling Components (`JobMonitorSection.tsx`, `HealApprovalCard.tsx`, `AutoPipelineBar.tsx`)

**Files:**
- Create: `web/src/components/JobMonitorSection.tsx`
- Create: `web/src/components/HealApprovalCard.tsx`
- Create: `web/src/components/AutoPipelineBar.tsx`

**Interfaces:**
- `HealApprovalCard.tsx`:
  - Props: `{ projectName: string; jobId: string; token: string; recovery: RecoveryState; onDecided: (result: HealDecisionResult) => void; onError: (error: unknown) => void; onOpenLogs?: () => void }`.
  - Renders evidence list (file + line), radio/card selector for `recovery.pending.options` (for `switch_model`: shows `已本地缓存` badge when `cached === true` or `download_gb === 0`, otherwise shows `download_gb` badge; shows R8/R9 notice `"按 R8/R9 不可续训旧 checkpoint，须新建 exp-NNN+1 运行"` when `requires_new_run === true`), three explicit buttons: `仅应用配置` (`rerun: false`), `应用并立即重跑` (`rerun: true`), and `驳回方案` (`approved: false`). Generates fresh `Idempotency-Key` per explicit click.
- `JobMonitorSection.tsx`:
  - Props: `{ projectName: string; token: string; jobs: Job[]; selectedJobId: string | null; logTargetJobId: string | null; logEpoch: number; onSelectJob: (jobId: string | null) => void; onOpenLog: (jobId: string) => void; onCloseLog: () => void; onLogDone: (jobId: string, status: string) => void; onLogError: (message: string) => void; onLogNote: (message: string) => void; onRerunStarted: (job: Job) => void; onError: (error: unknown) => void; simpleMode: boolean }`.
  - Periodically refreshes `fetchJobDetail` + `fetchJobRecovery` while the focused job is active (and immediately on `streamJobEvents` frames!). Displays Chinese status label (`jobStatusLabel`), progress bar (`computeEpochProgress`), ETA, `health` badge + summary + alert suggestions, `MetricChart` (`loss` + `eval_loss` overlay, `vram` vs `vram_total_mib`, hover readout), live signal timeline, mounts `HealApprovalCard` whenever `recovery?.pending` is non-null, and mounts `LogsPanel`. Zero `any`, zero `#hex`/`rgba?(`.
- `AutoPipelineBar.tsx`:
  - Props: `{ projectName: string; token: string; deployPick: string; disabled: boolean; onPipelineActiveChange: (active: boolean) => void; onJobCreated: (jobId?: string) => void; onDataOrConfigChanged: () => void; onStopPlaygroundAndRetry: (projectName: string) => Promise<void>; onOpenLogs: (jobId: string) => void; onJumpDataFix: () => void; onError: (error: unknown) => void }`.
  - Loads `fetchPipelines(projectName, token)` on mount/project switch so refresh/reopen immediately restores server state; polls active pipeline every `2s` until terminal; renders the 4 transparent steps (`recommend`/`build`/`audit`/`train`), rendering `steps.recommend === "skipped"` distinctly as `已跳过（沿用当前配置）` via `pipelineStepLabel` (never mislabeling custom Step 2 configs as auto-recommended!), R2/R4/R6 error/pause cards with `停止在线试聊并重试训练` / `前往数据修复` / `查看日志`, confirm bar choosing `"build"` vs `"recommend"`, and cancel button (`cancelPipeline`, R1 note). Zero `any`, zero `#hex`/`rgba?(`.

- [ ] **Step 1: Implement `HealApprovalCard.tsx` with `mountedRef`/`onErrorRef` unmount guards**
- [ ] **Step 2: Implement `JobMonitorSection.tsx` consuming `streamJobEvents`, `fetchJobDetail`, `fetchJobRecovery`, `MetricChart`, `LogsPanel`, and `HealApprovalCard`**
- [ ] **Step 3: Implement `AutoPipelineBar.tsx` consuming `startPipeline`, `fetchPipelines`, `cancelPipeline`**
- [ ] **Step 4: Run build and existing web checks**
  Run: `pnpm -C web build && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs`
  Expected: EXIT 0 (including recursive `.tsx` hex/rgba scan!).
- [ ] **Step 5: Commit**
  ```bash
  git add web/src/components/HealApprovalCard.tsx web/src/components/JobMonitorSection.tsx web/src/components/AutoPipelineBar.tsx
  git commit -m "feat(web): 新增 JobMonitorSection、HealApprovalCard 与持久化 AutoPipelineBar 兄弟组件"
  ```

---

### Task 6: `App.tsx` Wiring, Inline Stop Confirm, Dismissible Viewport Error Banner & `check_m1d_monitoring.mjs` (`REQ-RUN-101~104` integration)

**Files:**
- Modify: `web/src/App.tsx:37,386,606-645,860-1039,1088-1103,1640-1703,1739-1866,1982-1996,2117-2157,2321-2339`
- Create: `web/scripts/check_m1d_monitoring.mjs`

**Wiring Checklist:**
1. Replace `window.confirm` in `App.tsx:1090` (`stopRunning`) with `confirmStopJobId` inline confirm row inside the jobs table (`确认停止` / `取消`). Zero `window.confirm`/`window.alert`/`window.prompt` in `App.tsx`, `HomeView.tsx`, and M1-C/M1-D components; untouched `ProjectCodePage.tsx:188,216` stays out of M1-D scope.
2. Use `jobStatusLabel(job.status)` in the jobs table `<span className={\`pill ${job.status}\`}>` (preserving `.lost` styling).
3. Replace in-memory `renderAutoPipelineBar` (`App.tsx:1739-1866`, plus unused `autoRun` / `pollJobUntilTerminal` dead code) with `<AutoPipelineBar ... />` mounted in the Simple header area (and accessible in Dev mode).
4. Mount `<JobMonitorSection ... />` in `#step-3` (and Dev mode below jobs card), replacing standalone `renderMonitoringDetails` inline JSX so `MetricChart`, `LogsPanel`, `streamJobEvents`, health summary, and `HealApprovalCard` stay isolated from `App.tsx` re-renders.
5. Make `renderTopFeedback()` (`App.tsx:1982-1996`) viewport-visible (sticky/fixed `.error-toast` class via tokens) and dismissible (`onDismiss={() => setError(null)}`), wiring `直达日志` (opens latest failed/active job log and scrolls `#step-3`) and `前往数据修复` (jumps `#step-1` for code `11`/data errors).
6. Keep ALL M1-A / M1-B / M1-C anchors untouched (zero bare `✓`/`✗`, zero `any`, zero `#hex`/`rgba?(`).

- [ ] **Step 1: Wire `App.tsx` (inline stop confirm, `AutoPipelineBar`, `JobMonitorSection`, dismissible viewport `FriendlyErrorBanner`)**
- [ ] **Step 2: Create `web/scripts/check_m1d_monitoring.mjs`**
  Assert:
  - `m1d_helpers.ts` zero `import` / `export ... from`, pure-function unit assertions (`jobStatusLabel`, `healthMeta`, `computeEpochProgress`, `filterLogLines`, `isErrorLogLine`, `pipelineStatusLabel`, `pipelineStepLabel` incl. `"skipped"`, `formatDownloadSize` incl. `cached=true`).
  - `chart.ts` additive helpers (`combinedBounds`, `toPolylineInBounds`, `nearestPointIndex`).
  - Runtime mock tests for `streamJobEvents` (**always using `fetch` even when `token` is empty**, zero `EventSource`, named `event:`/`id:`/`data:`, `Authorization`, `Last-Event-ID`, terminal close on `job.finished`/`job.failed`/`job.lost`) and `downloadJobLog` (`Authorization`, Blob URL, delayed revoke, safe filename sanitization).
  - Static assertions: zero `window.confirm`/`window.alert`/`window.prompt` scoped strictly to `App.tsx`, `HomeView.tsx`, `DataLabPanel.tsx`, `ModelConfigPanel.tsx`, `ModelCatalogModal.tsx`, `DriftConflictModal.tsx`, `JobMonitorSection.tsx`, `HealApprovalCard.tsx`, `AutoPipelineBar.tsx`, `LogsPanel.tsx`, `MetricChart.tsx`, and `FriendlyErrorBanner.tsx` (untouched `ProjectCodePage.tsx:188,216` excluded!); `.pill.lost` present in `styles.css`; zero `#hex`/`rgba?(` in any `.tsx`; zero `any` in new/modified TS/TSX; `HealApprovalCard` anchors (`仅应用配置`, `应用并立即重跑`, `download_gb`, `cached`, `exp-NNN+1`, `switch_model`); `LogsPanel` anchors (`downloadJobLog`, keyword filter, auto-scroll toggle, error highlight); `AutoPipelineBar` anchors (`startPipeline`, `fetchPipelines`, `cancelPipeline`, `pipelineStepLabel`); `App.tsx` mounts `<AutoPipelineBar` and `<JobMonitorSection` and keeps zero bare `✓`/`✗`.
- [ ] **Step 3: Run full verification gate**
  Run:
  ```bash
  uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh && uv lock --check
  pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs
  ```
  Verify frozen files untouched:
  `git diff 96930b0 -- pyproject.toml uv.lock web/package.json web/pnpm-lock.yaml templates/project src/ftflow/core/spec.py tests/golden/project_schema.json src/ftflow/core/assets/tutorial/raw.jsonl` (empty output!).
- [ ] **Step 4: Commit**
  ```bash
  git add web/src/App.tsx web/scripts/check_m1d_monitoring.mjs
  git commit -m "feat(web): 接入 M1-D 持久化流水线、实时监控自愈卡片、视口报错通知并移除 window.confirm"
  ```
