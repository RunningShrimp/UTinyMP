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

1. **`parse_metric_series` is locked train-only (`tests/test_llamafactory.py:70-87`, `tests/test_metrics.py:82-92`)**: Do NOT emit `eval_loss` rows from `llamafactory.parse_metric_series`. Call `llamafactory.parse_metric_rows` in `runner.job_series` and filter non-finite floats before returning JSON while keeping `parse_metric_rows` preserving `NaN`/`Inf` for `rules._nan_loss`. → **Task 2**.
2. **`core/pipelines.py` cannot import `supervisor`/`deploy`/`api` (`scripts/fitness_check.sh:12-18`)**: Inject `PipelineExecutors`. `supervisor/daemon.py` currently has zero `deploy` imports — skip remote pipelines when `dispatch_train is None` so `ftflow web` handles them. Never hold SQLite tx or `project_lock` across executor calls; check `jobs.store_path(root).is_file()` in lifespan ticks so idle workspaces stay DB-free. → **Task 1**.
3. **`service.reap` pid cleanup when switching to `jobs.active_jobs(root)` (`service.py:358-362`)**: `jobs.active_jobs(root)` only returns `running`/`lost` jobs. Keep skipping `lost` in reap, and add a lightweight sweep of `state/jobs/*.pid` so stale pid files for terminated jobs are still unlinked even past 100 historical jobs. → **Task 2**.
4. **Duplicate terminal signals & `test_recovery.py:499`**: When `worker.py` emits `EVENT_JOB_FINISHED`/`EVENT_JOB_FAILED` directly on winning `mark_finished`, `evaluator._emit_terminal_signal` must check for an existing terminal event before appending (no duplicates when daemon runs too). Update `tests/test_recovery.py:499` expectation from `[EVENT_HEAL_APPROVAL]` to `[EVENT_HEAL_APPROVAL, EVENT_JOB_FAILED]` (still no `EVENT_RETRY`). → **Tasks 2 & 3**.
5. **OOM cap (`<= 2`) vs `spec.py` default `max=3` & `test_recovery.py:405,461` (`backoff_s: [0]`)**: Enforce `OOM_HEAL_MAX_RETRIES = 2` and `OOM_HEAL_BACKOFF_S = (30, 120)` in `worker.py` without editing `spec.py`; respect explicit all-zero `settings.restart_backoff_s` so fast unit tests do not sleep 30s; when loop exits on `restarts >= settings.restart_max > 0` with OOM evidence, still emit `train.heal.approval_required` + ranked options. → **Task 3**.
6. **Legacy `heal/decision` fingerprint (`tests/test_api_ops.py:303,416`) & R6 rerun error semantics**: Include `"rerun": True` in `fp_payload` ONLY when `payload.rerun` is `True`. If `approved=True, rerun=True` hits lock conflict (17)/preflight (10)/remote error (13), keep approved config + idempotency binding and return HTTP `200` with `rerun_job: None` + `rerun_error`. → **Task 3**.
7. **Strict 9-event `ALL_SIGNAL_EVENTS` contract (`tests/test_monitor.py:411`)**: On `decide_approval(approved=True)` emit `monitor.EVENT_HEAL_APPLIED` (+ audit + `job_events`); on `approved=False` write audit + `job_events` without inventing a 10th signal event. → **Task 3**.
8. **Guarded log download & frontend hex trap**: Stream-scrub log download line-by-line (no secret split across chunks) with Bearer auth middleware + sanitized `Content-Disposition: attachment`; reuse `api.ts:2528-2574` `isSafeDownloadFilename`. Zero `#` + 3–8 hex chars anywhere in `.tsx` (comments/strings included). → **Tasks 2, 4–6**.

---

### Task 1: Persistent `pipelines` Table, `core/pipelines.py`, Lifecycle Hooks, Dual Drivers & Routes (`REQ-RUN-101` backend)

**Files:**
- Modify: `src/ftflow/core/jobs.py:41-116,179-239,500-578` (add `PIPELINES_SCHEMA`, `MIGRATIONS["pipelines"]`, `PIPELINES_INDEX_STATEMENTS`, ensure `_ensure_columns()` runs before index loop, add `"pipeline:start:"` to `_EXACT_PROJECT_SCOPE_PREFIXES`, add optional `archived_pipeline_ids: Sequence[str] = ()` to `clear_project_idempotency` matching `f"pipeline_cancel:{pid}"`)
- Create: `src/ftflow/core/pipelines.py` (zero reverse imports!)
- Modify: `src/ftflow/core/lifecycle.py:178-187,576-672,774-889,893-929` (block trash on active pipelines; archive/restore/purge pipelines with rollback parity; pass `archived_pipeline_ids` to `clear_project_idempotency`)
- Modify: `src/ftflow/supervisor/daemon.py:24-26,304-343` (call `pipelines.advance_pipelines(root, _local_pipeline_executors())` inside `try/except`, skipping remote targets since `dispatch_train=None`)
- Modify: `src/ftflow/api/app.py:241-332` (add `lifespan` async background loop polling `advance_pipelines` every `2.0s` when `jobs.store_path(root).is_file()`, cancelling cleanly on shutdown without killing jobs; add optional `enable_pipeline_worker: bool = True` kwarg for tests)
- Modify: `src/ftflow/api/routes_ops.py:1-214` (add `POST /api/projects/{name}/pipelines`, `GET /api/projects/{name}/pipelines`, `GET /api/projects/{name}/pipelines/{pipeline_id}`, `POST /api/projects/{name}/pipelines/{pipeline_id}/cancel`)
- Test: `tests/test_pipelines.py` (new), `tests/test_api_pipelines.py` (new)

**Interfaces & Signatures (`<= 5` params):**
- `core/pipelines.py`:
  - Constants: `STATUSES = ("queued", "running", "paused", "succeeded", "failed", "cancelled")`, `ACTIVE_STATUSES = ("queued", "running")`, `STEPS = ("recommend", "build", "audit", "train")`, `CLAIM_LEASE_S = 60`, `POLL_INTERVAL_S = 2.0`.
  - `@dataclass(frozen=True) class PipelineExecutors`: `apply_recommend: Callable[[Path, str], dict[str, Any]]`, `start_build: Callable[[Path, str], jobs.Job]`, `run_audit: Callable[[Path, str], dict[str, Any]]`, `start_train: Callable[[Path, str], jobs.Job]`, `dispatch_train: Callable[[Path, str, str], tuple[bool, jobs.Job | None, dict[str, Any]]] | None = None` (remote returns `(accepted, job, error_or_checks)`).
  - `@dataclass(frozen=True) class PipelineRecord` with `to_dict() -> dict[str, Any]` (parses `steps_json` and `deploy_checks_json` safely).
  - `next_id() -> str` (`f"pipe-{stamp}-{uuid4[:4]}"`).
  - `create_pipeline(root: Path, project: str, *, mode: str = "build", target: str = "local") -> PipelineRecord` (`mode in {"build", "recommend"}`, validates `target` non-empty; initial `current_step = "recommend" if mode == "recommend" else "build"`, `steps`: recommend=`"idle"`/`"done"` or skipped when `"build"` — use `"idle"` matching `App.tsx:155-164`).
  - `get_pipeline(root: Path, project: str, pipeline_id: str) -> PipelineRecord | None` (excludes `archived_at IS NOT NULL`; returns `None` when `jobs.db` absent).
  - `list_pipelines(root: Path, project: str, *, limit: int = 20) -> list[PipelineRecord]` (latest first; excludes archived; returns `[]` when `jobs.db` absent).
  - `active_project_pipelines(root: Path, project: str) -> list[PipelineRecord]` (`status IN ('queued', 'running') AND archived_at IS NULL`; returns `[]` when `jobs.db` absent).
  - `cancel_pipeline(root: Path, project: str, pipeline_id: str) -> PipelineRecord` (atomic UPDATE from `queued`/`running`/`paused` → `cancelled`, clears `claim_owner`/`claim_until`, NEVER touches running `jobs`/processes per R1).
  - `archive_project_pipelines(root: Path, project: str, trash_id: str, archived_at: str) -> list[str]`, `restore_project_pipelines(root: Path, trash_id: str) -> int`, `mark_project_pipelines_purged(root: Path, trash_id: str) -> list[str]`.
  - `_claim_next(root: Path, candidate_id: str, owner: str) -> PipelineRecord | None` (short `BEGIN IMMEDIATE` conditional `UPDATE ... WHERE id=? AND archived_at IS NULL AND status IN ('queued','running') AND (claim_until IS NULL OR claim_until <= ?)` verifying `rowcount == 1`, then closes connection immediately).
  - `advance_pipelines(root: Path, executors: PipelineExecutors, *, owner: str = "worker") -> int`: iterates unclaimed active pipelines (skipping `target != "local"` when `executors.dispatch_train is None`), claims atomically, runs **outside** any DB transaction and without holding `project_lock`:
    - `recommend` → `executors.apply_recommend(root, project)` → sets `steps.recommend="done"`, `current_step="build"` (persists before next step).
    - `build` → if `build_job_id` is `None`, calls `executors.start_build(root, project)` and persists `build_job_id` immediately; else polls `jobs.get_job(root, build_job_id)`: `succeeded` → `steps.build="done"`, `current_step="audit"`; `failed`/`cancelled`/`lost` → `status="failed"` (or `"cancelled"`), error detail/code saved; active → releases lease so next tick polls again.
    - `audit` → `executors.run_audit(root, project)` (atomic write of `reports/leakage.json` with `require_splits=True`; if `not report["ok"]`, raise `FtwError(..., code=int(report.get("exit_code", EXIT_LEAK)))`) → `steps.audit="done"`, `current_step="train"`.
    - `train` → if `train_job_id` is `None`, local calls `executors.start_train(root, project)` and remote calls `executors.dispatch_train(root, project, target)`; persists `train_job_id`, sets `steps.train="done"`, `status="succeeded"`, `finished_at=now`, clears lease. On `FtwError`: code `EXIT_APPROVAL (6)` → `status="paused"`, step `"paused"`; else `status="failed"`, step `"error"`, recording `error_code`/`error_detail`/`error_hint` (and `deploy_checks_json` when `PreflightFailedError` or remote check rejection).
- `api/routes_ops.py`:
  - `PipelineCreateRequest(BaseModel)`: `model_config = ConfigDict(extra="forbid")`, `mode: Literal["build", "recommend"] = "build"`, `target: str = Field(default="local", min_length=1, max_length=64)`.
  - `POST /api/projects/{name}/pipelines` (`202`): requires `Idempotency-Key` (scope `f"pipeline:start:{name}"`), rejects if `pipelines.active_project_pipelines(root, name)` non-empty (`409` / code `17`), creates `PipelineRecord`, optionally triggers one non-blocking `asyncio.to_thread` advance kick (wait: returning `202` with `pipeline` immediately keeps POST deterministic and fast; lifespan loop picks it up within `2s`), binds idempotency key to `pipeline.id`, releases on error.
  - `GET /api/projects/{name}/pipelines`: returns `{"pipelines": [...], "count": len}`.
  - `GET /api/projects/{name}/pipelines/{pipeline_id}`: returns `{"pipeline": ...}` or `404`.
  - `POST /api/projects/{name}/pipelines/{pipeline_id}/cancel`: requires `Idempotency-Key` (scope `f"pipeline_cancel:{pipeline_id}"`), transitions to `cancelled` without killing running jobs (R1), returns `{"pipeline": ..., "replayed": bool}`.

- [ ] **Step 1: Write failing tests in `tests/test_pipelines.py` and `tests/test_api_pipelines.py`**
  - `test_pipelines_table_migration_before_index`: pre-existing `jobs.db` without `pipelines` (and with an older `pipelines` lacking `archived_at`/`trash_id`) upgrades cleanly in `jobs._connect(root)` with indexes created.
  - `test_advance_pipelines_atomic_claim_and_no_double_submit`: two concurrent threads calling `advance_pipelines` on the same pipeline invoke `start_build` and `start_train` **at most once** each; simulated restart after `build_job_id` persisted resumes polling without calling `start_build` again.
  - `test_advance_pipelines_r2_r4_r6_stops_and_remote_skip`: `audit` overlap stops at `failed` with `error_code=11`; `EXIT_APPROVAL (6)` stops at `paused`; `EXIT_CONCURRENT (17)` stops at `failed`; `daemon` with `dispatch_train=None` skips `target="gpu1"` without claiming.
  - `test_pipeline_lifecycle_archive_restore_purge_and_busy_guard`: active pipeline blocks `trash_project` (`EXIT_CONCURRENT`); terminal pipeline archives/restores/purges cleanly and clears `pipeline:start:{slug}` + `pipeline_cancel:{pid}` without colliding with slug `"start"`.
  - `test_api_pipelines_crud_idempotency_cancel_and_lifespan_shutdown`: `POST/GET/cancel` HTTP contracts, `409` on duplicate active pipeline or idempotency conflict, `cancel` leaves running job untouched (R1), lifespan background task exits cleanly on `TestClient` exit without touching running jobs, and idle workspace creates no `jobs.db`.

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
- Modify: `src/ftflow/supervisor/monitor/evaluator.py:371-397,465-491,494-568` (64 KiB tail window via `logs.read_tail_text` + `parse_metric_rows_text`, `jobs.active_jobs(root)`, idempotent dedup check in `_emit_terminal_signal`)
- Modify: `src/ftflow/supervisor/service.py:350-418` (`jobs.active_jobs(root)` + sweep `state/jobs/*.pid` for terminated jobs so stale pid files are still cleaned past 100 jobs)
- Modify: `src/ftflow/supervisor/daemon.py:72-94` (`jobs.active_jobs(root)`, keeping `if job.status != "running": continue`)
- Modify: `src/ftflow/supervisor/worker.py:645-665` (when `finished` is `True`, directly emit `monitor.EVENT_JOB_FINISHED` or `monitor.EVENT_JOB_FAILED`)
- Modify: `src/ftflow/core/runner.py:1028-1089` (`job_series` calls `llamafactory.parse_metric_rows`, filters non-finite floats, returns `loss`/`vram`/`eval_loss`/`lr`/`grad_norm`/`epoch`/`eval_epoch`; `job_metrics` unchanged/compatible)
- Modify: `src/ftflow/api/common.py:516-554` (`job_metrics_fast` adds `total_epochs` and `vram_total_mib` from `hardware.load_cached("local")` catching `(FtwError, OSError)`)
- Modify: `src/ftflow/api/routes_projects.py:608-629` (enrich `GET /jobs/{job_id}` with `health`, `error_report`, `pending_approval`; add `GET /jobs/{job_id}/logs/download`)
- Test: `tests/test_monitor.py`, `tests/test_metrics.py`, `tests/test_llamafactory.py`, `tests/test_supervisor_lifecycle.py`, `tests/test_api_projects_monitor.py` (or extend `tests/test_api_ops.py` / `tests/test_api_actions.py` — check exact naming: add new focused `tests/test_api_monitoring.py`)

**Interfaces & Signatures (`<= 5` params):**
- `core/logs.py`: `read_tail_text(path: Path, limit: int = TAIL_BYTES) -> tuple[str, bool]`: if missing returns `("", False)`; if `size <= limit` reads all and returns `(text, False)`; else seeks `size - limit`, drops first partial line up to first `\n`, decodes UTF-8 `errors="replace"`, returns `(text, True)`.
- `adapters/llamafactory.py`: `parse_metric_rows_text(text: str) -> list[dict[str, Any]]` (delegates to `_metric_rows(text)`). `parse_metric_rows(log_path)` calls `parse_metric_rows_text(_read_log(log_path))`. `parse_metric_series(log_path)` stays untouched (train-only!).
- `core/runner.py`: `job_series(root: Path, source: MetricSource) -> dict[str, Any]` returns:
  - `"loss"`: `[{"x": train_step_idx, "y": float(loss), "epoch": float_or_none}, ...]` (sampled `<= SERIES_MAX_POINTS`, finite only)
  - `"vram"`: `[{"x": seconds, "y": mib}, ...]` (unchanged)
  - `"eval_loss"`: `[{"x": aligned_train_step_or_eval_idx, "y": float(eval_loss), "epoch": float_or_none}, ...]` (finite only; `x` uses the count of training steps seen up to that eval row so the overlay aligns directly with `loss`'s x-axis, falling back to 1-based eval index if no train steps preceded it!)
  - `"lr"`: `[{"x": train_step_idx, "y": float(learning_rate)}, ...]`
  - `"grad_norm"`: `[{"x": train_step_idx, "y": float(grad_norm)}, ...]`
  - `"epoch"`: `[{"x": train_step_idx, "y": float(epoch)}, ...]`
- `api/common.py`: `job_metrics_fast` adds `"total_epochs": max(1, total_epochs)` and (when local cached CUDA profile has positive `vram_total_mib`) `"vram_total_mib": float(...)`.
- `api/routes_projects.py`:
  - `compute_job_health(root: Path, name: str, job_row: Mapping[str, Any]) -> dict[str, Any]` (reads 64 KiB tail + `vram.read_peak` + `vram_total_mib`, runs `rules.evaluate`): returns `{"status": "ok"|"warn"|"error"|"unknown", "summary": str, "alerts": [{"rule_id", "signal", "severity", "message", "suggestion"}]}`. Healthy wording: `"损失稳步下降，训练正常"` when `len(finite_losses) >= 2 and finite_losses[-1] < finite_losses[0]`, `"训练正常运行中"` when `len(finite_losses) >= 1`, `"暂无指标采样"` when no metric points.
  - `GET /api/projects/{name}/jobs/{job_id}` returns existing fields + `"series"` (extended) + `"health"` + `"error_report"` (scrubbed `run_dir/error.json` or `None`) + `"pending_approval"` (scrubbed `recovery.pending_approval(run_dir)` or `None`).
  - `GET /api/projects/{name}/jobs/{job_id}/logs/download`: standard `require_token` auth guard; validates `project_dir`, `job_payload`, `_safe_log_path`, `lifecycle.assert_no_symlink_chain`; returns `404` if missing; line-by-line `StreamingResponse` scrubbing workspace root and secrets (`settings.secret_values_for_scrub(root)`), `Content-Disposition: attachment; filename="<safe>.log"` (regex `[A-Za-z0-9._-]+`, fallback `"job.log"`), `Cache-Control: no-store`.

- [ ] **Step 1: Write failing tests**
  - `tests/test_monitor.py`:
    - `test_poll_reads_bounded_64kib_tail_window`: 150 KiB log with early junk/old metrics and late NaN alert still parses tail within 64 KiB (verify `read_tail_text` returns `truncated=True`, late alert fires, full-file read not called).
    - `test_poll_uses_active_jobs_beyond_200_history`: seed 205 succeeded jobs + 1 older running job; `poll()` evaluates the running job.
    - `test_emit_terminal_signal_deduplicates_worker_direct_signal`: pre-append `job.finished`; `poll()` emits NO duplicate terminal signal.
  - `tests/test_metrics.py`:
    - `test_job_series_returns_eval_loss_lr_grad_norm_epoch_and_skips_nan`: verifies extended keys, `eval_loss` x alignment to train steps, NaN/Inf excluded from JSON series, and `llamafactory.parse_metric_series` stays train-only.
  - `tests/test_api_monitoring.py` (new):
    - `test_job_detail_health_total_epochs_vram_error_and_pending`: verifies `metrics.total_epochs`, `metrics.vram_total_mib` (mocked CUDA cache), `health` for `"损失稳步下降，训练正常"` / warn / error / unknown, scrubbed `error_report`, and `pending_approval`.
    - `test_log_download_guarded_scrubbed_safe_filename_and_missing_404`: `guarded=True` rejects unauthenticated (`401`), authenticated download strips secret token & workspace abs path across lines, sanitizes filename header, rejects symlink escape, returns `404` for missing log.
  - `tests/test_supervisor_lifecycle.py`:
    - `test_reap_uses_active_jobs_and_cleans_stale_pid_past_100`: seed 105 terminal jobs + 1 dead running job + 1 stale `.pid` file; `reap()` handles both.

- [ ] **Step 2: Run failing tests**
  Run: `uv run pytest tests/test_monitor.py tests/test_metrics.py tests/test_api_monitoring.py tests/test_supervisor_lifecycle.py -v`
  Expected: FAIL on missing `read_tail_text`, `health`, `/logs/download`, `eval_loss` series.

- [ ] **Step 3: Implement Task 2 edits**
  Check `tests/test_recovery.py:499` note: updating `test_recovery.py:499` happens right here (if `worker.py` direct terminal signal lands in Task 2) — verify `tests/test_recovery.py` in Step 4 so `worker.py` + `test_recovery.py:499` stay green in this commit!

- [ ] **Step 4: Run tests and repo gates**
  Run: `uv run pytest tests/test_monitor.py tests/test_metrics.py tests/test_llamafactory.py tests/test_api_monitoring.py tests/test_recovery.py -v && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
  Expected: PASS (`test_parse_metric_series_ignores_eval_rows` and `test_parse_metric_rows_preserves_eval_loss_while_series_stays_train_only` PASS untouched!).

- [ ] **Step 5: Commit**
  ```bash
  git add src/ftflow/core/logs.py src/ftflow/adapters/llamafactory.py src/ftflow/supervisor/monitor/evaluator.py src/ftflow/supervisor/service.py src/ftflow/supervisor/daemon.py src/ftflow/supervisor/worker.py src/ftflow/core/runner.py src/ftflow/api/common.py src/ftflow/api/routes_projects.py tests/test_monitor.py tests/test_metrics.py tests/test_recovery.py tests/test_api_monitoring.py tests/test_supervisor_lifecycle.py
  git commit -m "feat(monitor): 64KiB 尾窗与 active_jobs、终态信号直写、扩展曲线健康解读及鉴权脱敏日志下载"
  ```

---

### Task 3: OOM Auto-Heal `<= 2` Cap, MPS `method_qlora` Ban, `switch_model`, Recovery Audit & Legacy-Compatible Rerun (`REQ-RUN-103` backend)

**Files:**
- Modify: `src/ftflow/supervisor/recovery.py:105-155,251-360,490-526,614-743,779-907` (MPS `method_qlora` ban, `switch_model` from `selector.MODEL_CATALOG` with `download_gb` & `requires_new_run=True`, `model.id` support in `_validate_fix`/`_apply_to_spec`/`_recipe_values`, `count_oom_heals`, `exhausted_plan`, `read_recovery_state`, `decide_approval` audit/events/signals, target-profile guard rejecting `qlora` on MPS)
- Modify: `src/ftflow/supervisor/worker.py:38-40,552-592` (`OOM_HEAL_MAX_RETRIES = 2`, `OOM_HEAL_BACKOFF_S = (30, 120)`, honor explicit all-zero `restart_backoff_s`, exhaust-to-approval on cap hit even when whitelist has remaining headroom or when `restarts >= settings.restart_max > 0`, resolve target `accelerator` for MPS guard)
- Modify: `src/ftflow/api/routes_ops.py:46-52,130-171` (add `GET /api/projects/{name}/jobs/{job_id}/recovery`; add `rerun: bool = False` on `HealDecisionRequest`, preserve legacy fingerprint when omitted/`False`, start new `exp-NNN+1` local or remote on `approved=True, rerun=True` returning `rerun_job`/`rerun_error` without rolling back approved config)
- Test: `tests/test_recovery.py`, `tests/test_api_ops.py`, `tests/test_supervisor_lifecycle.py`

**Interfaces & Signatures (`<= 5` params):**
- `recovery.py`:
  - `RecoveryOption`: adds optional `download_gb: float | None = None`; `option_to_dict` includes `"download_gb"` when non-`None`.
  - `_method_option(method: Any, *, accelerator: str | None = None) -> RecoveryOption | None`: returns `None` if `method == "lora"` and `accelerator == "mps"`.
  - `_switch_model_option(current_model_id: str | None, *, profile: hardware.HardwareProfile | None = None) -> RecoveryOption | None`: chooses largest `selector.MODEL_CATALOG` entry with `params_b < selector.params_b_of(current_model_id)` (prefer same `series`, then highest `chinese_score`; filter by `budget_gb(profile)` when known, never proposing MPS-infeasible entries); returns `id="switch_model"`, `requires_new_run=True`, `download_gb=candidate.download_gb`, `fixes=(Fix("model.id", current_model_id, candidate.id, ...),)`.
  - `plan_fix(hyper, options, evidence, *, step_context=None, model_id=None, profile=None)` (or pack optional context into a frozen `PlanContext(step_context=None, model_id=None, profile=None)` dataclass to keep `<= 5` params!).
  - `exhausted_plan(hyper, options, evidence, *, context: PlanContext | None = None) -> Plan`: always returns `requires_approval=True` with ranked `options` (`method` → `halve_lora_rank` → `precision_fp16` → `reduce_cutoff` → `switch_model`).
  - `count_oom_heals(run_dir: Path | None) -> int`: counts `action == "heal"` entries in `recovery.json`.
  - `_validate_fix`: adds `field == "model.id"` validated via `models.is_safe_hub_id`.
  - `_apply_to_spec`: handles `fix.field == "model.id"` on `raw["model"]["id"]` (preserving `raw["model"]["source"]`).
  - `_recipe_values`: maps `"model.id"` → `"model_name_or_path"`.
  - `apply_plan(project_dir, run_dir, plan, *, accelerator: str | None = None) -> list[dict[str, Any]]`: fails closed with `EXIT_CONFIG` if `accelerator == "mps"` and any fix sets `method == "qlora"`.
  - `read_recovery_state(root: Path, project_dir: Path, job: jobs.Job) -> dict[str, Any]`: returns `{"job_id", "run_dir", "recovery_ref", "pending", "attempts", "oom_heal_count", "max_oom_heals": 2, "last_decision", "accelerator"}`.
  - `decide_approval(run_dir, project_dir, job_id, decision, *, accelerator: str | None = None) -> dict[str, Any]`: infers `root = project_dir.parent.parent` when `project_dir.parent.name == "projects"`. After persisting `recovery.json`:
    - `approved=True`: appends `agent/audit/<name>.jsonl` (`action="heal.approved"`), appends `job_events` (if job exists in `jobs.db`), emits `monitor.EVENT_HEAL_APPLIED` to `state/signals/{job_id}.jsonl` with `plan` + `recovery_ref`.
    - `approved=False`: appends `agent/audit/<name>.jsonl` (`action="heal.rejected"`) and `job_events` (if job exists); does NOT add a 10th signal event.
- `api/routes_ops.py`:
  - `GET /api/projects/{name}/jobs/{job_id}/recovery`: returns `scrub_obj(root, recovery.read_recovery_state(root, proj_dir, job))` (`404` if missing project/job).
  - `POST /api/projects/{name}/jobs/{job_id}/heal/decision`: `fp_payload` adds `"rerun": True` ONLY when `payload.rerun` is `True`; on `approved=True, rerun=True` starts local (`runner.describe_train` + `ctx.executors.start_detached`) or remote (`dispatch.alias_of` + `ctx.executors.dispatch_train(..., detach=True)`) catching `FtwError` to return HTTP `200` with `rerun_job: None` + `rerun_error: {code, message, hint}` without rolling back approved config or releasing the idempotency key.

- [ ] **Step 1: Write failing tests**
  - `tests/test_recovery.py`:
    - `test_mps_forbids_method_qlora_in_options_and_apply`: MPS `lora` plan excludes `method_qlora`; forcing a pre-seeded `method_qlora` in `decide_approval` raises `EXIT_CONFIG`.
    - `test_switch_model_option_uses_catalog_with_download_gb_and_patches_spec_and_recipe`: Qwen3-8B OOM includes `switch_model` option strictly smaller than 8B with `download_gb > 0` and `requires_new_run=True`; approving updates `project.yaml:model.id` and `model_name_or_path` in recipes, rejects unsafe hub IDs (`../x`).
    - `test_worker_caps_oom_auto_heal_at_two_and_emits_exhausted_approval`: default `Restart.max=3` with `batch_size=8` performs exactly 2 auto-heals, then on 3rd OOM emits `train.heal.approval_required` + ranked `options` (exit code 6, no 3rd restart) and uses `(30, 120)` default backoff helper.
    - `test_decide_approval_writes_audit_job_events_and_applied_signal`: approved decision appends `agent/audit/<name>.jsonl`, `job_events`, and `train.heal.applied`; rejected decision appends audit + `job_events` without breaking `ALL_SIGNAL_EVENTS`.
  - `tests/test_api_ops.py`:
    - `test_get_job_recovery_state_and_unknown_404`
    - `test_heal_decision_rerun_true_local_remote_and_r6_error_keeps_applied`: verifies `rerun=True` spawns new job (mocked `ctx.executors`), remote routes via `dispatch_train`, R6 `EXIT_CONCURRENT (17)` returns HTTP `200` with `applied` + `rerun_job: None` + `rerun_error.code == 17` and keeps idempotency binding; legacy fingerprint tests at lines 303 & 416 stay unchanged and green!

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
  - `pipelineStatusLabel(status: string): string`, `formatDownloadSize(gb: number | null): string`.
- `web/src/lib/chart.ts` (additive):
  - `export function combinedBounds(seriesList: Point[][]): Bounds | null`
  - `export function toPolylineInBounds(points: Point[], box: Bounds, width: number, height: number, pad = 4): string`
  - `export function nearestPointIndex(points: Point[], box: Bounds, svgX: number, width: number, pad = 4): number | null`
- `web/src/lib/api.ts`:
  - Extended `Metrics` (optional `total_epochs: number | null`, `vram_total_mib: number | null`, `eval_loss: number | null`, `grad_norm: number | null`).
  - Extended `Series` (`loss`, `vram`, `eval_loss: Point[]`, `lr: Point[]`, `grad_norm: Point[]`, `epoch: Point[]`).
  - New types: `JobHealthAlert`, `JobHealth`, `JobDetail`, `JobSignalEvent`, `JobEventHandlers`, `RecoveryFix`, `RecoveryOption`, `RecoveryState`, `HealDecisionPayload`, `HealDecisionResult`, `PipelineRecord`, `StartPipelinePayload`.
  - `fetchJobDetail(name, jobId, token): Promise<JobDetail>` (keeping `fetchJobSeries` intact returning `Series`).
  - `streamJobEvents(name, jobId, token, handlers, signal?): { close: () => void }` (synchronous return matching `web/src/lib/chat.ts:315`, named `event:`/`id:`/`data:` parser following `web/src/lib/chat.ts:204-316`, `Last-Event-ID` header + `?last_event_id=` cursor, bounded backoff reconnect, immediate close on `job.finished`/`job.failed`/`job.lost`).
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
  - Renders evidence list (file + line), radio/card selector for `recovery.pending.options` (explicitly showing `download_gb` badge on `switch_model` and R8/R9 notice `"按 R8/R9 不可续训旧 checkpoint，须新建 exp-NNN+1 运行"` when `requires_new_run === true`), three explicit buttons: `仅应用配置` (`rerun: false`), `应用并立即重跑` (`rerun: true`), and `驳回方案` (`approved: false`). Generates fresh `Idempotency-Key` per explicit click.
- `JobMonitorSection.tsx`:
  - Props: `{ projectName: string; token: string; jobs: Job[]; selectedJobId: string | null; logTargetJobId: string | null; logEpoch: number; onSelectJob: (jobId: string | null) => void; onOpenLog: (jobId: string) => void; onCloseLog: () => void; onLogDone: (jobId: string, status: string) => void; onLogError: (message: string) => void; onLogNote: (message: string) => void; onRerunStarted: (job: Job) => void; onError: (error: unknown) => void; simpleMode: boolean }`.
  - Periodically refreshes `fetchJobDetail` + `fetchJobRecovery` while the focused job is active (and immediately on `streamJobEvents` frames!). Displays Chinese status label (`jobStatusLabel`), progress bar (`computeEpochProgress`), ETA, `health` badge + summary + alert suggestions, `MetricChart` (`loss` + `eval_loss` overlay, `vram` vs `vram_total_mib`, hover readout), live signal timeline, mounts `HealApprovalCard` whenever `recovery?.pending` is non-null, and mounts `LogsPanel`. Zero `any`, zero `#hex`/`rgba?(`.
- `AutoPipelineBar.tsx`:
  - Props: `{ projectName: string; token: string; deployPick: string; disabled: boolean; onPipelineActiveChange: (active: boolean) => void; onJobCreated: (jobId?: string) => void; onDataOrConfigChanged: () => void; onStopPlaygroundAndRetry: (projectName: string) => Promise<void>; onOpenLogs: (jobId: string) => void; onJumpDataFix: () => void; onError: (error: unknown) => void }`.
  - Loads `fetchPipelines(projectName, token)` on mount/project switch so refresh/reopen immediately restores server state; polls active pipeline every `2s` until terminal; renders the 4 transparent steps (`recommend`/`build`/`audit`/`train`), R2/R4/R6 error/pause cards with `停止在线试聊并重试训练` / `前往数据修复` / `查看日志`, confirm bar choosing `"build"` vs `"recommend"`, and cancel button (`cancelPipeline`, R1 note). Zero `any`, zero `#hex`/`rgba?(`.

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
1. Replace `window.confirm` in `App.tsx:1090` (`stopRunning`) with `confirmStopJobId` inline confirm row inside the jobs table (`确认停止` / `取消`, zero `window.confirm` anywhere in `web/src/`!).
2. Use `jobStatusLabel(job.status)` in the jobs table `<span className={\`pill ${job.status}\`}>` (preserving `.lost` styling).
3. Replace in-memory `renderAutoPipelineBar` (`App.tsx:1739-1866`, plus unused `autoRun` / `pollJobUntilTerminal` dead code) with `<AutoPipelineBar ... />` mounted in the Simple header area (and accessible in Dev mode).
4. Mount `<JobMonitorSection ... />` in `#step-3` (and Dev mode below jobs card), replacing standalone `renderMonitoringDetails` inline JSX so `MetricChart`, `LogsPanel`, `streamJobEvents`, health summary, and `HealApprovalCard` stay isolated from `App.tsx` re-renders.
5. Make `renderTopFeedback()` (`App.tsx:1982-1996`) viewport-visible (sticky/fixed `.error-toast` class via tokens) and dismissible (`onDismiss={() => setError(null)}`), wiring `直达日志` (opens latest failed/active job log and scrolls `#step-3`) and `前往数据修复` (jumps `#step-1` for code `11`/data errors).
6. Keep ALL M1-A / M1-B / M1-C anchors untouched (zero bare `✓`/`✗`, zero `any`, zero `#hex`/`rgba?(`).

- [ ] **Step 1: Wire `App.tsx` (inline stop confirm, `AutoPipelineBar`, `JobMonitorSection`, dismissible viewport `FriendlyErrorBanner`)**
- [ ] **Step 2: Create `web/scripts/check_m1d_monitoring.mjs`**
  Assert:
  - `m1d_helpers.ts` zero `import` / `export ... from`, pure-function unit assertions (`jobStatusLabel`, `healthMeta`, `computeEpochProgress`, `filterLogLines`, `isErrorLogLine`, `pipelineStatusLabel`, `formatDownloadSize`).
  - `chart.ts` additive helpers (`combinedBounds`, `toPolylineInBounds`, `nearestPointIndex`).
  - Runtime mock tests for `streamJobEvents` (named `event:`/`id:`/`data:`, `Authorization`, `Last-Event-ID`, terminal close on `job.finished`/`job.failed`/`job.lost`) and `downloadJobLog` (`Authorization`, Blob URL, delayed revoke, safe filename sanitization).
  - Static assertions: zero `window.confirm` in `web/src/`; `.pill.lost` present in `styles.css`; zero `#hex`/`rgba?(` in any `.tsx`; zero `any` in new/modified TS/TSX; `HealApprovalCard` anchors (`仅应用配置`, `应用并立即重跑`, `download_gb`, `exp-NNN+1`, `switch_model`); `LogsPanel` anchors (`downloadJobLog`, keyword filter, auto-scroll toggle, error highlight); `AutoPipelineBar` anchors (`startPipeline`, `fetchPipelines`, `cancelPipeline`); `App.tsx` mounts `<AutoPipelineBar` and `<JobMonitorSection` and keeps zero bare `✓`/`✗`.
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
