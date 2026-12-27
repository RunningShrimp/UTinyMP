# M3-A Cloud Target Onboarding, Pubkey Bootstrap, Atomic Upgrade & Detached Telemetry Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M3-A (`REQ-CLOUD-001`, `REQ-CLOUD-003`): stdlib-only `agent/service.py` foundation (`build_hash` covering `core/vram.py`, read-only `/health` `build` + `running_jobs`, persisted validated relative `run_dir`, non-blocking `<state_dir>/locks/gpu.lock` acquired before opening `log_path` and inherited via `pass_fds` across agent restarts returning HTTP `409` `code=17`, `/log?offset=&max_bytes=` clamped `1..LOG_TAIL_LIMIT` with UTF-8 boundary trim, `/telemetry` with JSONL line trim, non-atomic `vram.json` tolerance, segment symlink checks, and truncation reset); `deploy/remote.py` (`parse_ssh_command` + `add_remote` parity blocking leading `-`/duplicate `-p`/`-i`/bracketed IPv6, `-o HashKnownHosts=no` + `_capture_host_key_entry` reading `tmp_known` before raising on exit `255`, stdlib `pty.openpty()` + `Popen` single-prompt `bootstrap_public_key` with hardened SSH flags, host-key-first pinning, pubkey regex + precedence-safe POSIX shell, verify-before-persist `key`, and secret scrubbing, backward-compatible `probe(..., with_hardware=False)` accepting 4-field legacy output, strict integer query allowlist + `job_telemetry`, `DeployOptions` + `RunningJobsError` gate inside `deploy()`, atomic `src.new` -> `src` upgrade with `src.old` + launcher/unit rollback, and `status()` attaching `local_build`/`drift`/`running_jobs` on all 3 return paths); `deploy/dispatch.py` detached sync (`sync_remote_job`, `sync_remote_jobs`, workspace containment checks, `remote_sync-{job_id}` flock, `"ab"` delta append + truncation reset + crash-duplicate window note, atomic `vram.json` & cursor, `60s` `lost` with `run is None` guard, trailing log drain + `.part` SHA-256 refresh for `vram.json`/`vram_samples.jsonl` before `fetch_artifacts()` + `on_terminal` callback, `exclusive_gpu: True`), `evaluator.py:_vram_pair` reading `remote.json` alias via stdlib JSON returning `(peak, None)` on invalid/missing remote metadata (never `"local"`), acyclic wiring in `daemon.py` & `api/app.py` `_pipeline_loop`; `api/routes_targets.py` (`TargetAddRequest` parity, `POST /api/targets/parse`, `POST /api/targets/{alias}/bootstrap-key` locked with `SecretStr` control-char validator/scrub/no traceback log, enriched `GET /api/targets` catching `hardware.load_cached` `FtwError`, `remote.deploy()` running-jobs gate returning HTTP `409` `code=6` + `running_jobs`, optional-honored `Idempotency-Key` with exact scopes and release on `409`/`502`); and frontend `m3a_helpers.ts`, `api.ts`, `ServerIcon`, 7th `TopBar` item `"targets"` (`"算力与云卡"`), `TargetsPanel.tsx`, `App.tsx` replacing 3 `renderRemoteTargetsCard()` mounts in full, token-only `.cloud-m3a-*` CSS appended after `:6202`, and 12th check script `web/scripts/check_m3a_cloud.mjs`.

**Architecture:** Strictly obey `AGENTS.md §2.1–§2.6`, `§3.1`, `§3.4 #4`, `§4 #2–#5/#8/#11`, and `scripts/fitness_check.sh`:
- `src/ftflow/agent/service.py` stays 100% Python stdlib (zero `pydantic`/`fastapi`/`paramiko`); `core/vram.py` stays frozen and is loaded by file path (`:219-232`).
- `src/ftflow/deploy/remote.py` keeps OpenSSH `BatchMode=yes` / `ControlMaster` / `~/.ftflow/known_hosts` as the sole steady-state transport; password is only accepted transiently via stdlib `pty.openpty()` + `subprocess.Popen` (never fork-based PTY in threaded workers) to inject `~/.ftflow/id_ed25519.pub` under hardened SSH flags and a single-send prompt state machine, scrubbed from every output/exception path, with local reference dropped (noting Python `str` is immutable and cannot be zeroed in place).
- `src/ftflow/deploy/dispatch.py` imports zero `supervisor`/`api` modules (`on_terminal` callback injected by `daemon.py` and `api/app.py`). `src/ftflow/supervisor/daemon.py` imports `dispatch` directly (already established pattern from `src/ftflow/supervisor/worker.py:26`; passes `scripts/fitness_check.sh`). `src/ftflow/supervisor/monitor/evaluator.py` reads `run_dir/remote.json` with stdlib `json` instead of importing `deploy` and returns `(peak, None)` for remote jobs on missing/corrupt/invalid metadata (matching `api/common.py:518-525`).
- `src/ftflow/api/routes_targets.py` honors optional `Idempotency-Key` on existing write routes (`target:add:{alias}`, `target:remove:{alias}`, `target:deploy:{alias}`, releasing on `409`/`502`) so all pre-existing tests omitting the header stay green, while exempting read-only `/parse`, `/test`, and secret-bearing `/bootstrap-key`.
- `web/src/lib/m3a_helpers.ts` stays zero-import erasable TS; `TargetsPanel.tsx` uses theme tokens, inline confirms, and zero `<a href>` / raw colors / `any` / `window.confirm` / bare `✓`/`✗`.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, FastAPI, stdlib `pty`/`fcntl`/`http.client`/`json`, pytest, ruff, mypy — zero new Python deps, `uv.lock` stays 35 pkgs), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm` — zero new npm deps), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md §6.6` (lines 186, 188: `REQ-CLOUD-001`, `REQ-CLOUD-003`), `§11` (line 325), `§12.2` (lines 365, 367) · **ADR:** `docs/adr/0032-m3a-cloud-targets-and-telemetry.md`

## Global Constraints

- **Frozen files (zero diff vs `f23de11`):** `AGENTS.md` (currently **388 lines / 32,559 bytes** — only **209 bytes** headroom under 32 KiB; do NOT modify!), `pyproject.toml`, `uv.lock` (35 packages), `web/package.json`, `web/pnpm-lock.yaml`, `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, `templates/`, `docker/`, `src/ftflow/adapters/container.py`, `src/ftflow/core/{chat,vram,hardware,locks,jobs,logs,errors,workspace,selector,models,model_pull,importer,data_workbench,settings}.py`, `src/ftflow/agent/{planner,tools,dataset_hub,proposals,collect,apply}.py`, `src/ftflow/runtime/`, `src/ftflow/api/{common,routes_chat,routes_projects,routes_ops,routes_data,routes_code,routes_models,routes_export,routes_playground,routes_distill,routes_doctor,routes_lifecycle,routes_settings}.py`, `web/src/lib/{chat,m1a_helpers,m1b_helpers,m1c_helpers,m1d_helpers,m1e_helpers,m2a_helpers,m2b_helpers,m2c_helpers}.ts`, `web/src/components/{ChatView,ChatDataUploadCard,ChatActionCards,DataLabPanel,SynthDataWizard,PublicDatasetPanel,DataReports,ModelConfigPanel,ModelCatalogModal,ModelPullCard,PlaygroundPanel,ExportDeployPanel,DevExportCard,HomeView,LogsPanel,DoctorPanel,SettingsPanel}.tsx`.
- **Environment:** If `~/.cache/uv` is unwritable, set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` (`AGENTS.md §1.1`).
- **Function limits (`AGENTS.md §4 #2`):** Every new or refactored function, method, helper, and route handler stays `<= 5` parameters (group options into dataclasses/Pydantic models) and `<= 50` lines.
- **Layer purity (`scripts/fitness_check.sh`):** Zero reverse imports in `src/ftflow/core/`, zero `supervisor` imports in `src/ftflow/deploy/`, zero `"llamafactory"`/`"unsloth"` literals in `src/ftflow/core/` outside `core/spec.py`.
- **Repo-verified compatibility locks (at `f23de11`):**
  1. `tests/test_agent_service.py:42-50, 82, 184-207, 330-331` stay green (`build_hash` ignores absent `core/vram.py`, `?tail=N` keeps returning `{"log": str}`, missing/escaping `run_dir` skips sampling).
  2. `tests/test_remote.py:107-121, 137-166, 819-851` stay green (`probe` accepts 4-field legacy output and preserves original 7 keys, `with_hardware=False` avoids polluting `lab.json`, unreachable without host key still exits `13`, `"/jobs/job-1/log?tail=10&x=1"` still exits `EXIT_CONFIG = 2`).
  3. `tests/test_api_targets.py` keeps **all existing assertions verbatim and passing** (including `:108-134` `test_target_deploy_returns_result` monkeypatching `remote.deploy` and asserting `seen["unit"] == "systemd"`, and omitting `Idempotency-Key` except `:126` and `:250`) — in Task 4, update ONLY all 5 `remote.probe` stubs at `:58, 73, 100, 169, 219` (the 3 `def` mock function signatures at `:73, 100, 219` and the 2 `lambda root, alias:` probe stubs at `:58, 169`) to accept `with_hardware: bool = False` (or `**_`). `tests/test_error_codes_contract.py:183, 192` stays green unmodified (already uses `lambda *a, **k:`). Existing target write routes MUST honor `Idempotency-Key` only optionally and keep `python`/`port`/`force`/`unit` kwargs flowing into `remote.deploy`.
  4. `web/scripts/check_m1b_onboarding.mjs:340-342, 374` keep all 6 existing `TopBar` nav labels and `useState<ActiveView>("home")`.
  5. `web/scripts/check_m1e_eval_export.mjs:238-256` & `web/scripts/check_m2c_chat.mjs:574-611` keep `<details className="card dev-tools">`, `<DevExportCard` count=2, `#step-1..5` order, `useEffect([selected])` -> `useEffect([view])` -> `pendingDeepLink` order, and exact JSX self-closing counts.
  6. `web/src/components/Icons.tsx` currently ends at `ShuffleIcon` (`:311-321`) with NO `ServerIcon`; Task 5 adds it.
- **Commit hygiene:** Explicit paths only (`git add <file>...`), never `git add -A`.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (VM baseline from `AGENTS.md §1.1`, 2026-12-27: 1359 passed, 2 known VM baseline failures + 1 timing flake passing solo, 1 skipped).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs && node web/scripts/check_m2c_chat.mjs && node web/scripts/check_m3a_cloud.mjs`.

## Review Focus

1. **`agent/service.py` pure stdlib, `build_hash`, read-only `/health`, `gpu.lock` `pass_fds` & `/telemetry` containment**: zero non-stdlib imports; `build_hash(root)` includes `../core/vram.py` when present; `_running_jobs_count` is read-only (never calls `list_jobs`); `start_job` persists validated relative `run_dir`, acquires non-blocking `<state_dir>/locks/gpu.lock` BEFORE opening `log_path` `"wb"` (`exclusive_gpu` default `True`), passes `pass_fds=(lock_fd,)` to `Popen` so the lock survives agent SIGTERM/restart/upgrade, atomically writes `gpu.owner` (`{"job_id", "pid"}`), closes parent `lock_fd` after `Popen` succeeds, guards `_PROCS`/`_JOB_LOCK_FDS` with `threading.Lock`, never unlinks `gpu.owner` in `serve()` `finally` while child PID is alive, and returns HTTP `409` `{error, code: 17, blocking_job_id}` (default `""` on contention before owner write); `max_bytes` clamped `1..LOG_TAIL_LIMIT`; UTF-8 multi-byte trimming + JSONL line trimming + `vram.json` `65536`-byte read wrapped in `try/except (OSError, json.JSONDecodeError)` returning `None`; segment-by-segment `not part.is_symlink()` on `workdir` and `log_path`. → **Task 1**.
2. **`deploy/remote.py` injection parity, exit-`255` host-key capture + `HashKnownHosts=no`, `pty.openpty()` bootstrap, `with_hardware` & atomic swap**: `parse_ssh_command` + `add_remote` enforce `user` `^[A-Za-z0-9_][A-Za-z0-9._-]{0,31}$`, `host` starting `[A-Za-z0-9]` unbracketed IPv6 only, `key` banning leading `-`/control/`\x00`/`".."`, and `parse_ssh_command` rejects duplicate `-p`/`-i`; `_ssh_options` adds `-o HashKnownHosts=no`; `_capture_host_key_entry` reads `tmp_known` BEFORE raising on non-zero exit (still exits `13` when empty); `bootstrap_public_key` pins host key FIRST, rejects symlinks on `~/.ftflow` and keypair (`0o700` dir, `0o077` umask, `ssh-keygen -y -f` if `.pub` missing), runs `pty.openpty()` + `Popen` with hardened SSH flags and single-send prompt state machine, validates single-line OpenSSH pubkey regex + precedence-safe POSIX shell snippet, scrubs password, verifies `BatchMode=yes` with `{**target, "key": str(priv_path)}` FIRST and only then atomically saves `key`; `probe(..., with_hardware=False)` accepts 4-field legacy output and skips `save_cache` setting `"hardware": None` on `except FtwError:` OR `profile.stale or profile.arch == "unknown"`; `agent_call` strict integer query allowlist; `deploy()` puts `running_jobs > 0` gate inside `remote.deploy()` via `DeployOptions` (fail-closed on `status()` `FtwError`), stages `src.new`, backs up/restores `$AGENT_LAUNCHER` and `$UNIT_PATH` with `[ ! -f ... ] || mv ...` guards, executes nesting-safe POSIX swap & rollback; `status()` attaches `local_build`/`drift`/`running_jobs` on all 3 return paths. → **Task 2**.
3. **Detached sync, `.part` telemetry refresh, trailing log drain, `evaluator.py` remote alias & acyclic wiring**: `sync_remote_job` / `sync_remote_jobs` validate `job.log_path`/`job.run_dir` containment, use non-blocking `remote_sync-{job_id}` flock, guard `run is None` on `offline >= 60s`, `"ab"` append (or `"wb"` reset on `truncated`, noting crash-duplicate window), atomic temp+`os.replace` for `vram.json` and `telemetry_cursor.json`, drain trailing log backlog before `_collect()` / `write_error_report()` / `on_terminal`, and inside `_collect()` refresh ONLY `vram.json`/`vram_samples.jsonl` via `.part` + manifest SHA-256 + `os.replace` before `remote.fetch_artifacts()`; `dispatch_train` sets `exclusive_gpu: True`; `evaluator._vram_pair` returns `(peak, None)` when remote job `remote.json` is missing/corrupt/invalid (never `"local"`); `daemon.py` & `api/app.py` `_pipeline_loop` wire `sync_remote_jobs(..., on_terminal=service.notify_job_terminal)` without breaking `fitness_check.sh`. → **Task 3**.
4. **`routes_targets.py` contracts, `SecretStr` safety, locking & optional-honored `Idempotency-Key`**: `TargetAddRequest` parity with `add_remote`; `POST /api/targets/parse`; `POST /api/targets/{alias}/bootstrap-key` wrapped in `with _target_lock(alias):`, validator rejecting `\r`/`\n`/`\x00`/empty without echoing password, scrubbing `exc.message`/`exc.hint`, returning HTTP `500` Problem without `logger.exception`/traceback on unexpected errors, `scrub_obj` on `200`, exempt from `jobs.db` idempotency store; `GET /api/targets` wraps `hardware.load_cached(alias)` in `try/except FtwError`, strips `key`, exposes `hardware`/`local_build`/`drift`; `POST /api/targets/{alias}/test` passes `with_hardware=True`; `POST /api/targets/{alias}/deploy` invokes `remote.deploy()` preserving `tests/test_api_targets.py:108-134`, attaches `body["running_jobs"]` explicitly on `409` `JSONResponse` (`code=6`, `EXIT_APPROVAL`); optional `Idempotency-Key` locks exact scopes `target:add:{alias}`, `target:remove:{alias}`, `target:deploy:{alias}`, replay shape (no `job_id`), and `jobs.idempotency_release` on `409`/`502`. → **Task 4**.
5. **Frontend `m3a_helpers.ts`, `ServerIcon`, 7th nav item, `TargetsPanel.tsx`, `App.tsx` mount replacement & `check_m3a_cloud.mjs`**: zero imports in `m3a_helpers.ts`; `import type` only in `api.ts`; standardized `formatTargetHardwareSummary` and `TargetDeployOptions` (optional/backward-compatible during Task 5); all 6 existing nav labels + `useState<ActiveView>("home")` intact; all 3 `renderRemoteTargetsCard()` mounts replaced while preserving `<details className="card dev-tools">`, `#step-1..5`, `pendingDeepLink` order, and JSX counts; `styles.css` appended after `:6202`; `check_m3a_cloud.mjs` narrows zero-`<a href>` scan to `TargetsPanel.tsx`, `TopBar.tsx`, and `Icons.tsx` (avoiding pre-existing `web/src/App.tsx:2006`); zero raw colors/`any`/`window.confirm`/bare `✓`/`✗`; all functions `<= 50` lines; all 12 `check_*.mjs` pass. → **Tasks 5, 6**.

---

### Task 1: `agent/service.py` Foundation — `build_hash`, Read-Only `/health`, Persisted `run_dir`, Cross-Restart `gpu.lock`, UTF-8/JSONL Offset Log & `/telemetry`

**Files:**
- Modify: `src/ftflow/agent/service.py:124-153, 259-358, 436-498, 585-688, 690-719`
- Modify: `tests/test_agent_service.py` (keep `:42-50`, `:82`, `:184-207`, `:330-331` green; add tests for `core/vram.py` build hash, read-only `/health` `build` & `running_jobs`, `run_dir` persistence + segment symlink escape guard, `gpu.lock` acquired before `log_path` `"wb"` + `pass_fds` surviving agent restart + `409`/`code=17`/`blocking_job_id` + `_STATE_LOCK`, `/log?offset=&max_bytes=` clamped `1..LOG_TAIL_LIMIT` + UTF-8 trimming + truncation reset, and `/telemetry` JSONL line trimming + oversized-line handling + non-atomic `vram.json` tolerance + symlink rejection)

**Interfaces & Exact Signatures:**
- `build_hash(root: Path) -> str` (keep signature; include `root.parent / "core" / "vram.py"` as key `"../core/vram.py"` when file exists).
- `_STATE_LOCK = threading.Lock()` (guards module-level `_PROCS` and `_JOB_LOCK_FDS`, ensuring close-once safety).
- `_running_jobs_count(state_dir: Path) -> int` (**strictly read-only — never calls `list_jobs`**: under `_STATE_LOCK` inspects `_PROCS` where `poll() is None`, plus read-only scan of `jobs/*.json` where `status == "running"` and `_pid_alive(pid)`, deduplicated by `job_id`, skipping corrupt files silently).
- `status_payload(state_dir: Path) -> dict[str, Any]` (adds `"running_jobs": int`).
- `class GpuBusyError(RuntimeError)` with attribute `blocking_job_id: str` (defaults to `""` when `gpu.owner` is absent/unreadable/mid-write).
- `_safe_run_dir(workdir: Path, run_relative: str) -> Path | None` (rejects absolute paths, `..`, any symlink segment under `workdir`, and resolved escapes outside `workdir.resolve()`).
- `_assert_no_symlink_segments(path: Path, base: Path) -> bool` (validates `not part.is_symlink()` on every path segment from `base` through leaf file, applied to `vram.json`, `vram_samples.jsonl`, and `log_path`).
- `_acquire_gpu_lock(state_dir: Path, job_id: str) -> int` (non-blocking `LOCK_EX | LOCK_NB` on `<state_dir>/locks/gpu.lock`) and `_write_gpu_owner_atomic(state_dir: Path, job_id: str, pid: int) -> None` (`mkstemp` + `os.replace` writing `{"job_id": job_id, "pid": pid}`).
- `start_job(state_dir: Path, spec: dict[str, Any]) -> dict[str, Any]` (persists validated relative `"run_dir"` in `jobs/<id>.json`; acquires `gpu.lock` **BEFORE** opening `log_path` with `"wb"` when `spec.get("exclusive_gpu", True)` is truthy; passes `pass_fds=(lock_fd,)` to `subprocess.Popen(..., close_fds=True, start_new_session=True, pass_fds=(lock_fd,))` mirroring `core/locks.py:53-55` & `supervisor/worker.py:59` so the kernel retains `gpu.lock` across agent restart/upgrade; atomically writes `gpu.owner` after `Popen` succeeds; closes parent's `lock_fd` copy right after `Popen` succeeds or fails; returns job payload).
- `_trim_incomplete_utf8(data: bytes) -> bytes` (pure-stdlib mirror of `src/ftflow/core/logs.py:17-40`).
- `read_log_chunk(state_dir: Path, job_id: str, *, offset: int = 0, max_bytes: int = LOG_TAIL_LIMIT) -> dict[str, Any]` (clamps `max_bytes` to `1..LOG_TAIL_LIMIT`; trims incomplete UTF-8 when `len(data) == max_bytes and start + len(data) < size`; returns `{"text": str, "next_offset": int, "size": int, "truncated": bool}`).
- `read_file_chunk(path: Path, workdir: Path, *, offset: int = 0, max_bytes: int = LOG_TAIL_LIMIT, line_mode: bool = False) -> dict[str, Any]` (containment + segment symlink check before opening; clamps `max_bytes` to `1..LOG_TAIL_LIMIT`; detects `size < offset` -> `truncated: True`, resets read from `0`; trims incomplete UTF-8; when `line_mode=True` and chunk is mid-file or lacks trailing `b"\n"`, trims back to last `b"\n"` — if a single line exceeds `max_bytes` with no `b"\n"`, emits `text=""`, keeps `next_offset=start`, and sets `"line_too_long": True`).
- `VRAM_JSON_MAX_BYTES = 65536`; reading `vram.json` checks containment + segment symlink + size `<= VRAM_JSON_MAX_BYTES` wrapped in `try/except (OSError, json.JSONDecodeError)` returning `None` (tolerates non-atomic writes from frozen `core/vram.py:141-143`).
- `job_telemetry(state_dir: Path, job_id: str, *, log_offset: int = 0, vram_offset: int = 0, max_bytes: int = LOG_TAIL_LIMIT) -> dict[str, Any]` -> `{"job": dict, "log": chunk, "vram": dict | None, "vram_samples": chunk}` (`line_mode=True` for `vram_samples.jsonl`).
- `_Handler.do_GET`:
  - `/health`, `/` -> add `"build"` and read-only `"running_jobs"`.
  - `/jobs/<id>/log` -> if `offset` present in query, return `{"log": chunk["text"], **chunk}`; else keep `{"log": read_log(state_dir, job_id, tail)}`.
  - `/jobs/<id>/telemetry` -> auth required; parse `log_offset`, `vram_offset`, `max_bytes` (clamped **`1..LOG_TAIL_LIMIT`**); return `404` when job missing, else `200 job_telemetry(...)`.
- `_Handler.do_POST`:
  - Catch `GpuBusyError as exc` -> `self._send(409, {"error": str(exc), "code": 17, "blocking_job_id": exc.blocking_job_id})`.
- `serve(...)`: do **NOT** unlink `gpu.owner` in `finally` while the child PID is still alive (only close any still-owned parent fds under `_STATE_LOCK`).

- [ ] **Step 1: Write failing tests in `tests/test_agent_service.py`**
  - Add `test_build_hash_tracks_sibling_vram_module` (temp `pkg/agent/service.py` + `pkg/core/vram.py`, assert hash changes when `vram.py` changes, and verify `pkg/agent` without `core/vram.py` stays deterministic).
  - Add `test_health_includes_build_and_readonly_running_jobs` (assert `build` matches, `running_jobs` tracks `0 -> 1 -> 0`, and unauth `GET /health` never mutates `jobs/*.json` mtime/contents).
  - Add `test_start_job_gpu_lock_conflict_preserves_log_and_survives_restart` (assert rejected `409` `code == 17` `blocking_job_id` never truncates existing `log_path`, `blocking_job_id == ""` when `gpu.owner` unreadable, `pass_fds` keeps `gpu.lock` held after parent agent process exits while child is alive, `serve()` `finally` keeps `gpu.owner` while child alive, and `exclusive_gpu=False` bypasses lock).
  - Add `test_start_job_persists_validated_run_dir_and_rejects_segment_symlink`.
  - Add `test_log_offset_utf8_trim_min_clamp_and_truncation_reset` (split multi-byte Chinese UTF-8 char across `max_bytes`, assert `next_offset` stops at char boundary; pass `max_bytes=0` and assert clamped `>= 1`; truncate file and assert `truncated is True`).
  - Add `test_telemetry_jsonl_line_trim_oversized_line_and_bad_vram_json` (split JSONL line across `max_bytes`, assert partial JSON never emitted and oversized line sets `line_too_long`; write truncated/corrupt `vram.json` and `>65536` bytes and assert `vram is None`; replace parent dir or leaf with symlink outside `workdir` and assert zero external leak).
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_agent_service.py -q`
- [ ] **Step 3: Implement changes in `src/ftflow/agent/service.py`** (keep pure stdlib; every helper `<= 50` lines and `<= 5` params).
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_agent_service.py -q && uv run ruff check src/ftflow/agent/service.py tests/test_agent_service.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/agent/service.py tests/test_agent_service.py`
  - `git commit -m "feat(agent): 扩展 vram 指纹、GPU 互斥锁、run_dir 持久化与增量遥测端点"`

---

### Task 2: `deploy/remote.py` — SSH Parse & Validation Parity, Host-Key Exit-`255` + `HashKnownHosts=no`, `pty.openpty()` Bootstrap, Opt-In Hardware Probe, Query Allowlist & Atomic Upgrade

**Files:**
- Modify: `src/ftflow/deploy/remote.py:71-75, 162-179, 308-328, 350-374, 460-493, 689-771, 862-889, 926-1025` (plus `DeployOptions`, `RunningJobsError`, `parse_ssh_command`, `_validate_remote_fields`, `bootstrap_public_key`, `_scrub_secret`, `_ensure_platform_keypair`, `_inject_pubkey_via_pty`, `job_telemetry`, atomic swap/backup/rollback helpers)
- Modify: `src/ftflow/cli/main.py:2119` (pass `with_hardware=True` in CLI `target test`)
- Modify: `tests/test_remote.py` (keep `:107-121`, `:137-166`, `:819-851` green; update `FakeRemote` ONLY as needed for `src.new` staging/swap/backup commands; add tests for `parse_ssh_command` + `add_remote` parity, `-o HashKnownHosts=no` + exit-`255` host-key extraction, `bootstrap_public_key` fake `pty.openpty` + `Popen` & single-prompt state machine & pubkey regex & symlink rejection & verify-before-persist & secret scrubbing, `probe` legacy 4-field + `with_hardware=True` gating, query allowlist + `job_telemetry`, `deploy` `DeployOptions` + `RunningJobsError` + fail-closed `status()` + `src.new` swap & launcher/unit rollback, and `status` 3-path `local_build`/`drift`/`running_jobs`)

**Interfaces & Exact Signatures:**
- `_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,31}$")`
- `_HOST_START_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.:-]{0,252}$")` (unbracketed IPv6 only, e.g. `2001:db8::1`; reject `[::1]`, whitespace, control chars).
- `_PUBKEY_RE = re.compile(r"^(?:ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521)|sk-ssh-ed25519@openssh\.com|sk-ecdsa-sha2-nistp256@openssh\.com) [A-Za-z0-9+/=]+(?: [^\r\n]*)?$")` (reject `\r`, `\n`, `\x00`).
- `_validate_remote_fields(host: str, user: str, key: str | None) -> None` (called by BOTH `parse_ssh_command` and `add_remote`; rejects leading `-`, control chars, `\x00`, and `".." in Path(key).parts`).
- `parse_ssh_command(raw: str) -> dict[str, Any]` -> `{"host", "user", "port", "key"}` (strict allowlist; rejects duplicate `-p` or `-i`, control chars, shell metachars `;`, `|`, `&`, `$`, `` ` ``, `<`, `>`, `'`, `"`, `\`, `(`, `)`, `{`, `}`, `[`, `]`, `-o`, `-L`, `-R`, `-D`, `-J`, `-F`, `--`, port outside `1..65535`, and invalid `user`/`host`/`key` via `_validate_remote_fields` with `FtwError(..., code=EXIT_CONFIG)`).
- `_ssh_options(accept_new: bool = False, *, known_hosts: Path | None = None) -> list[str]` (adds `-o HashKnownHosts=no` at least when `accept_new or known_hosts is not None` so Debian/Ubuntu `HashKnownHosts yes` never hides captured host key line from `_host_key_line`).
- `_capture_host_key_entry(target: dict[str, Any]) -> tuple[str, str]` (read `tmp_known` FIRST; if `line` and `fingerprint_of(line)` exist return `(fp, line)` even on non-zero `returncode` such as exit `255`; only raise `FtwError` with `_failure_code(message)` when `tmp_known` lacks a valid host-key line).
- `_scrub_secret(text: str, secret: str) -> str` (replaces non-empty `secret` with `"***"`).
- `_ensure_platform_keypair() -> tuple[Path, Path]` (`~/.ftflow` `mkdir(mode=0o700)` + `chmod 0o700`; reject symlinks on `~/.ftflow`, `id_ed25519`, and `id_ed25519.pub`; if private key exists and `.pub` missing, derive `.pub` via `ssh-keygen -y -f` `0o644`; run `ssh-keygen -t ed25519 -N "" -C ftflow` under `0o077` umask, enforcing `0o600` private / `0o644` `.pub`).
- `_inject_pubkey_via_pty(target: dict[str, Any], pubkey: str, password: str, *, timeout: int = PROBE_TIMEOUT) -> None`:
  - Uses `master_fd, slave_fd = pty.openpty()` + `subprocess.Popen(..., stdin=slave_fd, stdout=slave_fd, stderr=slave_fd, start_new_session=True, close_fds=True)` (close `slave_fd` immediately in parent, close `master_fd` in `finally`, `killpg`/reap child on timeout or abort; never use fork-based PTY in threaded workers).
  - Hardened SSH options: `-o BatchMode=no`, `-o NumberOfPasswordPrompts=1`, `-o GSSAPIAuthentication=no`, `-o HostbasedAuthentication=no`, `-o KbdInteractiveAuthentication=yes`, `-o PubkeyAuthentication=no`, `-o PreferredAuthentications=password,keyboard-interactive`, `-o ForwardAgent=no`, `-o ClearAllForwardings=yes`, `-o IdentitiesOnly=yes`, `-o ConnectTimeout=8`, `-o ControlMaster=no`, `-o StrictHostKeyChecking=yes`, `-o UserKnownHostsFile=<~/.ftflow/known_hosts>`.
  - Strict single-send prompt state machine: write password + `\n` at most **once** on password/passphrase prompt; abort fail-closed on `(yes/no)` / fingerprint prompt, OTP/2FA prompt, or any second password prompt.
  - Validates `pubkey` against `_PUBKEY_RE` (zero `\r`/`\n`/`\x00`), passes `PUB={shlex.quote(pubkey)};`, runs precedence-safe POSIX script:
    `umask 077 && mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh" && touch "$HOME/.ssh/authorized_keys" && chmod 600 "$HOME/.ssh/authorized_keys" && { grep -qxF -- "$PUB" "$HOME/.ssh/authorized_keys" || { [ -s "$HOME/.ssh/authorized_keys" ] && [ -n "$(tail -c1 "$HOME/.ssh/authorized_keys")" ] && printf '\n' >> "$HOME/.ssh/authorized_keys"; printf '%s\n' "$PUB" >> "$HOME/.ssh/authorized_keys"; }; }`
  - Password never enters argv/env/disk/logs; scrubs password from output/exceptions; drops local reference (noting Python `str` is immutable and cannot be zeroed in memory); documents `SSH_ASKPASS` fallback note for non-PTY/Windows.
- `bootstrap_public_key(root: Path, alias: str, password: str, *, accept_new_host_key: bool = False) -> dict[str, Any]` (calls `ensure_host_key` FIRST, ensures keypair, injects via `_inject_pubkey_via_pty`, verifies `BatchMode=yes` `ssh ... true` with `{**target, "key": str(priv_path)}` **FIRST**, and only AFTER verification passes atomically persists `"key"` in `remotes.json` `0o600`; returns `{"alias", "bootstrapped": True, "fingerprint"}`).
- `probe(root: Path, alias: str, *, with_hardware: bool = False) -> dict[str, Any]` (accepts BOTH legacy 4-field output `Linux|Python 3.12.3|/usr/bin/nvidia-smi|yes` and extended output; keeps existing 7 keys; adds `"containers": {"podman": bool, "docker": bool}` and `"disk_free_gb": int | None`; calls `hardware.collect_remote(alias, root)` ONLY when `with_hardware=True`; skips `hardware.save_cache(profile)` and sets `"hardware": None` on `except FtwError:` **OR** when `profile.stale or profile.arch == "unknown"` — explicitly noting `src/ftflow/core/hardware.py:281-290` catches `FtwError` internally and returns fallback `HardwareProfile(accelerator="cpu", arch="unknown", stale=True)`).
- `_validate_agent_query(query: str) -> None` (allows ONLY unique keys from `{"tail", "offset", "log_offset", "vram_offset", "max_bytes"}` with values matching `^[0-9]{1,9}$`; raises `FtwError(..., code=EXIT_CONFIG)` otherwise).
- `job_telemetry(target: dict[str, Any], job_id: str, *, log_offset: int = 0, vram_offset: int = 0, max_bytes: int = 200_000) -> dict[str, Any]`.
- `@dataclass(frozen=True) class DeployOptions`: `python: str | None = None`, `port: int = 0`, `force: bool = False`, `unit: str = "auto"`, `confirm_with_running_jobs: bool = False`.
- `class RunningJobsError(FtwError)` (`code=EXIT_APPROVAL`, attribute `running_jobs: int`).
- `deploy(root: Path, alias: str, options: DeployOptions | None = None, **legacy_kwargs: Any) -> dict[str, Any]` (`<= 5` params; accepts `options` or legacy kwargs `python`/`port`/`force`/`unit`/`confirm_with_running_jobs`, rejecting unknown keys; calls `status(root, alias)` and **fails closed** on `FtwError` `13`/`18`; raises `RunningJobsError` when `running_jobs > 0 and not opts.confirm_with_running_jobs`; checks `unchanged` fast-path before copying; clears staging `rm -rf "$AGENT_ROOT/src.new" && mkdir -p "$AGENT_ROOT/src.new" "$AGENT_ROOT/bin"`; validates `--version` via `PYTHONPATH="$AGENT_ROOT/src.new"`; stops old; backs up existing files via `{ [ ! -f "$AGENT_LAUNCHER" ] || mv "$AGENT_LAUNCHER" "$AGENT_LAUNCHER.old"; }` and when `mode == "systemd"` `{ [ ! -f "$UNIT_PATH" ] || mv "$UNIT_PATH" "$UNIT_PATH.old"; }` (constants at `remote.py:532, 569`); swaps via `rm -rf "$AGENT_ROOT/src.old" && { [ ! -d "$AGENT_ROOT/src" ] || mv "$AGENT_ROOT/src" "$AGENT_ROOT/src.old"; } && mv "$AGENT_ROOT/src.new" "$AGENT_ROOT/src"`; on `_wait_ready` failure rolls back via `rm -rf "$AGENT_ROOT/src.failed" && { [ ! -d "$AGENT_ROOT/src" ] || mv "$AGENT_ROOT/src" "$AGENT_ROOT/src.failed"; } && { [ ! -d "$AGENT_ROOT/src.old" ] || mv "$AGENT_ROOT/src.old" "$AGENT_ROOT/src"; }` and restores `{ [ ! -f "$AGENT_LAUNCHER.old" ] || mv "$AGENT_LAUNCHER.old" "$AGENT_LAUNCHER"; }` plus when `mode == "systemd"` `{ [ ! -f "$UNIT_PATH.old" ] || mv "$UNIT_PATH.old" "$UNIT_PATH"; }`).
- `status(root: Path, alias: str) -> dict[str, Any]` (attaches `"local_build": str`, `"drift": bool` (`False` when stopped), `"running_jobs": int` (`0` when stopped) on **ALL three return paths** `:872`, `:880`, `:888`).

- [ ] **Step 1: Write failing tests in `tests/test_remote.py`**
  - Add parametrized tests for `parse_ssh_command` and `add_remote` parity (valid AutoDL/RunPod/unbracketed IPv6/`-i` forms + rejected leading `-`, bracketed `[::1]`, duplicate `-p`/`-i`, metachars/options/control chars/ports/empty fields/`".." in Path(key).parts`).
  - Add `test_ssh_options_sets_hash_known_hosts_no`, `test_capture_host_key_returns_fingerprint_on_auth_exit_255`, and `test_capture_host_key_without_key_keeps_exit_13`.
  - Add `test_bootstrap_public_key_openpty_state_machine_verify_first_and_scrub` (verify `openpty` + `Popen` options, single password send, fail-closed on `(yes/no)` / OTP / second prompt, symlink rejection on `~/.ftflow` and keypair, missing `.pub` derivation via `ssh-keygen -y -f`, pubkey regex + POSIX snippet with `grep -qxF --` & trailing-newline guard, `BatchMode=yes` failure leaves `remotes.json` untouched, password scrubbed from output/exceptions).
  - Add `test_probe_legacy_4field_and_with_hardware_opt_in` (keeping `test_probe_parses_remote_output` untouched; verify `with_hardware=False` skips `collect_remote`, and `except FtwError:` OR `profile.stale or profile.arch == "unknown"` fallback from `src/ftflow/core/hardware.py:281-290` skips `save_cache` and sets `"hardware": None`).
  - Add `test_agent_call_allows_telemetry_query_and_blocks_unknown_keys` (keeping `test_agent_call_rejects_arbitrary_query` green).
  - Add `test_deploy_running_jobs_gate_fail_closed_and_atomic_rollback` (verify `RunningJobsError`, fail-closed on `status()` `13`/`18`, first-install missing `src`, `src.new` version mismatch abort before stop, and `_wait_ready` failure restoring `src.old` + launcher `.old` + systemd unit `.old`).
  - Add `test_status_exposes_fields_on_all_three_return_paths`.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_remote.py -q`
- [ ] **Step 3: Implement changes in `src/ftflow/deploy/remote.py`** (and pass `with_hardware=True` in `src/ftflow/cli/main.py` `target test` handler; update `FakeRemote` matching minimally for `src.new` staging/swap/backup).
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_remote.py -q && uv run ruff check src/ftflow/deploy/remote.py src/ftflow/cli/main.py tests/test_remote.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/deploy/remote.py src/ftflow/cli/main.py tests/test_remote.py`
  - `git commit -m "feat(deploy,remote): 支持 SSH 解析、指纹抓包修复、PTY 公钥引导与原子升级"`

---

### Task 3: Detached Telemetry Sync (`dispatch.py`), Remote Alias VRAM (`evaluator.py`) & Wiring (`daemon.py`, `api/app.py`)

**Files:**
- Modify: `src/ftflow/deploy/dispatch.py:108-133, 176-207, 390` (plus `sync_remote_job`, `sync_remote_jobs`, `_drain_trailing_log`, `_refresh_live_telemetry_artifacts`, `_validate_job_paths`, `_write_json_atomic`, cursor helpers)
- Modify: `src/ftflow/supervisor/monitor/evaluator.py:435-450` (`_job_target_alias` returning `None` for invalid/missing remote `remote.json`, never falling back to `"local"`, zero `deploy` import)
- Modify: `src/ftflow/supervisor/daemon.py:25-28, 402-415` (import `dispatch` directly; call `dispatch.sync_remote_jobs(root, on_terminal=service.notify_job_terminal)`)
- Modify: `src/ftflow/api/app.py:293-308` (call `await asyncio.to_thread(dispatch.sync_remote_jobs, root, on_terminal=service.notify_job_terminal)` inside `_pipeline_loop`)
- Create: `tests/test_remote_telemetry.py`
- Modify: `tests/test_monitor.py` (remote alias VRAM lookup + returning `(peak, None)` on missing/corrupt/invalid remote `remote.json`, `"local"` only for non-remote jobs), `tests/test_daemon.py` (verify `daemon.main` loop invokes `dispatch.sync_remote_jobs` safely)

**Interfaces & Exact Signatures:**
- `src/ftflow/deploy/dispatch.py`:
  - `_job_spec(...)` adds `"exclusive_gpu": True`.
  - `TELEMETRY_CURSOR_FILE = "telemetry_cursor.json"`, `TELEMETRY_MAX_BYTES = 200_000`, `LIVE_TELEMETRY_FILES = frozenset({"vram.json", "vram_samples.jsonl"})`, `MAX_DRAIN_CHUNKS = 32`.
  - `TerminalCallback = Callable[[Path, str], None]`.
  - `_validate_job_paths(root: Path, job: jobs.Job) -> tuple[Path, Path | None]` (validates `job.log_path` and `job.run_dir` resolve within workspace `root` before any write).
  - `_write_json_atomic(path: Path, payload: dict[str, Any]) -> None` (temp file + `fsync` + `os.replace`).
  - `_apply_delta_bytes(path: Path, text: str, *, truncated: bool) -> None` (`"wb"` if `truncated` else `"ab"`, creating parent dirs; document crash-duplicate window between `"ab"` append and `telemetry_cursor.json` `os.replace` — tail bytes may replay once on crash, zero data loss).
  - `_drain_trailing_log(root: Path, target: dict[str, Any], job: jobs.Job, cursor: dict[str, int]) -> None` (when remote `status != "running"` and `log["next_offset"] < log["size"]`, drains up to `MAX_DRAIN_CHUNKS` chunks or falls back to `remote.job_log(target, job.id, LOG_TAIL)` **before** `_collect()` / `write_error_report()` / `on_terminal`).
  - `_refresh_live_telemetry_artifacts(target: dict[str, Any], job_id: str, project_dir: Path, files: list[dict[str, Any]]) -> None` (inside `_collect()` **before** `remote.fetch_artifacts()`, refreshes ONLY `vram.json` and `vram_samples.jsonl` via `.part` temp download + manifest SHA-256 verification + atomic `os.replace`, preserving strict `"conflict"` rejection `EXIT_REMOTE_VERIFY = 18` for adapters/weights/other artifacts).
  - `sync_remote_job(root: Path, job: jobs.Job, *, on_terminal: TerminalCallback | None = None) -> dict[str, Any]` (non-blocking `locks.acquire(root, (f"remote_sync-{job.id}",))`; validates paths before writing; returns `{"job_id", "status": "skipped_locked" | "synced" | "offline" | "lost" | "collected"}`; guards `run is None` on `offline >= 60s`; handles `truncated` resetting offset `0`; atomically writes `vram.json` and `telemetry_cursor.json`; drains trailing log then calls `_collect` + `on_terminal` outside lock on remote exit).
  - `sync_remote_jobs(root: Path, *, on_terminal: TerminalCallback | None = None) -> dict[str, int]` (scans active jobs where `kind == REMOTE_KIND` and `status in ("running", "lost")`; catches per-job exceptions; returns `{"synced", "skipped_locked", "offline", "lost", "collected", "errors"}`).
- `src/ftflow/supervisor/monitor/evaluator.py:435-449`:
  - Helper `_job_target_alias(root: Path, job: jobs.Job) -> str | None` (matching `api/common.py:518-525`): if `job.kind.endswith(".remote")`, read `run_dir / "remote.json"` via stdlib `json`, return validated `alias` (matching `^[A-Za-z0-9._-]+$` and rejecting `"."`/`".."`) or `None` on missing/corrupt/invalid `remote.json`; return `"local"` ONLY for non-remote jobs.
  - `_vram_pair` returns `(peak, None)` when `_job_target_alias` returns `None` (**never** falls back to `"local"` for remote jobs).
- `src/ftflow/supervisor/daemon.py`:
  - `from ftflow.deploy import dispatch` (acyclic; passes `scripts/fitness_check.sh`).
  - In `main` loop between `service.reap(root)` and `monitor.poll(root)`, call `dispatch.sync_remote_jobs(root, on_terminal=service.notify_job_terminal)` inside `try/except Exception`.
- `src/ftflow/api/app.py`:
  - In `_pipeline_loop` before `pipelines.advance_pipelines`, call `await asyncio.to_thread(dispatch.sync_remote_jobs, root, on_terminal=service.notify_job_terminal)` inside `try/except asyncio.CancelledError: raise` + `except Exception`.

- [ ] **Step 1: Write failing tests in `tests/test_remote_telemetry.py`, `tests/test_monitor.py`, and `tests/test_daemon.py`**
  - Cover `remote_sync-{job_id}` non-blocking skip, path containment rejection, delta `"ab"` append across two ticks, `truncated=True` rewrite + offset reset, atomic `vram.json` write, `60s` offline -> `lost` (keeping GPU lock and guarding `run is None`), remote exit draining trailing log backlog before `_collect` + `write_error_report`, `_collect()` `.part` SHA-256 refresh preventing `conflict` (18) on live `vram.json`/`vram_samples.jsonl` while keeping `conflict` on adapter files, `on_terminal` invocation, `dispatch_train` setting `exclusive_gpu: True`, `evaluator._vram_pair` returning `(peak, None)` on invalid/missing remote `remote.json` vs `"local"` for non-remote jobs, and `daemon.py` / `api/app.py` wiring calling `sync_remote_jobs`.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_remote_telemetry.py tests/test_monitor.py tests/test_daemon.py -q`
- [ ] **Step 3: Implement `dispatch.py`, `evaluator.py`, `daemon.py`, and `api/app.py`**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_remote_telemetry.py tests/test_monitor.py tests/test_daemon.py tests/test_api_monitoring.py -q && uv run ruff check src/ftflow/deploy/dispatch.py src/ftflow/supervisor/monitor/evaluator.py src/ftflow/supervisor/daemon.py src/ftflow/api/app.py tests/test_remote_telemetry.py tests/test_monitor.py tests/test_daemon.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/deploy/dispatch.py src/ftflow/supervisor/monitor/evaluator.py src/ftflow/supervisor/daemon.py src/ftflow/api/app.py tests/test_remote_telemetry.py tests/test_monitor.py tests/test_daemon.py`
  - `git commit -m "feat(dispatch,monitor): 接入 detached 远端遥测增量拉取、远端 VRAM 与终态回收"`

---

### Task 4: `api/routes_targets.py` — Parity Validation, `/parse`, Locked & Scrubbed `/bootstrap-key`, Enriched List, Running-Jobs Gate & Optional `Idempotency-Key`

**Files:**
- Modify: `src/ftflow/api/routes_targets.py:1-142`
- Modify: `tests/test_api_targets.py` (update **ONLY** the 3 `remote.probe` mock function signatures at `:73, 100, 219` — plus the 2 `lambda root, alias:` probe stubs at `:58, 169` — to accept `with_hardware: bool = False` (or `**_`), keeping **all existing assertions verbatim and passing**, including `:108-134` `test_target_deploy_returns_result` and optional-honored `Idempotency-Key`; add tests for `TargetAddRequest` parity, `/parse`, `/bootstrap-key` lock + control-char `422` + `SecretStr` safety + unexpected `Exception` `500` with zero traceback/password log + `18`/`13`/`200`, enriched `GET /targets` stripping `key` + `hardware` `FtwError` fallback + `local_build`/`drift`, `/test` passing `with_hardware=True`, `/deploy` `409` `code=6` + `running_jobs` body on `RunningJobsError` vs `202` with `confirm_with_running_jobs=True` + fail-closed `status()`, and exact `Idempotency-Key` scopes/replay/`409`/release on `409`/`502`)

**Interfaces & Exact Signatures:**
- `TargetAddRequest(BaseModel)`: tighten `user` pattern to `r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,31}$"`, add validators on `host` (starts `[A-Za-z0-9]`, zero whitespace/control chars, unbracketed IPv6 only) and `key` (reject leading `-`, control chars, `\x00`, `".." in Path(key).parts`).
- `TargetParseRequest(BaseModel)`: `command: str = Field(min_length=1, max_length=1024)`.
- `TargetBootstrapKeyRequest(BaseModel)`: `password: SecretStr = Field(min_length=1, max_length=1024)` with field validator rejecting empty string and `\r`/`\n`/`\x00` **WITHOUT interpolating the password value into the error message**; `accept_new_host_key: bool = False`.
- `TargetDeployRequest(BaseModel)`: keep `python`, `port`, `force`, `unit`; add `confirm_with_running_jobs: bool = False`.
- Routes:
  - `GET /api/targets` -> `{"targets": [...], "count": int, "local_build": str}` (each row strips `"key"`, wraps `hardware.load_cached(alias)` in `try/except FtwError` defaulting to `None`, adds `"drift": bool` when cached `build` present).
  - `POST /api/targets/parse` -> `200 {"host", "user", "port", "key"}` or `422` Problem (`code=EXIT_CONFIG`).
  - `POST /api/targets/{alias}/test` -> passes `with_hardware=True` to `remote.probe(root, alias, with_hardware=True)`.
  - `POST /api/targets/{alias}/bootstrap-key` -> wrapped in `with _target_lock(alias):`; exempt from `jobs.db` idempotency store; scrubs `secret` from `exc.message`/`exc.hint` before calling `target_failure`; catches unexpected `Exception` WITHOUT `logger.exception`/traceback/password returning HTTP `500` Problem Details; wraps `200` result in `scrub_obj(root, result)` -> `{"alias", "bootstrapped": True, "fingerprint", "cli"}`.
  - `POST /api/targets/{alias}/deploy` -> delegates `running_jobs > 0` check to `remote.deploy()` (passing `python`, `port`, `force`, `unit`, and `confirm_with_running_jobs=True` when set, preserving `tests/test_api_targets.py:108-134` unmodified); catches `remote.RunningJobsError` and builds HTTP `409` `JSONResponse` using `problem_body(...)` with explicit `body["running_jobs"] = exc.running_jobs` (since `problem_response()` `api/common.py:238-253` has no `running_jobs` kwarg); `status()` `FtwError` (`13`/`18`) fails closed via `target_failure`.
  - Existing write routes (`POST /api/targets`, `DELETE /api/targets/{alias}`, `POST /api/targets/{alias}/deploy`): optional-honored `Idempotency-Key` via `idempotent_lookup` / `jobs.idempotency_claim` with exact scopes `target:add:{alias}`, `target:remove:{alias}`, `target:deploy:{alias}`; replay returns same JSON shape (no `job_id`); calls `jobs.idempotency_release(root, scope, key)` on `409` (`code=6`) / `502`; omitting header preserves legacy behavior.

- [ ] **Step 1: Write failing tests in `tests/test_api_targets.py`**
  - Update **ONLY** the 3 `remote.probe` mock function signatures at `:73, 100, 219` (plus the 2 `lambda root, alias:` probe stubs at `:58, 169`) to accept `with_hardware: bool = False` (or `**_`), keeping **all existing assertions verbatim and passing** (including `:108-134` and omitted `Idempotency-Key`).
  - Test `TargetAddRequest` rejecting leading `-` in `user`/`key`, bracketed `[::1]`, and `".."` in `key`.
  - Test `POST /api/targets/parse` (valid + rejected `-o ProxyCommand`/duplicate `-p`/metachars/`422`).
  - Test `POST /api/targets/{alias}/bootstrap-key` (`_target_lock` serialization, `200` scrubbed without password/key echo, `\r`/`\n`/`\x00` `422` without echoing secret, scrubbed `exc.message`/`exc.hint`, unexpected `Exception` returning `500` with zero traceback/secret logged, exit `18` / exit `13`).
  - Test `GET /api/targets` includes `local_build`, `hardware` `FtwError` fallback, `drift`, and strips `key`.
  - Test `POST /api/targets/{alias}/test` passes `with_hardware=True`.
  - Test `POST /api/targets/{alias}/deploy` returns `409` with `code == 6` and `body["running_jobs"] == 1` when `RunningJobsError` raised, `202` when `confirm_with_running_jobs=True`, and `502` when `status()` fails closed.
  - Test optional `Idempotency-Key` exact scopes, replay shape (no `job_id`), same-key-different-body `409`, and `idempotency_release` on `409` (`code=6`) / `502`.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_api_targets.py tests/test_error_codes_contract.py -q`
- [ ] **Step 3: Implement `src/ftflow/api/routes_targets.py`** (keep handlers `<= 50` lines and `<= 5` params).
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_api_targets.py tests/test_error_codes_contract.py -q && uv run ruff check src/ftflow/api/routes_targets.py tests/test_api_targets.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/api/routes_targets.py tests/test_api_targets.py`
  - `git commit -m "feat(api,targets): 新增 SSH 解析与公钥引导接口、升级确认门及可选幂等"`

---

### Task 5: Frontend `m3a_helpers.ts`, `api.ts`, `ServerIcon`, `TopBar.tsx` 7th Nav Item & `TargetsPanel.tsx`

**Files:**
- Create: `web/src/lib/m3a_helpers.ts` (zero `import` / `export ... from`, Node 22 erasable TS only)
- Modify: `web/src/lib/api.ts:2104-2245` (`import type` only for helper types; add `parseTargetSshCommand`, `bootstrapTargetKey`, `TargetDeployOptions`, extend `Target`/`TargetProbe`/`TargetStatus`/`fetchTargets`/`deployTarget`)
- Modify: `web/src/components/Icons.tsx:311-324` (add `ServerIcon`)
- Modify: `web/src/components/TopBar.tsx:1-64` (add `"targets"` to `ActiveView`, 7th nav item `{ id: "targets", label: "算力与云卡" }`, `renderNavIcon` branch; keep all 6 existing labels intact)
- Create: `web/src/components/TargetsPanel.tsx` (every function `<= 50` lines, `<= 5` params)

**Interfaces & Exact Rules:**
- `web/src/lib/m3a_helpers.ts` (zero imports):
  - `validateAlias(raw: string): string | null`, `validatePort(raw: string): number | null`, `looksLikeSshCommand(raw: string): boolean`.
  - `classifyTargetFailure(error: unknown): { kind: "host_key_unconfirmed" | "host_key_mismatch" | "running_jobs_confirm" | "unreachable" | "other"; detail: string; hint: string | null }`.
  - `formatTargetHardwareSummary(hw: TargetHardwareLike | null | undefined): string`, `shouldShowDriftBanner(status: { running?: boolean; drift?: boolean } | null | undefined): boolean`, `isPasswordBootstrapAllowed(state: { hasKey: boolean; fingerprintConfirmed: boolean; acceptNewChecked: boolean }): boolean`.
- `web/src/lib/api.ts`:
  - Types: `ParsedSshCommand`, `TargetContainers`, `TargetHardwareSummary`, `TargetBootstrapResult`, `TargetDeployOptions`; extend `Target` (`hardware?`, `drift?`, `local_build?`), `TargetProbe` (`containers?`, `disk_free_gb?`, `hardware?`), `TargetStatus` (`local_build?`, `drift?`, `running_jobs?`).
  - Keep `fetchTargets(token)` returning `Target[]` (backward-compatible) and add `fetchTargetsOverview(token): Promise<{ targets: Target[]; localBuild: string | null }>`.
  - Add `parseTargetSshCommand(token, command)`, `bootstrapTargetKey(token, alias, payload)`; extend `deployTarget` options using `TargetDeployOptions` with optional `confirmWithRunningJobs?: boolean` (backward-compatible during Task 5 before Task 6 removes `renderRemoteTargetsCard()` at `web/src/App.tsx:1284`).
- `web/src/components/TargetsPanel.tsx`:
  - Cloud onboarding wizard: paste SSH command -> auto-parse fill (`alias`, `host`, `user`, `port`) -> register -> test & visual host-key fingerprint confirmation (pending confirms retry with `accept_new_host_key=true`, mismatch shows hard stop without retry) -> auth mode toggle (one-time password pubkey bootstrap clearing password state immediately after submit/error vs local key path) -> GPU/VRAM/CUDA/disk/`podman`/`docker` readiness card -> agent status & drift banner (inline confirm before upgrading when `drift` or `running_jobs > 0` / HTTP `409` `code=6`) -> target table with inline two-step remove confirmation.
  - Hygiene: zero `window.confirm`/`alert`/`prompt`, zero `#hex`/`rgb()`/`rgba()`/`hsl()` (raw source including comments), zero TS `any`, zero `dangerouslySetInnerHTML`, zero `<a href>`, zero `new EventSource`, zero bare `✓`/`✗`.

- [ ] **Step 1: Create `web/src/lib/m3a_helpers.ts` and extend `web/src/lib/api.ts`, `Icons.tsx`, `TopBar.tsx`**
- [ ] **Step 2: Create `web/src/components/TargetsPanel.tsx`**
- [ ] **Step 3: Verify build and existing checks**
  - `pnpm -C web build && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs`
- [ ] **Step 4: Commit**
  - `git add web/src/lib/m3a_helpers.ts web/src/lib/api.ts web/src/components/Icons.tsx web/src/components/TopBar.tsx web/src/components/TargetsPanel.tsx`
  - `git commit -m "feat(web,targets): 新增算力与云卡一级导航、m3a_helpers 与 TargetsPanel 向导"`

---

### Task 6: `App.tsx` Mount Replacement, `.cloud-m3a-*` Theme Tokens & `web/scripts/check_m3a_cloud.mjs`

**Files:**
- Modify: `web/src/App.tsx` (mount `<TargetsPanel />` under `case "targets":` in `renderActiveView()` `:2438-2504`; replace 3 duplicated `renderRemoteTargetsCard()` mounts at `:1936`, `:1979`, `:2249` with compact `<button type="button" onClick={() => setView("targets")}>去算力与云卡配置</button>` pointers; delete unused `renderRemoteTargetsCard()` `:1316-1436` and dead `targetForm`/target handlers; preserve `useState<ActiveView>("home")` `:393`, `<details className="card dev-tools">` `:1930-1938`, `#step-1..5` order, `useEffect([selected])` -> `useEffect([view])` -> `pendingDeepLink` order, and all JSX self-closing counts)
- Modify: `web/src/styles.css` (append `.cloud-m3a-*` styles after EOF `:6202` using CSS theme tokens only — zero raw color literals)
- Create: `web/scripts/check_m3a_cloud.mjs` (12th frontend check script)

**Interfaces & Exact Rules:**
- `web/src/App.tsx`:
  - Keep `targets` list state loaded (used by `renderTargetPicker()` `:1438` and `DoctorPanel` `targetOptions` `:2483`). Pass `onTargetsChanged={() => void refreshTargets()}` (or `refresh`) into `<TargetsPanel />` so adding/bootstrapping/removing a target refreshes pickers immediately.
  - Keep `handleChildAuthError` wired to `<TargetsPanel onAuthError={handleChildAuthError} />`.
- `web/scripts/check_m3a_cloud.mjs`:
  - Imports & runtime-tests `m3a_helpers.ts` (`validateAlias`, `validatePort`, `looksLikeSshCommand`, `classifyTargetFailure` for `18` pending vs mismatch / `6` running jobs / `13` unreachable, `formatTargetHardwareSummary`, `shouldShowDriftBanner`, `isPasswordBootstrapAllowed`).
  - Asserts `m3a_helpers.ts` has zero `import` / `export ... from`.
  - Asserts `TopBar.tsx` defines `"targets"` and `"算力与云卡"` while keeping all 6 prior labels, and `Icons.tsx` exports `ServerIcon`.
  - Scans `TargetsPanel.tsx`, `TopBar.tsx`, and `Icons.tsx` for zero `<a href>`, zero `confirm|alert|prompt`, zero `#hex`/`rgb`/`rgba`/`hsl` (raw content), zero TS `any`, zero `dangerouslySetInnerHTML`, zero `new EventSource`, zero bare `✓`/`✗` (do NOT scan `App.tsx` for `<a href>` due to pre-existing `web/src/App.tsx:2006` `<a href={`#step-${item.number}`}>`).
  - Asserts `App.tsx` mounts exactly 1 `<TargetsPanel`, zero `renderRemoteTargetsCard`, retains `dev-tools` `<details>` pointer to `"targets"`, and preserves `pendingDeepLink` ordering and existing JSX counts.
  - Asserts `styles.css` defines every `.cloud-m3a-*` class referenced in `TargetsPanel.tsx` using zero raw color literals.
  - Asserts `api.ts` exports `parseTargetSshCommand`, `bootstrapTargetKey`, `TargetDeployOptions`, and supports `confirmWithRunningJobs`.

- [ ] **Step 1: Update `web/src/App.tsx` and append `.cloud-m3a-*` styles to `web/src/styles.css`**
- [ ] **Step 2: Create `web/scripts/check_m3a_cloud.mjs`**
- [ ] **Step 3: Run full Frontend Gate (build + all 12 check scripts)**
  - `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs && node web/scripts/check_m2c_chat.mjs && node web/scripts/check_m3a_cloud.mjs`
- [ ] **Step 4: Run full Backend Gate**
  - `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add web/src/App.tsx web/src/styles.css web/scripts/check_m3a_cloud.mjs`
  - `git commit -m "feat(web,targets): 接入算力与云卡视图、主题令牌样式与 check_m3a_cloud 自检"`
