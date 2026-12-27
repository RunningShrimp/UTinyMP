# M3-A Cloud Target Onboarding, Pubkey Bootstrap, Atomic Upgrade & Detached Telemetry Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M3-A (`REQ-CLOUD-001`, `REQ-CLOUD-003`): stdlib-only `agent/service.py` foundation (`build_hash` covering `core/vram.py`, `/health` `build` + `running_jobs`, persisted validated relative `run_dir`, non-blocking `<state_dir>/locks/gpu.lock` returning HTTP `409` `code=17`, `/log?offset=&max_bytes=` and `/telemetry` with containment/symlink checks and truncation reset); `deploy/remote.py` (`parse_ssh_command`, `_capture_host_key_entry` reading `tmp_known` before raising on exit `255`, stdlib `pty` `bootstrap_public_key` with host-key-first pinning and secret scrubbing, backward-compatible `probe` with `containers`/`disk_free_gb`/`hardware`, strict integer query allowlist + `job_telemetry`, atomic `src.new` -> `src` upgrade with `src.old` rollback, `status` `local_build`/`drift`/`running_jobs`); `deploy/dispatch.py` detached sync (`sync_remote_job`, `sync_remote_jobs`, `remote_sync-{job_id}` flock, `"ab"` delta append + truncation reset, atomic `vram.json` & cursor, `60s` `lost`, auto-`_collect` + `on_terminal` callback, `exclusive_gpu: True`), `evaluator.py:_vram_pair` reading `remote.json` alias via stdlib JSON (zero `supervisor -> deploy` import), acyclic wiring in `daemon.py` & `api/app.py` `_pipeline_loop`; `api/routes_targets.py` (`POST /api/targets/parse`, `POST /api/targets/{alias}/bootstrap-key` with `SecretStr`, enriched `GET /api/targets`, `confirm_with_running_jobs` returning HTTP `409` `code=6`, optional-honored `Idempotency-Key` on existing write routes); and frontend `m3a_helpers.ts`, `api.ts`, `ServerIcon`, 7th `TopBar` item `"targets"` (`"算力与云卡"`), `TargetsPanel.tsx`, `App.tsx` replacing 3 `renderRemoteTargetsCard()` mounts cleanly, token-only `.cloud-m3a-*` CSS, and 12th check script `web/scripts/check_m3a_cloud.mjs`.

**Architecture:** Strictly obey `AGENTS.md §2.1–§2.6`, `§3.1`, `§3.4 #4`, `§4 #2–#5/#8/#11`, and `scripts/fitness_check.sh`:
- `src/ftflow/agent/service.py` stays 100% Python stdlib (zero `pydantic`/`fastapi`/`paramiko`); `core/vram.py` stays frozen and is loaded by file path (`:219-232`).
- `src/ftflow/deploy/remote.py` keeps OpenSSH `BatchMode=yes` / `ControlMaster` / `~/.ftflow/known_hosts` as the sole steady-state transport; password is only accepted transiently via stdlib `pty` to inject `~/.ftflow/id_ed25519.pub` and is scrubbed from every stderr/stdout/exception path.
- `src/ftflow/deploy/dispatch.py` imports zero `supervisor`/`api` modules (`on_terminal` callback injected by `daemon.py` and `api/app.py`). `src/ftflow/supervisor/daemon.py` imports `dispatch` directly (already established pattern from `src/ftflow/supervisor/worker.py:26`; passes `scripts/fitness_check.sh`). `src/ftflow/supervisor/monitor/evaluator.py` reads `run_dir/remote.json` with stdlib `json` instead of importing `deploy`.
- `src/ftflow/api/routes_targets.py` honors optional `Idempotency-Key` on existing write routes so all pre-existing tests omitting the header stay green, while exempting read-only `/parse`, `/test`, and secret-bearing `/bootstrap-key`.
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
  2. `tests/test_remote.py:107-121, 137-166, 819-851` stay green (`probe` preserves original 7 keys, unreachable without host key still exits `13`, `"/jobs/job-1/log?tail=10&x=1"` still exits `EXIT_CONFIG = 2`).
  3. `tests/test_api_targets.py` (where only `:126` and `:250` send `Idempotency-Key`) and `tests/test_error_codes_contract.py:183, 192` stay green unmodified — existing target write routes MUST honor `Idempotency-Key` only optionally.
  4. `web/scripts/check_m1b_onboarding.mjs:340-342, 374` keep all 6 existing `TopBar` nav labels and `useState<ActiveView>("home")`.
  5. `web/scripts/check_m1e_eval_export.mjs:238-256` & `web/scripts/check_m2c_chat.mjs:574-611` keep `<details className="card dev-tools">`, `<DevExportCard` count=2, `#step-1..5` order, `useEffect([selected])` -> `useEffect([view])` -> `pendingDeepLink` order, and exact JSX self-closing counts.
  6. `web/src/components/Icons.tsx` currently ends at `ShuffleIcon` (`:311-321`) with NO `ServerIcon`; Task 5 adds it.
- **Commit hygiene:** Explicit paths only (`git add <file>...`), never `git add -A`.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (VM baseline from `AGENTS.md §1.1`, 2026-12-27: 1359 passed, 2 known VM baseline failures + 1 timing flake passing solo, 1 skipped).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs && node web/scripts/check_m2c_chat.mjs && node web/scripts/check_m3a_cloud.mjs`.

## Review Focus

1. **`agent/service.py` pure stdlib, `build_hash`, `gpu.lock` & `/telemetry` containment**: zero non-stdlib imports; `build_hash(root)` includes `../core/vram.py` when present; `/health` exposes `build` + `running_jobs`; `start_job` persists validated relative `run_dir`, acquires non-blocking `<state_dir>/locks/gpu.lock` (`exclusive_gpu` default `True`), keeps fd in `_JOB_LOCK_FDS`, releases on stop/reap/error/shutdown, returns HTTP `409` `{error, code: 17, blocking_job_id}`; `/log` supports both `?tail=N` (unchanged shape) and `?offset=N&max_bytes=M`; `/telemetry` enforces containment + symlink rejection and reports `truncated: true` when `size < offset`. → **Task 1**.
2. **`deploy/remote.py` parse security, exit-`255` host-key capture, PTY password scrub, atomic swap & drift**: `parse_ssh_command` blocks control chars, shell metachars, `-o ProxyCommand`, `-L`, `-R`, empty host/user, bad port (`EXIT_CONFIG`); `_capture_host_key_entry` reads `tmp_known` BEFORE raising on non-zero exit (still exits `13` when empty); `bootstrap_public_key` pins host key FIRST (never `StrictHostKeyChecking=no`), uses `0o600` `~/.ftflow/id_ed25519`, runs stdlib `pty`, scrubs password from stderr/stdout/exceptions, saves `key`, verifies `BatchMode=yes`; `probe()` keeps legacy keys + adds `containers`/`disk_free_gb`/`hardware`; `agent_call` strict integer query allowlist; `deploy()` stages to `src.new`, validates `--version`, stops old, atomically swaps `src` -> `src.old` / `src.new` -> `src` with rollback on failure. → **Task 2**.
3. **Detached sync, lock safety, truncation, `evaluator.py` remote alias & acyclic wiring**: `sync_remote_job` / `sync_remote_jobs` use non-blocking `remote_sync-{job_id}` flock, `"ab"` append (or `"wb"` reset on `truncated`), atomic temp+`os.replace` for `vram.json` and `telemetry_cursor.json`, `60s` offline -> `_mark_lost`, auto-`_collect()` + `on_terminal` callback; `dispatch_train` sets `exclusive_gpu: True`; `evaluator._vram_pair` reads `alias` from `run_dir/remote.json` via stdlib JSON (zero `deploy` import); `daemon.py` & `api/app.py` `_pipeline_loop` wire `sync_remote_jobs(..., on_terminal=service.notify_job_terminal)` without breaking `fitness_check.sh`. → **Task 3**.
4. **`routes_targets.py` contracts, `SecretStr` safety & optional-honored `Idempotency-Key`**: `POST /api/targets/parse`; `POST /api/targets/{alias}/bootstrap-key` (`SecretStr`, never echoed or persisted in `jobs.db` idempotency store); `GET /api/targets` strips `key`, exposes `hardware`, `local_build`, `drift`; `POST /api/targets/{alias}/deploy` returns HTTP `409` `code=6` (`EXIT_APPROVAL`) when `running_jobs > 0` and unconfirmed; existing target write routes honor `Idempotency-Key` optionally so legacy tests stay green. → **Task 4**.
5. **Frontend `m3a_helpers.ts`, `ServerIcon`, 7th nav item, `TargetsPanel.tsx`, `App.tsx` clean swap & `check_m3a_cloud.mjs`**: zero imports in `m3a_helpers.ts`; `import type` only in `api.ts`; all 6 existing nav labels + `useState<ActiveView>("home")` intact; 3 `renderRemoteTargetsCard()` mounts replaced cleanly while preserving `<details className="card dev-tools">`, `#step-1..5`, `pendingDeepLink` order, and JSX counts; zero raw colors/`any`/`<a href>`/`window.confirm`/bare `✓`/`✗`; all functions `<= 50` lines; all 12 `check_*.mjs` pass. → **Tasks 5, 6**.

---

### Task 1: `agent/service.py` Foundation — `build_hash`, `/health`, Persisted `run_dir`, `gpu.lock`, Offset Log & `/telemetry`

**Files:**
- Modify: `src/ftflow/agent/service.py:124-153, 259-358, 436-498, 585-688, 690-719`
- Modify: `tests/test_agent_service.py` (keep `:42-50`, `:82`, `:184-207`, `:330-331` green; add tests for `core/vram.py` build hash, `/health` `build` & `running_jobs`, `run_dir` persistence + symlink escape guard, `gpu.lock` `409`/`code=17`/`blocking_job_id` + release on stop/reap/error, `/log?offset=&max_bytes=` truncation reset, and `/telemetry` auth + payload + symlink rejection)

**Interfaces & Exact Signatures:**
- `build_hash(root: Path) -> str` (keep signature; include `root.parent / "core" / "vram.py"` as key `"../core/vram.py"` when file exists).
- `_running_jobs_count(state_dir: Path) -> int` (counts `status == "running"` across `list_jobs(state_dir)`).
- `status_payload(state_dir: Path) -> dict[str, Any]` (adds `"running_jobs": int`).
- `class GpuBusyError(RuntimeError)` with attribute `blocking_job_id: str`.
- `_safe_run_dir(workdir: Path, run_relative: str) -> Path | None` (rejects absolute paths, `..`, symlinks, and resolved escapes outside `workdir.resolve()`).
- `_acquire_gpu_lock(state_dir: Path, job_id: str) -> int` and `_release_gpu_lock(state_dir: Path, job_id: str) -> None` (flock `<state_dir>/locks/gpu.lock` with `LOCK_EX | LOCK_NB`; store fd in module dict `_JOB_LOCK_FDS: dict[str, int]`; write/clear `<state_dir>/locks/gpu.owner`).
- `start_job(state_dir: Path, spec: dict[str, Any]) -> dict[str, Any]` (persists validated relative `"run_dir"` in `jobs/<id>.json`; acquires `gpu.lock` when `spec.get("exclusive_gpu", True)` is truthy; releases fd on spawn error; returns job payload).
- `read_log_chunk(state_dir: Path, job_id: str, *, offset: int = 0, max_bytes: int = LOG_TAIL_LIMIT) -> dict[str, Any]` -> `{"text": str, "next_offset": int, "size": int, "truncated": bool}`.
- `read_file_chunk(path: Path, workdir: Path, *, offset: int = 0, max_bytes: int = LOG_TAIL_LIMIT) -> dict[str, Any]` (containment + symlink-chain check before opening; detects `size < offset` -> `truncated: True`, resets read from `0`).
- `job_telemetry(state_dir: Path, job_id: str, *, log_offset: int = 0, vram_offset: int = 0, max_bytes: int = LOG_TAIL_LIMIT) -> dict[str, Any]` -> `{"job": dict, "log": chunk, "vram": dict | None, "vram_samples": chunk}`.
- `_Handler.do_GET`:
  - `/health`, `/` -> add `"build"` and `"running_jobs"`.
  - `/jobs/<id>/log` -> if `offset` present in query, return `{"log": chunk["text"], **chunk}`; else keep `{"log": read_log(state_dir, job_id, tail)}`.
  - `/jobs/<id>/telemetry` -> auth required; parse `log_offset`, `vram_offset`, `max_bytes` (clamped `0..LOG_TAIL_LIMIT`); return `404` when job missing, else `200 job_telemetry(...)`.
- `_Handler.do_POST`:
  - Catch `GpuBusyError as exc` -> `self._send(409, {"error": str(exc), "code": 17, "blocking_job_id": exc.blocking_job_id})`.
- `serve(...)`: release remaining fds in `_JOB_LOCK_FDS` inside `finally`.

- [ ] **Step 1: Write failing tests in `tests/test_agent_service.py`**
  - Add `test_build_hash_tracks_sibling_vram_module` (create temp `pkg/agent/service.py` and `pkg/core/vram.py`, assert hash changes when `vram.py` changes, and verify `pkg/agent` without `core/vram.py` stays deterministic).
  - Add `test_health_includes_build_and_running_jobs` (spawn real `agent_server` fixture, assert `build` matches and `running_jobs` increments `0 -> 1 -> 0`).
  - Add `test_start_job_gpu_lock_conflict_returns_409` (two HTTP `POST /jobs` with default `exclusive_gpu`, assert second returns HTTP `409`, `code == 17`, `blocking_job_id == first_id`, and succeeds after first stops; also assert `exclusive_gpu=False` bypasses lock).
  - Add `test_start_job_persists_validated_run_dir_and_rejects_escape`.
  - Add `test_log_offset_and_truncation_reset` (append bytes, read delta, truncate file smaller than offset, assert `truncated is True` and `next_offset == new_size`).
  - Add `test_telemetry_returns_job_log_vram_and_blocks_symlinks` (requires Bearer token; verifies `vram` JSON + incremental `vram_samples`; replaces `vram_samples.jsonl` with symlink outside `workdir` and asserts empty safe chunk with no external content leaked).
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_agent_service.py -q`
- [ ] **Step 3: Implement changes in `src/ftflow/agent/service.py`** (keep pure stdlib; every helper `<= 50` lines and `<= 5` params).
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_agent_service.py -q && uv run ruff check src/ftflow/agent/service.py tests/test_agent_service.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/agent/service.py tests/test_agent_service.py`
  - `git commit -m "feat(agent): 扩展 vram 指纹、GPU 互斥锁、run_dir 持久化与增量遥测端点"`

---

### Task 2: `deploy/remote.py` — SSH Parse, Host-Key Exit-`255` Fix, PTY Pubkey Bootstrap, Enriched Probe, Telemetry Query & Atomic Upgrade

**Files:**
- Modify: `src/ftflow/deploy/remote.py:71-75, 162-179, 460-493, 689-771, 862-889, 926-1025` (plus `parse_ssh_command`, `bootstrap_public_key`, `_scrub_secret`, `_ensure_platform_keypair`, `_inject_pubkey_via_pty`, `job_telemetry`, atomic swap helpers)
- Modify: `tests/test_remote.py` (keep `:107-121`, `:137-166`, `:819-851` green; update `FakeRemote` ONLY as needed for `src.new` staging/swap commands; add tests for `parse_ssh_command`, exit-`255` host-key extraction, `bootstrap_public_key` fake PTY & secret scrubbing, enriched `probe`, query allowlist + `job_telemetry`, atomic `deploy` swap & rollback, `status` `local_build`/`drift`/`running_jobs`)

**Interfaces & Exact Signatures:**
- `parse_ssh_command(raw: str) -> dict[str, Any]` -> `{"host", "user", "port", "key"}` (strict allowlist; rejects control chars, shell metachars `;`, `|`, `&`, `$`, `` ` ``, `<`, `>`, `'`, `"`, `\`, `(`, `)`, `{`, `}`, `[`, `]`, `-o`, `-L`, `-R`, `-D`, `-J`, `-F`, `--`, empty host/user, leading `-` in `key`, `..` relative `key`, port outside `1..65535` with `FtwError(..., code=EXIT_CONFIG)`).
- `_capture_host_key_entry(target: dict[str, Any]) -> tuple[str, str]` (read `tmp_known` FIRST; if `line` and `fingerprint_of(line)` exist return `(fp, line)` even on non-zero `returncode` such as exit `255`; only raise `FtwError` with `_failure_code(message)` when `tmp_known` lacks a valid host-key line).
- `_scrub_secret(text: str, secret: str) -> str` (replaces non-empty `secret` with `"***"`).
- `_ensure_platform_keypair() -> tuple[Path, Path]` (reuses or generates `~/.ftflow/id_ed25519` via `ssh-keygen -t ed25519 -N "" -C ftflow`, enforces `0o600` private / `0o644` `.pub`).
- `_inject_pubkey_via_pty(target: dict[str, Any], pubkey: str, password: str, *, timeout: int = PROBE_TIMEOUT) -> None` (stdlib `pty`/`select`/`os`; `ControlMaster=no`, `StrictHostKeyChecking=yes`, `UserKnownHostsFile=~/.ftflow/known_hosts`, `PubkeyAuthentication=no`, `PreferredAuthentications=password,keyboard-interactive`; never puts `password` in argv/env/disk/logs; scrubs password from output/exceptions; documents `SSH_ASKPASS` fallback note for non-PTY/Windows).
- `bootstrap_public_key(root: Path, alias: str, password: str, *, accept_new_host_key: bool = False) -> dict[str, Any]` (calls `ensure_host_key` FIRST, ensures keypair, injects via PTY, saves `key` in `remotes.json` `0o600`, verifies `BatchMode=yes` `ssh ... true`, returns `{"alias", "bootstrapped": True, "fingerprint"}`).
- `probe(root: Path, alias: str) -> dict[str, Any]` (keeps existing 7 keys; adds `"containers": {"podman": bool, "docker": bool}`, `"disk_free_gb": int | None`, and optional `"hardware": dict | None` via `hardware.collect_remote` + `hardware.save_cache`, catching `FtwError` cleanly).
- `_validate_agent_query(query: str) -> None` (allows ONLY unique keys from `{"tail", "offset", "log_offset", "vram_offset", "max_bytes"}` with values matching `^[0-9]{1,9}$`; raises `FtwError(..., code=EXIT_CONFIG)` otherwise).
- `job_telemetry(target: dict[str, Any], job_id: str, *, log_offset: int = 0, vram_offset: int = 0, max_bytes: int = 200_000) -> dict[str, Any]`.
- `deploy(root: Path, alias: str, python: str | None = None, port: int = 0, force: bool = False, unit: str = "auto") -> dict[str, Any]` (check fast-path `unchanged` before copying; stage to `src.new` and validate `--version` with `PYTHONPATH="$HOME/.ftflow/agent/src.new"`; stop old; atomic swap `src -> src.old`, `src.new -> src`; roll back `src.old -> src` and restart on startup/health failure).
- `status(root: Path, alias: str) -> dict[str, Any]` (adds `"local_build": str`, `"drift": bool`, `"running_jobs": int`).

- [ ] **Step 1: Write failing tests in `tests/test_remote.py`**
  - Add parametrized tests for `parse_ssh_command` (valid AutoDL/RunPod/IPv6/`-i` forms + all rejected metachars/options/control chars/ports/empty fields).
  - Add `test_capture_host_key_returns_fingerprint_on_auth_exit_255` and `test_capture_host_key_without_key_keeps_exit_13`.
  - Add `test_bootstrap_public_key_pins_first_and_scrubs_password` (fake `ensure_host_key`, keypair, `_inject_pubkey_via_pty`, verify `BatchMode=yes` probe, verify password never in recorded argv/env/files/exceptions).
  - Add `test_probe_adds_containers_disk_and_hardware_summary` (while keeping legacy `test_probe_parses_remote_output` untouched).
  - Add `test_agent_call_allows_telemetry_query_and_blocks_unknown_keys` (keeping `test_agent_call_rejects_arbitrary_query` green).
  - Add `test_deploy_stages_src_new_and_rolls_back_on_start_failure` and `test_deploy_aborts_before_stop_on_version_mismatch`.
  - Add `test_status_exposes_local_build_drift_and_running_jobs`.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_remote.py -q`
- [ ] **Step 3: Implement changes in `src/ftflow/deploy/remote.py`** (update `FakeRemote` command matching minimally if `scp` destination uses `~/.ftflow/agent/src.new/`).
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_remote.py -q && uv run ruff check src/ftflow/deploy/remote.py tests/test_remote.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/deploy/remote.py tests/test_remote.py`
  - `git commit -m "feat(deploy,remote): 支持 SSH 解析、指纹抓包修复、PTY 公钥引导与原子升级"`

---

### Task 3: Detached Telemetry Sync (`dispatch.py`), Remote Alias VRAM (`evaluator.py`) & Wiring (`daemon.py`, `api/app.py`)

**Files:**
- Modify: `src/ftflow/deploy/dispatch.py:108-133, 390` (plus `sync_remote_job`, `sync_remote_jobs`, `_apply_telemetry_chunk`, `_write_json_atomic`, cursor helpers)
- Modify: `src/ftflow/supervisor/monitor/evaluator.py:435-450` (stdlib `json` read of `run_dir/remote.json` `alias` -> `load_cached(alias)`, zero `deploy` import)
- Modify: `src/ftflow/supervisor/daemon.py:25-28, 402-415` (import `dispatch` directly; call `dispatch.sync_remote_jobs(root, on_terminal=service.notify_job_terminal)`)
- Modify: `src/ftflow/api/app.py:293-308` (call `await asyncio.to_thread(dispatch.sync_remote_jobs, root, on_terminal=service.notify_job_terminal)` inside `_pipeline_loop`)
- Create: `tests/test_remote_telemetry.py`
- Modify: `tests/test_monitor.py` (remote alias VRAM lookup + fallback to `"local"` on missing/corrupt `remote.json`), `tests/test_daemon.py` (verify `daemon.main` loop invokes `dispatch.sync_remote_jobs` safely)

**Interfaces & Exact Signatures:**
- `src/ftflow/deploy/dispatch.py`:
  - `_job_spec(...)` adds `"exclusive_gpu": True`.
  - `TELEMETRY_CURSOR_FILE = "telemetry_cursor.json"`, `TELEMETRY_MAX_BYTES = 200_000`.
  - `TerminalCallback = Callable[[Path, str], None]`.
  - `_write_json_atomic(path: Path, payload: dict[str, Any]) -> None` (temp file + `fsync` + `os.replace`).
  - `_apply_delta_bytes(path: Path, text: str, *, truncated: bool) -> None` (`"wb"` if `truncated` else `"ab"`, creating parent dirs).
  - `sync_remote_job(root: Path, job: jobs.Job, *, on_terminal: TerminalCallback | None = None) -> dict[str, Any]` (non-blocking `locks.acquire(root, (f"remote_sync-{job.id}",))`; returns `{"job_id", "status": "skipped_locked" | "synced" | "offline" | "lost" | "collected"}`; handles `60s` offline -> `_mark_lost` + `on_terminal`; handles `truncated` resetting offset `0`; atomically writes `vram.json` and `telemetry_cursor.json`; calls `_collect` + `on_terminal` outside lock on remote exit).
  - `sync_remote_jobs(root: Path, *, on_terminal: TerminalCallback | None = None) -> dict[str, int]` (scans active jobs where `kind == REMOTE_KIND` and `status in ("running", "lost")`; catches per-job exceptions so one bad host never blocks others; returns `{"synced", "skipped_locked", "offline", "lost", "collected", "errors"}`).
- `src/ftflow/supervisor/monitor/evaluator.py:435-449`:
  - Helper `_job_target_alias(root: Path, job: jobs.Job) -> str`: if `job.run_dir`, safely read `root / "projects" / job.project / job.run_dir / "remote.json"` via stdlib `json`, returning validated `alias` (matching `^[A-Za-z0-9._-]+$`) or `"local"` on missing/corrupt file.
  - `_vram_pair` calls `load_cached(_job_target_alias(root, job))` (zero `deploy` import).
- `src/ftflow/supervisor/daemon.py`:
  - `from ftflow.deploy import dispatch` (acyclic; passes `scripts/fitness_check.sh`).
  - In `main` loop between `service.reap(root)` and `monitor.poll(root)`, call `dispatch.sync_remote_jobs(root, on_terminal=service.notify_job_terminal)` inside `try/except Exception`.
- `src/ftflow/api/app.py`:
  - In `_pipeline_loop` before `pipelines.advance_pipelines`, call `await asyncio.to_thread(dispatch.sync_remote_jobs, root, on_terminal=service.notify_job_terminal)` inside `try/except asyncio.CancelledError: raise` + `except Exception`.

- [ ] **Step 1: Write failing tests in `tests/test_remote_telemetry.py`, `tests/test_monitor.py`, and `tests/test_daemon.py`**
  - Cover `remote_sync-{job_id}` non-blocking skip, delta `"ab"` append across two ticks, `truncated=True` rewrite + offset reset, atomic `vram.json` write, `60s` offline -> `lost` (keeping GPU lock), remote exit -> `_collect` SHA-256 + `on_terminal` invocation, `dispatch_train` setting `exclusive_gpu: True`, `evaluator._vram_pair` reading remote alias vs fallback `"local"`, and `daemon.py` / `api/app.py` wiring calling `sync_remote_jobs`.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_remote_telemetry.py tests/test_monitor.py tests/test_daemon.py -q`
- [ ] **Step 3: Implement `dispatch.py`, `evaluator.py`, `daemon.py`, and `api/app.py`**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_remote_telemetry.py tests/test_monitor.py tests/test_daemon.py tests/test_api_monitoring.py -q && uv run ruff check src/ftflow/deploy/dispatch.py src/ftflow/supervisor/monitor/evaluator.py src/ftflow/supervisor/daemon.py src/ftflow/api/app.py tests/test_remote_telemetry.py tests/test_monitor.py tests/test_daemon.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/deploy/dispatch.py src/ftflow/supervisor/monitor/evaluator.py src/ftflow/supervisor/daemon.py src/ftflow/api/app.py tests/test_remote_telemetry.py tests/test_monitor.py tests/test_daemon.py`
  - `git commit -m "feat(dispatch,monitor): 接入 detached 远端遥测增量拉取、远端 VRAM 与终态回收"`

---

### Task 4: `api/routes_targets.py` — `/parse`, `/bootstrap-key`, Enriched List, Running-Jobs Upgrade Gate & Optional `Idempotency-Key`

**Files:**
- Modify: `src/ftflow/api/routes_targets.py:1-142`
- Modify: `tests/test_api_targets.py` (keep all existing tests unmodified and green, verifying optional-honored `Idempotency-Key`; add tests for `/parse`, `/bootstrap-key` `SecretStr` safety/422/18/13/200, enriched `GET /targets` stripping `key` + `hardware`/`local_build`/`drift`, `/deploy` `409` `code=6` on `running_jobs > 0` without confirm vs `202` with `confirm_with_running_jobs=True`, and `Idempotency-Key` replay / `409` conflict on existing write routes)

**Interfaces & Exact Signatures:**
- `TargetParseRequest(BaseModel)`: `command: str = Field(min_length=1, max_length=1024)`.
- `TargetBootstrapKeyRequest(BaseModel)`: `password: SecretStr = Field(min_length=1, max_length=1024)`, `accept_new_host_key: bool = False`.
- `TargetDeployRequest(BaseModel)`: keep `python`, `port`, `force`, `unit`; add `confirm_with_running_jobs: bool = False`.
- Routes:
  - `GET /api/targets` -> `{"targets": [...], "count": int, "local_build": str}` (each row strips `"key"`, adds optional `"hardware"` summary from `hardware.load_cached(alias)` and `"drift": bool` when cached `build` present).
  - `POST /api/targets/parse` -> `200 {"host", "user", "port", "key"}` or `422` Problem (`code=EXIT_CONFIG`).
  - `POST /api/targets/{alias}/bootstrap-key` -> `200 {"alias", "bootstrapped": True, "fingerprint", "cli"}` (exempt from `jobs.db` idempotency store; never echoes password or key; errors mapped via `target_failure`).
  - `POST /api/targets/{alias}/deploy` -> when `not payload.confirm_with_running_jobs`, inspect `remote.status(root, alias)` (skip gate if target not installed/not running); if `running_jobs > 0`, return HTTP `409` Problem (`code=EXIT_APPROVAL`, `type="urn:ftflow:error:approval-required"`).
  - Existing write routes (`POST /api/targets`, `DELETE /api/targets/{alias}`, `POST /api/targets/{alias}/deploy`): optional-honored `Idempotency-Key` via `idempotent_lookup` / `jobs.idempotency_claim` / `bind` (or release on failure); omitting header preserves legacy behavior.

- [ ] **Step 1: Write failing tests in `tests/test_api_targets.py`**
  - Verify legacy tests without `Idempotency-Key` stay untouched.
  - Test `POST /api/targets/parse` (valid + rejected `-o ProxyCommand`/metachars/`422`).
  - Test `POST /api/targets/{alias}/bootstrap-key` (`200` without password/key echo, `422` validation error does not echo secret, exit `18` `ERROR_HOST_KEY_UNCONFIRMED` / `ERROR_HOST_KEY_MISMATCH`, exit `13` `502`).
  - Test `GET /api/targets` includes `local_build`, optional cached `hardware`, `drift`, and strips `key`.
  - Test `POST /api/targets/{alias}/deploy` returns `409` with `code == 6` when `running_jobs == 1` and `confirm_with_running_jobs=False`, and `202` when `confirm_with_running_jobs=True`.
  - Test optional `Idempotency-Key` replay and same-key-different-body `409` on `POST /api/targets` and `POST /api/targets/{alias}/deploy`.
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
- Modify: `web/src/lib/api.ts:2104-2245` (`import type` only for helper types; add `parseTargetSshCommand`, `bootstrapTargetKey`, extend `Target`/`TargetProbe`/`TargetStatus`/`fetchTargets`/`deployTarget`)
- Modify: `web/src/components/Icons.tsx:311-324` (add `ServerIcon`)
- Modify: `web/src/components/TopBar.tsx:1-64` (add `"targets"` to `ActiveView`, 7th nav item `{ id: "targets", label: "算力与云卡" }`, `renderNavIcon` branch; keep all 6 existing labels intact)
- Create: `web/src/components/TargetsPanel.tsx` (every function `<= 50` lines, `<= 5` params)

**Interfaces & Exact Rules:**
- `web/src/lib/m3a_helpers.ts` (zero imports):
  - `validateAlias(raw: string): string | null`, `validatePort(raw: string): number | null`, `looksLikeSshCommand(raw: string): boolean`.
  - `classifyTargetFailure(error: unknown): { kind: "host_key_unconfirmed" | "host_key_mismatch" | "running_jobs_confirm" | "unreachable" | "other"; detail: string; hint: string | null }`.
  - `formatTargetHardwareSummary(hw: TargetHardwareLike | null | undefined): string`, `shouldShowDriftBanner(status: { running?: boolean; drift?: boolean } | null | undefined): boolean`, `isPasswordBootstrapAllowed(state: { hasKey: boolean; fingerprintConfirmed: boolean; acceptNewChecked: boolean }): boolean`.
- `web/src/lib/api.ts`:
  - Types: `ParsedSshCommand`, `TargetContainers`, `TargetHardwareSummary`, `TargetBootstrapResult`; extend `Target` (`hardware?`, `drift?`, `local_build?`), `TargetProbe` (`containers?`, `disk_free_gb?`, `hardware?`), `TargetStatus` (`local_build?`, `drift?`, `running_jobs?`).
  - Keep `fetchTargets(token)` returning `Target[]` (backward-compatible) and add `fetchTargetsOverview(token): Promise<{ targets: Target[]; localBuild: string | null }>` (or optional helper).
  - Add `parseTargetSshCommand(token, command)`, `bootstrapTargetKey(token, alias, payload)`; extend `deployTarget` options with `confirmWithRunningJobs?: boolean`.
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

### Task 6: `App.tsx` Clean Mount Replacement, `.cloud-m3a-*` Theme Tokens & `web/scripts/check_m3a_cloud.mjs`

**Files:**
- Modify: `web/src/App.tsx` (mount `<TargetsPanel />` under `case "targets":` in `renderActiveView()` `:2438-2504`; replace 3 duplicated `renderRemoteTargetsCard()` mounts at `:1936`, `:1979`, `:2249` with compact `<button type="button" onClick={() => setView("targets")}>去算力与云卡配置</button>` pointers; delete unused `renderRemoteTargetsCard()` `:1316-1436` and dead `targetForm`/target handlers; preserve `useState<ActiveView>("home")` `:393`, `<details className="card dev-tools">` `:1930-1938`, `#step-1..5` order, `useEffect([selected])` -> `useEffect([view])` -> `pendingDeepLink` order, and all JSX self-closing counts)
- Modify: `web/src/styles.css` (append `.cloud-m3a-*` styles after `:6203` using CSS theme tokens only — zero raw color literals)
- Create: `web/scripts/check_m3a_cloud.mjs` (12th frontend check script)

**Interfaces & Exact Rules:**
- `web/src/App.tsx`:
  - Keep `targets` list state loaded (used by `renderTargetPicker()` `:1438` and `DoctorPanel` `targetOptions` `:2483`). Pass `onTargetsChanged={() => void refreshTargets()}` (or `refresh`) into `<TargetsPanel />` so adding/bootstrapping/removing a target refreshes pickers immediately.
  - Keep `handleChildAuthError` wired to `<TargetsPanel onAuthError={handleChildAuthError} />`.
- `web/scripts/check_m3a_cloud.mjs`:
  - Imports & runtime-tests `m3a_helpers.ts` (`validateAlias`, `validatePort`, `looksLikeSshCommand`, `classifyTargetFailure` for `18` pending vs mismatch / `6` running jobs / `13` unreachable, `formatTargetHardwareSummary`, `shouldShowDriftBanner`, `isPasswordBootstrapAllowed`).
  - Asserts `m3a_helpers.ts` has zero `import` / `export ... from`.
  - Asserts `TopBar.tsx` defines `"targets"` and `"算力与云卡"` while keeping all 6 prior labels, and `Icons.tsx` exports `ServerIcon`.
  - Scans `TargetsPanel.tsx`, `TopBar.tsx`, `Icons.tsx`, and `App.tsx` for zero `#hex`/`rgb`/`rgba`/`hsl` (raw content), zero TS `any`, zero `dangerouslySetInnerHTML`, zero `<a href>`, zero `new EventSource`, zero `confirm|alert|prompt` (TargetsPanel/TopBar/Icons), zero bare `✓`/`✗`.
  - Asserts `App.tsx` mounts exactly 1 `<TargetsPanel`, zero `renderRemoteTargetsCard`, retains `dev-tools` `<details>` pointer to `"targets"`, and preserves `pendingDeepLink` ordering and existing JSX counts.
  - Asserts `styles.css` defines every `.cloud-m3a-*` class referenced in `TargetsPanel.tsx` using zero raw color literals.
  - Asserts `api.ts` exports `parseTargetSshCommand`, `bootstrapTargetKey`, and supports `confirmWithRunningJobs`.

- [ ] **Step 1: Update `web/src/App.tsx` and append `.cloud-m3a-*` styles to `web/src/styles.css`**
- [ ] **Step 2: Create `web/scripts/check_m3a_cloud.mjs`**
- [ ] **Step 3: Run full Frontend Gate (build + all 12 check scripts)**
  - `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs && node web/scripts/check_m2c_chat.mjs && node web/scripts/check_m3a_cloud.mjs`
- [ ] **Step 4: Run full Backend Gate**
  - `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add web/src/App.tsx web/src/styles.css web/scripts/check_m3a_cloud.mjs`
  - `git commit -m "feat(web,targets): 接入算力与云卡视图、主题令牌样式与 check_m3a_cloud 自检"`
