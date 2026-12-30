#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/local_ci.sh [host|act] [all|web|backend-static|backend-test|desktop-core]

Modes:
  host  Run checks directly on the host machine (default).
  act   Run GitHub Actions workflow jobs locally via nektos/act + Docker.

Targets:
  all             Run web, desktop-core, backend-static, and 3-shard backend-test (default).
  web             Run frontend install, build (tsc), tests, and hygiene check.
  desktop-core    Run pure-stdlib ftflow-desktop-core Rust unit tests with warnings denied.
  backend-static  Run uv sync/lock check, ruff, mypy, fitness check, and wheel asset check.
  backend-test    Run 3 parallel pytest shards covering tests/test_*.py.

Options:
  -h, --help  Show this help message and exit.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if (( $# > 2 )); then
  echo "ERROR: too many arguments: $*" >&2
  usage >&2
  exit 2
fi

MODE="${1:-host}"
TARGET="${2:-all}"

case "$MODE" in
  host|act) ;;
  *)
    echo "ERROR: unknown mode '$MODE' (expected 'host' or 'act')" >&2
    usage >&2
    exit 2
    ;;
esac

case "$TARGET" in
  all|web|backend-static|backend-test|desktop-core) ;;
  *)
    echo "ERROR: unknown target '$TARGET' (expected 'all', 'web', 'backend-static', 'backend-test', or 'desktop-core')" >&2
    usage >&2
    exit 2
    ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="/tmp/ftflow-dist"

configure_uv_cache() {
  if [[ -z "${UV_CACHE_DIR:-}" && -d "$ROOT/.cache/uv" ]]; then
    export UV_CACHE_DIR="$ROOT/.cache/uv"
  fi
  if [[ -z "${UV_PYTHON_INSTALL_DIR:-}" && -d "$ROOT/.cache/uv-python" ]]; then
    export UV_PYTHON_INSTALL_DIR="$ROOT/.cache/uv-python"
  fi
}

run_wheel_check() {
  (
    cd "$ROOT"
    trap 'rm -rf "$DIST_DIR"' EXIT
    rm -rf "$DIST_DIR"
    uv build --wheel --out-dir "$DIST_DIR"
    uv run python - <<'PY'
import pathlib
import sys
import zipfile

wheels = list(pathlib.Path("/tmp/ftflow-dist").glob("ftflow-*.whl"))
if len(wheels) != 1:
    sys.exit(f"Expected 1 wheel in /tmp/ftflow-dist, found {len(wheels)}: {wheels}")
required = {
    "ftflow/assets/templates/project/project.yaml",
    "ftflow/assets/templates/project/_runtime.py.tpl",
    "ftflow/assets/docker/ftflow-runtime.Dockerfile",
}
with zipfile.ZipFile(wheels[0]) as zf:
    names = set(zf.namelist())
missing = sorted(required - names)
if missing:
    sys.exit(f"Wheel {wheels[0].name} missing required assets: {missing}")
print(f"Verified bundled assets in {wheels[0].name}: {sorted(required)}")
PY
  )
}

run_pytest_shard() {
  local shard="$1"
  local total="$2"
  (
    cd "$ROOT"
    PYTEST_SHARD="$shard" PYTEST_SHARDS="$total" uv run python - <<'PY'
import glob
import os
import subprocess
import sys

shard = int(os.environ["PYTEST_SHARD"])
total = int(os.environ["PYTEST_SHARDS"])
selected = sorted(glob.glob("tests/test_*.py"))[shard::total]
if not selected:
    sys.exit(f"Empty pytest shard {shard}/{total}")
print(f"Running pytest shard {shard}/{total}: {len(selected)} files")
sys.exit(subprocess.call(["uv", "run", "pytest", *selected]))
PY
  )
}

run_host_backend_static() {
  (
    cd "$ROOT"
    uv sync --frozen
    uv lock --check
    uv run ruff check .
    uv run mypy
    uv run mypy scripts/export_openapi.py scripts/acceptance_preflight.py desktop/scripts/prepare_python_runtime.py
  )
  bash "$ROOT/scripts/fitness_check.sh"
  run_wheel_check
}

run_host_backend_test() {
  (
    cd "$ROOT"
    uv sync --frozen
  )
  local pids=()
  local shard
  for shard in 0 1 2; do
    run_pytest_shard "$shard" 3 &
    pids+=("$!")
  done
  local rc=0
  local i
  local shard_rc
  for i in "${!pids[@]}"; do
    shard_rc=0
    wait "${pids[$i]}" || shard_rc=$?
    if (( shard_rc != 0 )); then
      echo "ERROR: pytest shard $i/3 failed with exit code $shard_rc" >&2
      rc=1
    fi
  done
  return "$rc"
}

run_host_desktop_core() {
  RUSTFLAGS="-D warnings" cargo test --locked --manifest-path "$ROOT/desktop/crates/ftflow-desktop-core/Cargo.toml"
}

run_host_web() {
  pnpm -C "$ROOT/web" install --frozen-lockfile
  pnpm -C "$ROOT/web" build
  pnpm -C "$ROOT/web" exec tsc -p tsconfig.test.json --noEmit
  pnpm -C "$ROOT/web" test
  node "$ROOT/web/scripts/check_hygiene.mjs"
  node --test "$ROOT/web/scripts/check_hygiene.test.mjs"
}

run_host() {
  configure_uv_cache
  case "$TARGET" in
    all)
      run_host_web
      run_host_desktop_core
      run_host_backend_static
      run_host_backend_test
      ;;
    web)
      run_host_web
      ;;
    desktop-core)
      run_host_desktop_core
      ;;
    backend-static)
      run_host_backend_static
      ;;
    backend-test)
      run_host_backend_test
      ;;
  esac
}

find_act() {
  if command -v act >/dev/null 2>&1; then
    command -v act
    return 0
  fi
  if [[ -x "$HOME/.local/bin/act" ]]; then
    printf '%s\n' "$HOME/.local/bin/act"
    return 0
  fi
  echo "ERROR: 'act' not found in PATH or $HOME/.local/bin/act. Install nektos/act (https://nektosact.com/installation/) and retry." >&2
  return 1
}

detect_arch() {
  local machine
  machine="$(uname -m)"
  case "$machine" in
    x86_64)
      printf '%s\n' "linux/amd64"
      ;;
    arm64|aarch64)
      printf '%s\n' "linux/arm64"
      ;;
    *)
      echo "ERROR: unsupported architecture '$machine' for act (expected x86_64, arm64, or aarch64)" >&2
      return 1
      ;;
  esac
}

run_act() {
  local act_bin
  act_bin="$(find_act)"
  local arch
  arch="$(detect_arch)"
  local image="catthehacker/ubuntu:act-latest"
  local container_opts="--init"
  local act_cmd=(
    "$act_bin"
    -W "$ROOT/.github/workflows/ci.yml"
    -P "ubuntu-latest=$image"
    --container-architecture "$arch"
    --concurrent-jobs 3
  )

  if docker image inspect "$image" >/dev/null 2>&1; then
    act_cmd+=(--pull=false)
  fi

  local ca_bundle="/etc/ssl/certs/ca-certificates.crt"
  if [[ -f "$ca_bundle" ]]; then
    container_opts="$container_opts -v $ca_bundle:$ca_bundle:ro"
    act_cmd+=(
      --env "NODE_EXTRA_CA_CERTS=$ca_bundle"
      --env "SSL_CERT_FILE=$ca_bundle"
      --env "REQUESTS_CA_BUNDLE=$ca_bundle"
      --env "UV_NATIVE_TLS=true"
    )
  fi
  act_cmd+=(--container-options "$container_opts")

  # NOTE: act 0.2.99 defines `-j, --job string`, so repeated -j flags overwrite earlier ones.
  # Never pass --bind or any host token/credential path into job containers.
  (
    cd "$ROOT"
    case "$TARGET" in
      all)
        "${act_cmd[@]}" -j web
        "${act_cmd[@]}" -j desktop-core --matrix os:ubuntu-latest
        "${act_cmd[@]}" -j backend-static
        "${act_cmd[@]}" -j backend-test
        ;;
      desktop-core)
        "${act_cmd[@]}" -j desktop-core --matrix os:ubuntu-latest
        ;;
      web|backend-static|backend-test)
        "${act_cmd[@]}" -j "$TARGET"
        ;;
    esac
  )
}

if [[ "$MODE" == "host" ]]; then
  run_host
else
  run_act
fi
