#!/usr/bin/env bash
# 架构 fitness check（AGENTS §3.1 依赖方向、§3.3 #1 core 无引擎分支）。
# 全部 grep 都是「应为空」：有命中就是分层被破坏（覆盖顶层、缩进延迟与 import_module）。
set -euo pipefail
caller_pwd="$PWD"
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

fail() {
  echo "fitness check 未过：$1"
  exit 1
}

raw_src_dir="${FTFLOW_FITNESS_SRC_DIR:-}"
if [ -z "$raw_src_dir" ]; then
  src_dir="${repo_root}/src/ftflow"
elif [[ "$raw_src_dir" == /* ]]; then
  src_dir="$raw_src_dir"
else
  src_dir="${caller_pwd}/${raw_src_dir}"
fi
core_dir="${src_dir}/core"
deploy_dir="${src_dir}/deploy"

[ -d "$src_dir" ] || fail "缺少源码目录：$src_dir"
[ -d "$core_dir" ] || fail "缺少目录：$core_dir"
[ -d "$deploy_dir" ] || fail "缺少目录：$deploy_dir"

raw_desktop_dir="${FTFLOW_FITNESS_DESKTOP_DIR:-}"
if [ -z "$raw_desktop_dir" ]; then
  desktop_dir="${repo_root}/desktop"
elif [[ "$raw_desktop_dir" == /* ]]; then
  desktop_dir="$raw_desktop_dir"
else
  desktop_dir="${caller_pwd}/${raw_desktop_dir}"
fi
[ -d "$desktop_dir" ] || fail "缺少桌面目录：$desktop_dir"

scan_dir() {
  local dir="$1"
  local pattern="$2"
  [ -d "$dir" ] || fail "缺少目录：$dir"
  (cd "$dir" && grep -rnE "$pattern" . --include='*.py' || true)
}

reverse_re="(^|[[:space:]])(from|import)[[:space:]]+(ftflow\.|\.\.)(api|supervisor|runtime|agent|deploy|cli)([[:space:].]|$)|from[[:space:]]+ftflow[[:space:]]+import[[:space:]]+.*\b(api|supervisor|runtime|agent|deploy|cli)\b|import_module\([[:space:]]*['\"]ftflow\.(api|supervisor|runtime|agent|deploy|cli)"
reverse=$(scan_dir "$core_dir" "$reverse_re")
[ -z "$reverse" ] || { echo "$reverse"; fail "core 反向依赖 api/supervisor/runtime/agent/deploy/cli"; }

adapters_re="(^|[[:space:]])(from|import)[[:space:]]+(ftflow\.|\.\.)adapters([[:space:].]|$)|from[[:space:]]+ftflow[[:space:]]+import[[:space:]]+.*\badapters\b|import_module\([[:space:]]*['\"]ftflow\.adapters"
core_adapters=$(scan_dir "$core_dir" "$adapters_re")
[ -z "$core_adapters" ] || { echo "$core_adapters"; fail "core 反向依赖 adapters"; }

deploy_sup_re="(^|[[:space:]])(from|import)[[:space:]]+(ftflow\.|\.\.)supervisor([[:space:].]|$)|from[[:space:]]+ftflow[[:space:]]+import[[:space:]]+.*\bsupervisor\b|import_module\([[:space:]]*['\"]ftflow\.supervisor"
deploy_sup=$(scan_dir "$deploy_dir" "$deploy_sup_re")
[ -z "$deploy_sup" ] || { echo "$deploy_sup"; fail "deploy 反向依赖 supervisor"; }

deploy_agent_re="(^|[[:space:]])(from|import)[[:space:]]+(ftflow\.|\.\.)agent([[:space:].]|$)|from[[:space:]]+ftflow[[:space:]]+import[[:space:]]+.*\bagent\b|import_module\([[:space:]]*['\"]ftflow\.agent"
deploy_agent=$(scan_dir "$deploy_dir" "$deploy_agent_re")
[ -z "$deploy_agent" ] || { echo "$deploy_agent"; fail "deploy 反向依赖 agent"; }

engines=$(scan_dir "$core_dir" "'(llamafactory|unsloth|unsloth_trl|mlx)'|\"(llamafactory|unsloth|unsloth_trl|mlx)\"" \
  | grep -vE '^\./spec\.py:' || true)
[ -z "$engines" ] || { echo "$engines"; fail "core 内出现引擎名字面量（分支风险）"; }

max_py_lines=1000
oversized=""
while IFS= read -r -d '' rel; do
  [ "$rel" = "./deploy/remote_agent.py" ] && continue
  lines=$(awk 'END { print NR + 0 }' "$src_dir/${rel#./}")
  if [ "$lines" -ge "$max_py_lines" ]; then
    oversized="${oversized}${rel#./}: ${lines} lines (>= ${max_py_lines})"$'\n'
  fi
done < <(cd "$src_dir" && find . -type f -name '*.py' -print0)
[ -z "$oversized" ] || { printf '%s' "$oversized"; fail "存在 >= ${max_py_lines} 行的 Python 文件（白名单仅 deploy/remote_agent.py）"; }

max_rs_lines=1000
oversized_rs=""
while IFS= read -r -d '' rel; do
  lines=$(awk 'END { print NR + 0 }' "$desktop_dir/${rel#./}")
  if [ "$lines" -ge "$max_rs_lines" ]; then
    oversized_rs="${oversized_rs}${rel#./}: ${lines} lines (>= ${max_rs_lines})"$'\n'
  fi
done < <(cd "$desktop_dir" && find . \( -type d -name target -prune \) -o \( -type f -name '*.rs' -print0 \))
[ -z "$oversized_rs" ] || { printf '%s' "$oversized_rs"; fail "存在 >= ${max_rs_lines} 行的 Rust 文件（零白名单）"; }

echo "fitness check 通过：core 无反向依赖/adapters 越界、deploy 无 supervisor/agent 依赖、core 无引擎字面量、全部 Python 文件 < ${max_py_lines} 行上限（白名单仅 deploy/remote_agent.py）、全部 Rust 文件 < ${max_rs_lines} 行上限（零白名单）"
