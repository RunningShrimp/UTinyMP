#!/usr/bin/env bash
# 架构 fitness check（AGENTS §3.1 依赖方向、§3.3 #1 core 无引擎分支）。
# 全部 grep 都是「应为空」：有命中就是分层被破坏（覆盖顶层、缩进延迟与 import_module）。
set -euo pipefail
cd "$(dirname "$0")/.."

src_dir="${FTFLOW_FITNESS_SRC_DIR:-src/ftflow}"
core_dir="${src_dir}/core"
deploy_dir="${src_dir}/deploy"

fail() {
  echo "fitness check 未过：$1"
  exit 1
}

scan_dir() {
  local dir="$1"
  local pattern="$2"
  (cd "$dir" && grep -rnE "$pattern" . --include='*.py' || true)
}

reverse_re="(^|[[:space:]])(from|import)[[:space:]]+(ftflow\.|\.\.)(api|supervisor|runtime|agent|deploy|cli)([[:space:].]|$)|from[[:space:]]+ftflow[[:space:]]+import[[:space:]]+.*\b(api|supervisor|runtime|agent|deploy|cli)\b|import_module\([[:space:]]*['\"]ftflow\.(api|supervisor|runtime|agent|deploy|cli)"
reverse=$(scan_dir "$core_dir" "$reverse_re")
[ -z "$reverse" ] || { echo "$reverse"; fail "core 反向依赖 api/supervisor/runtime/agent/deploy/cli"; }

# TODO(phase-2): 存量 core -> adapters 耦合棘轮白名单；收口到端口/适配器边界后逐项移除。
adapters_re="(^|[[:space:]])(from|import)[[:space:]]+(ftflow\.|\.\.)adapters([[:space:].]|$)|from[[:space:]]+ftflow[[:space:]]+import[[:space:]]+.*\badapters\b|import_module\([[:space:]]*['\"]ftflow\.adapters"
core_adapters=$(scan_dir "$core_dir" "$adapters_re" \
  | grep -vE '^\./(doctor|model_export|overview|runner|sweep)\.py:' || true)
[ -z "$core_adapters" ] || { echo "$core_adapters"; fail "core 新增反向依赖 adapters（仅允许 5 个历史遗留文件）"; }

deploy_sup_re="(^|[[:space:]])(from|import)[[:space:]]+(ftflow\.|\.\.)supervisor([[:space:].]|$)|from[[:space:]]+ftflow[[:space:]]+import[[:space:]]+.*\bsupervisor\b|import_module\([[:space:]]*['\"]ftflow\.supervisor"
deploy_sup=$(scan_dir "$deploy_dir" "$deploy_sup_re")
[ -z "$deploy_sup" ] || { echo "$deploy_sup"; fail "deploy 反向依赖 supervisor"; }

# TODO(phase-2): 仅允许 deploy/remote.py 复用 ftflow.agent.service 常量/哈希，待下沉到公共模块后移除。
deploy_agent_re="(^|[[:space:]])(from|import)[[:space:]]+(ftflow\.|\.\.)agent([[:space:].]|$)|from[[:space:]]+ftflow[[:space:]]+import[[:space:]]+.*\bagent\b|import_module\([[:space:]]*['\"]ftflow\.agent"
deploy_agent=$(scan_dir "$deploy_dir" "$deploy_agent_re" \
  | grep -vE '^\./remote\.py:[0-9]+:[[:space:]]*(from[[:space:]]+ftflow\.agent\.service[[:space:]]+import[[:space:]]|import[[:space:]]+ftflow\.agent\.service([[:space:]]|$))' || true)
[ -z "$deploy_agent" ] || { echo "$deploy_agent"; fail "deploy 新增反向依赖 agent（仅允许 deploy/remote.py 导入 ftflow.agent.service）"; }

engines=$(scan_dir "$core_dir" "'(llamafactory|unsloth)'|\"(llamafactory|unsloth)\"" \
  | grep -vE '^\./spec\.py:' || true)
[ -z "$engines" ] || { echo "$engines"; fail "core 内出现引擎名字面量（分支风险）"; }

echo "fitness check 通过：core 无新增反向依赖/adapters 越界、deploy 无 supervisor/新增 agent 依赖、core 无引擎字面量"
