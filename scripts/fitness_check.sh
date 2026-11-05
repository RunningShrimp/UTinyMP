#!/usr/bin/env bash
# 架构 fitness check（AGENTS §3.1 依赖方向、§3.3 #1 core 无引擎分支）。
# 两条 grep 都是「应为空」：有命中就是分层被破坏。
set -euo pipefail
cd "$(dirname "$0")/.."

fail() {
  echo "fitness check 未过：$1"
  exit 1
}

reverse=$(grep -rnE "from ftflow\.(api|supervisor|runtime)|import ftflow\.(api|supervisor|runtime)" \
  src/ftflow/core/ --include=*.py || true)
[ -z "$reverse" ] || { echo "$reverse"; fail "core 反向依赖 api/supervisor/runtime"; }

engines=$(grep -rnE '"(llamafactory|unsloth)"' src/ftflow/core/ --include=*.py \
  | grep -v "core/spec.py" || true)
[ -z "$engines" ] || { echo "$engines"; fail "core 内出现引擎名字面量（分支风险）"; }

echo "fitness check 通过：core 无反向依赖、无引擎字面量"
