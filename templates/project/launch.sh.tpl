#!/usr/bin/env bash
# 工程：{{NAME}}
# 数据构建 + 训练启动。生成物，改 Spec 后由 ftflow 重新生成，不手改。
set -euo pipefail
cd "$(dirname "$0")"

python3 build_data.py

if [[ "${1:-}" == "--dry-run" ]]; then
  echo "[dry-run] python build_data.py            # 已完成"
  echo "[dry-run] llamafactory-cli train recipes/llamafactory_sft.yaml"
  exit 0
fi

if ! command -v llamafactory-cli >/dev/null 2>&1; then
  echo "未找到 llamafactory-cli：请先安装 LLaMA-Factory（M2 接入引擎）" >&2
  exit 7
fi

llamafactory-cli train recipes/llamafactory_sft.yaml
