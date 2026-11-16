#!/usr/bin/env bash
# 工程：{{NAME}}
# 数据构建 + 训练启动。生成物；再生成只出 diff / 写 <file>.ftflow-new，手改不会被静默覆盖，用 ftflow regenerate 裁决。
set -euo pipefail
cd "$(dirname "$0")"

python3 build_data.py

if [[ "${1:-}" == "--dry-run" ]]; then
  echo "[dry-run] python build_data.py            # 已完成"
  echo "[dry-run] python3 train/train.py --dry-run"
  exit 0
fi

python3 train/train.py
