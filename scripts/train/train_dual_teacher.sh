#!/usr/bin/env bash
# 双教师蒸馏训练快捷入口，实际启动逻辑统一复用 launch_v13.sh。

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

exec bash "$PROJECT_ROOT/scripts/train/launch_v13.sh" \
    --config configs/config_dual_teacher_v1.yaml \
    --npus 0,1,2,3,4,5,6,7 \
    --session dual_teacher_train \
    "$@"
