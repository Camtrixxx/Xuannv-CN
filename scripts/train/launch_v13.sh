#!/usr/bin/env bash
# 海淀训练 tmux 启动器。

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NPUS="0,1,2,3"
CONFIG="configs/config_haidian_v42_planet.yaml"
SAVE_EVERY="10"
RESUME=""
SESSION="haidian_train_accel"

usage() {
    cat <<'EOF'
用法:
  bash scripts/train/launch_v13.sh [选项]

选项:
  --npus 0,1,2,3       使用的物理 NPU 编号
  --config PATH         训练配置，默认 configs/config_haidian_v42_planet.yaml
  --save-every N        checkpoint 保存间隔，默认 10
  --resume PATH         从 checkpoint 恢复
  --session NAME        tmux 会话名，默认 haidian_train_accel
  -h, --help            显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --npus)
            NPUS="$2"
            shift 2
            ;;
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --save-every)
            SAVE_EVERY="$2"
            shift 2
            ;;
        --resume)
            RESUME="$2"
            shift 2
            ;;
        --session)
            SESSION="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "未知参数: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

cd "$PROJECT_ROOT"

if [[ ! -f "$CONFIG" ]]; then
    echo "配置不存在: $CONFIG" >&2
    exit 1
fi
if ! command -v tmux >/dev/null 2>&1; then
    echo "未找到 tmux，无法安全启动训练。" >&2
    exit 1
fi
if ! command -v npu-smi >/dev/null 2>&1; then
    echo "未找到 npu-smi，请确认 Ascend 运行环境。" >&2
    exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux 会话已存在: $SESSION" >&2
    echo "请先检查: tmux capture-pane -t $SESSION -p | tail -30" >&2
    exit 1
fi

NPROC="$(awk -F',' '{print NF}' <<<"$NPUS")"

echo "NPU 当前占用情况："
npu-smi info
echo
echo "训练参数："
echo "  项目目录: $PROJECT_ROOT"
echo "  NPU:      $NPUS ($NPROC 卡)"
echo "  配置:     $CONFIG"
echo "  会话:     $SESSION"
echo "  恢复点:   ${RESUME:-无}"

TRAIN_CMD="conda activate xuannv && export ASCEND_RT_VISIBLE_DEVICES=$NPUS && torchrun --nproc_per_node=$NPROC scripts/train/train.py --config $CONFIG --save-every $SAVE_EVERY"
if [[ -n "$RESUME" ]]; then
    TRAIN_CMD+=" --resume $RESUME"
fi

tmux new-session -d -s "$SESSION" -c "$PROJECT_ROOT"
tmux send-keys -t "$SESSION" "$TRAIN_CMD" Enter

echo
echo "已在 tmux 会话 '$SESSION' 中启动。"
echo "查看状态: tmux capture-pane -t $SESSION -p | tail -30"
echo "进入会话: tmux attach -t $SESSION"
