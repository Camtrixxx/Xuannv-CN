#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/data/heyuhang/xuannv"
CONDA_ROOT="/home/heyuhang/miniconda3"
CONDA_ENV="hyh-dl"
TMUX_BIN="${CONDA_ROOT}/envs/${CONDA_ENV}/bin/tmux"
CONFIG="configs/config_haidian_p10c_a800.yaml"
GPUS="1,2,3,4,5,6,7"
SESSION="haidian_p10c_a800"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --gpus)
            GPUS="$2"
            shift 2
            ;;
        --session)
            SESSION="$2"
            shift 2
            ;;
        *)
            echo "未知参数: $1" >&2
            exit 2
            ;;
    esac
done

if [[ ! "$GPUS" =~ ^[0-7](,[0-7])*$ ]]; then
    echo "--gpus 必须是 0-7 的逗号分隔列表" >&2
    exit 2
fi
if [[ ! "$SESSION" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "--session 只能包含字母、数字、下划线和连字符" >&2
    exit 2
fi
if [[ ! -f "${PROJECT_ROOT}/${CONFIG}" ]]; then
    echo "配置不存在: ${PROJECT_ROOT}/${CONFIG}" >&2
    exit 2
fi
if [[ ! -x "$TMUX_BIN" ]]; then
    echo "tmux 不存在: $TMUX_BIN" >&2
    echo "请执行: conda install -n hyh-dl -c conda-forge tmux" >&2
    exit 2
fi
if "$TMUX_BIN" has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session 已存在: $SESSION" >&2
    exit 2
fi

echo "当前 GPU 状态："
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader

IFS=',' read -r -a GPU_LIST <<< "$GPUS"
for gpu_index in "${GPU_LIST[@]}"; do
    used_memory=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
        --id="$gpu_index" | tr -d ' ')
    if (( used_memory > 1024 )); then
        echo "GPU ${gpu_index} 已占用 ${used_memory} MiB，拒绝启动训练" >&2
        exit 1
    fi
done

NPROC=${#GPU_LIST[@]}
TRAIN_COMMAND="source ${CONDA_ROOT}/etc/profile.d/conda.sh && conda activate ${CONDA_ENV} && export CUDA_VISIBLE_DEVICES=${GPUS} OMP_NUM_THREADS=4 && torchrun --standalone --nproc_per_node=${NPROC} scripts/train/train.py --config ${CONFIG} --device-backend cuda"

"$TMUX_BIN" new-session -d -s "$SESSION" -c "$PROJECT_ROOT" \
    "bash -lc '$TRAIN_COMMAND'"

echo "训练已启动: session=${SESSION}, physical_gpus=${GPUS}, nproc=${NPROC}"
echo "查看日志: ${TMUX_BIN} capture-pane -t ${SESSION} -p | tail -40"
