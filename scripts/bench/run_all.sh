#!/usr/bin/env bash
# 串行执行可信的 DataLoader、纯算力和端到端流水 benchmark。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="/home/heyuhang/miniconda3/envs/hyh-dl/bin/python"
CONFIG="configs/config_bench_baseline.yaml"
OUT_DIR="bench/results_$(date +%Y%m%d_%H%M%S)"
GPU="1"
DATASET_FORMAT="tiff"
CACHE_ROOT=""
QUICK=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config) CONFIG="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        --out) OUT_DIR="$2"; shift 2 ;;
        --dataset-format) DATASET_FORMAT="$2"; shift 2 ;;
        --cache-root) CACHE_ROOT="$2"; shift 2 ;;
        --quick) QUICK=1; shift ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done

if [[ "$DATASET_FORMAT" != "tiff" && -z "$CACHE_ROOT" ]]; then
    echo "NPY 格式必须提供 --cache-root" >&2
    exit 2
fi

cd "$PROJECT_ROOT"
mkdir -p "$OUT_DIR"

if [[ $QUICK -eq 1 ]]; then
    DL_WORKERS="0,2"; DL_SAMPLES=3; DL_BATCHES=3; DL_REPEATS=1
    STEP_STEPS=4; PIPELINE_STEPS=3; BS_SWEEP="1,3"
else
    DL_WORKERS="0,1,2,4,8"; DL_SAMPLES=8; DL_BATCHES=12; DL_REPEATS=3
    STEP_STEPS=12; PIPELINE_STEPS=8; BS_SWEEP="1,2,3,4,6,8"
fi

FORMAT_ARGS=(--dataset-format "$DATASET_FORMAT")
if [[ -n "$CACHE_ROOT" ]]; then
    FORMAT_ARGS+=(--cache-root "$CACHE_ROOT")
fi

echo "======================================================================"
echo "  xuannv 训练性能 Benchmark 套件"
echo "======================================================================"
echo "  配置: $CONFIG"
echo "  格式: $DATASET_FORMAT"
echo "  输出: $OUT_DIR"
echo "  GPU : $GPU"

echo "[1/4] DataLoader benchmark"
"$PY" scripts/bench/bench_dataloader.py \
    --config "$CONFIG" "${FORMAT_ARGS[@]}" \
    --samples "$DL_SAMPLES" --workers "$DL_WORKERS" \
    --batches "$DL_BATCHES" --repeats "$DL_REPEATS" \
    --output "$OUT_DIR/dataloader.json" \
    2>&1 | tee "$OUT_DIR/dataloader.log"

echo "[2/4] 纯算力阶段分解"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/bench/bench_step.py \
    --config "$CONFIG" "${FORMAT_ARGS[@]}" \
    --steps "$STEP_STEPS" --sweep-checkpointing --sweep-dtype \
    --output "$OUT_DIR/step.json" \
    2>&1 | tee "$OUT_DIR/step.log"

echo "[3/4] batch size 扫描"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/bench/bench_step.py \
    --config "$CONFIG" "${FORMAT_ARGS[@]}" \
    --steps "$STEP_STEPS" --sweep-batch "$BS_SWEEP" \
    --output "$OUT_DIR/step_batch_sweep.json" \
    2>&1 | tee "$OUT_DIR/step_batch_sweep.log"

echo "[4/4] 单 GPU 端到端流水分解"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/bench/bench_pipeline.py \
    --config "$CONFIG" "${FORMAT_ARGS[@]}" \
    --workers 2 --steps "$PIPELINE_STEPS" --device cuda:0 \
    --output "$OUT_DIR/pipeline.json" \
    2>&1 | tee "$OUT_DIR/pipeline.log"

echo "Benchmark 完成: $OUT_DIR"
