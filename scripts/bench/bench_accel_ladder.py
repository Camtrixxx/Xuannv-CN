#!/usr/bin/env python3
"""朴素 DDP → 全加速的逐级对比基准。

对齐 /data/heyuhang/yajiang-aef/docs/experiments/v1.2_training_acceleration.md
的测量口径，产出可与雅江那张表直接对照的阶梯。

口径要求（照抄雅江的约定，这些是结论可信的前提）：
  1. 每个 arm 用一次全新的 torchrun 进程 —— TF32/cudnn.benchmark/compile
     都是进程级全局状态，同进程内切换会互相污染。
  2. 停表前必须同步设备，否则 CUDA 异步会把耗时错记到下一阶段。
     这里通过 cfg.training.benchmark_sync=true 复用 Trainer 里已有的同步点。
  3. 报中位数 **和** 抖动（p90-p50），只报均值会被首步编译和长尾带偏。
  4. 必须有对照组（arm=naive），否则无法判断收益是真实的还是环境波动。

阶梯设计为**累加式**：每个 arm 相对上一个只多开一项，因此相邻两行的比值
就是该项的边际收益。naive 一档刻意关掉所有加速，代表同事原始代码的状态。

复用 Trainer.train_epoch 而非另造单步接口：Phase 1 已在其中做好分段计时
（loader/h2d/fwd/loss/bwd）与 max_steps_per_epoch 截断，重写会引入口径漂移。

用法（在 tmux 里跑；compile 那档首次编译约 10 分钟）:
    python scripts/bench/bench_accel_ladder.py \
        --config configs/config_haidian_p10c_a800_accel.yaml \
        --nproc 8 --steps 12 --output bench/results_phase2/accel_ladder.json

    # 只跑其中几档
    python scripts/bench/bench_accel_ladder.py ... --arms naive,tf32,amp
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

PYTHON = os.environ.get(
    "XUANNV_PYTHON", "/home/heyuhang/miniconda3/envs/hyh-dl/bin/python"
)

# ── 阶梯定义：累加式，每档相对上一档只多开一项 ────────────────────
ARMS: dict[str, dict] = {
    "naive": {
        # 同事原始代码的等效状态：无 TF32、fp32、手写 attention、开 checkpoint
        #
        # ⚠️ allow_tf32=False 真正生效依赖 accel.configure_backend 显式写入
        # torch.backends.cudnn.allow_tf32=False —— 该标志位的 PyTorch 默认值是
        # True，早期版本漏了 else 分支，导致本档卷积仍跑 TF32，把 TF32 的表观
        # 收益从 2.22x 压到 1.12x。改动 configure_backend 时务必保持双向可控。
        "allow_tf32": False,
        "cudnn_benchmark": False,
        "amp": False,
        "fast_attention": False,
        "gradient_checkpointing": True,
        "compile": False,
        "channels_last_1x1_conv": False,
    },
    "tf32": {"allow_tf32": True, "cudnn_benchmark": True},
    "amp": {"amp": True},
    "sdpa": {"fast_attention": True},
    "nockpt": {"gradient_checkpointing": False},
    "chanlast": {"channels_last_1x1_conv": True},
    # compile 分两档：default 编译快且稳，max-autotune-no-cudagraphs 追求极限。
    # 在本机 torch 2.13.0+cu126 上后者会在 inductor select_algorithm 阶段
    # SIGSEGV（8 卡并发 autotune），因此 default 是实际可用档。
    "compile_default": {"compile": True, "compile_mode": "default"},
    "compile": {"compile": True, "compile_mode": "max-autotune-no-cudagraphs"},
}
ARM_ORDER = list(ARMS)

# Trainer 的 step 日志格式，见 src/training/trainer.py 的 step_msg
STEP_RE = re.compile(
    r"\[Step\s+(\d+)/\s*\d+\].*?total=([-\d.]+).*?"
    r"\[t=([\d.]+)s loader=([\d.]+) h2d=([\d.]+) fwd=([\d.]+) loss=([\d.]+) bwd=([\d.]+)"
)


def resolve_arm_config(arm: str) -> dict:
    """把累加式定义展开成该 arm 的完整开关集合。"""
    merged: dict = {}
    for name in ARM_ORDER:
        merged.update(ARMS[name])
        if name == arm:
            return merged
    raise KeyError(f"未知 arm: {arm}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--nproc", type=int, default=8)
    p.add_argument("--steps", type=int, default=12, help="计入统计的步数")
    p.add_argument("--warmup", type=int, default=3, help="丢弃的预热步数")
    p.add_argument("--arms", default=",".join(ARM_ORDER))
    p.add_argument("--output", required=True)
    p.add_argument("--timeout", type=int, default=3600, help="单个 arm 的墙钟上限(秒)")
    return p.parse_args()


def pct(values: list[float], frac: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    idx = min(int(round(frac * (len(s) - 1))), len(s) - 1)
    return s[idx]


def run_arm(arm: str, args: argparse.Namespace, workdir: Path) -> dict:
    """以独立 torchrun 进程跑一个 arm，解析其 step 日志。"""
    overrides = resolve_arm_config(arm)
    total_steps = args.warmup + args.steps

    # 用一个临时 override 配置承载该 arm 的开关，避免命令行透传大量参数
    arm_cfg = workdir / f"arm_{arm}.yaml"
    base = Path(args.config).resolve()
    model_keys = {"fast_attention", "gradient_checkpointing"}
    lines = [
        f"# 自动生成 — arm={arm}，勿手工编辑",
        f"_base_: {base}",
        "",
        "experiment:",
        f"  name: bench_accel_{arm}",
        f"  output_dir: {workdir / arm}",
        "",
        "model:",
    ]
    for k, v in overrides.items():
        if k in model_keys:
            lines.append(f"  {k}: {str(v).lower()}")
    lines += ["", "training:"]
    for k, v in overrides.items():
        if k not in model_keys:
            val = str(v).lower() if isinstance(v, bool) else v
            lines.append(f"  {k}: {val}")
    # benchmark 口径：开同步分段计时，截断步数，关掉 eval/checkpoint 写盘
    lines += [
        "  benchmark_sync: true",
        f"  max_steps_per_epoch: {total_steps}",
        "  epochs: 1",
        "  save_every: 100000",
        "  eval_every: 100000",
        "  full_eval_enabled: false",
    ]
    arm_cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")

    log_path = workdir / f"{arm}.log"
    cmd = [
        PYTHON, "-m", "torch.distributed.run",
        f"--nproc_per_node={args.nproc}",
        "--master_port", str(29600 + ARM_ORDER.index(arm)),
        "scripts/train/train.py",
        "--config", str(arm_cfg),
        "--epochs", "1",
    ]

    print(f"\n{'='*70}\n[arm={arm}] {json.dumps(overrides, ensure_ascii=False)}\n{'='*70}")
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.run(
            cmd, cwd=PROJECT_ROOT, stdout=log,
            stderr=subprocess.STDOUT, timeout=args.timeout,
        )
    wall = time.perf_counter() - t0

    text = log_path.read_text(encoding="utf-8", errors="replace")
    records = []
    for m in STEP_RE.finditer(text):
        records.append({
            "step": int(m.group(1)),
            "total_loss": float(m.group(2)),
            "step_s": float(m.group(3)),
            "loader_s": float(m.group(4)),
            "h2d_s": float(m.group(5)),
            "fwd_s": float(m.group(6)),
            "loss_s": float(m.group(7)),
            "bwd_s": float(m.group(8)),
        })

    kept = [r for r in records if r["step"] >= args.warmup]
    result = {
        "arm": arm,
        "overrides": overrides,
        "returncode": proc.returncode,
        "wall_s": round(wall, 1),
        "log": str(log_path),
        "n_steps_parsed": len(records),
        "n_steps_kept": len(kept),
    }
    if proc.returncode != 0:
        tail = "\n".join(text.strip().splitlines()[-25:])
        result["error_tail"] = tail
        print(f"[arm={arm}] FAILED rc={proc.returncode}\n{tail}")
        return result
    if not kept:
        result["error_tail"] = "\n".join(text.strip().splitlines()[-25:])
        print(f"[arm={arm}] 未解析到有效 step 日志")
        return result

    steps_ms = [r["step_s"] * 1e3 for r in kept]
    result.update({
        "step_ms_p50": round(statistics.median(steps_ms), 1),
        "step_ms_p90": round(pct(steps_ms, 0.90), 1),
        "step_ms_jitter": round(pct(steps_ms, 0.90) - statistics.median(steps_ms), 1),
        "first_step_s": round(records[0]["step_s"], 2) if records else None,
        "loader_ms_p50": round(statistics.median([r["loader_s"] * 1e3 for r in kept]), 2),
        "loader_ms_p99": round(pct([r["loader_s"] * 1e3 for r in kept], 0.99), 2),
        "fwd_ms_p50": round(statistics.median([r["fwd_s"] * 1e3 for r in kept]), 1),
        "bwd_ms_p50": round(statistics.median([r["bwd_s"] * 1e3 for r in kept]), 1),
        "loss_first": records[0]["total_loss"],
        "loss_last": records[-1]["total_loss"],
        "losses": [r["total_loss"] for r in records],
    })
    print(
        f"[arm={arm}] step p50={result['step_ms_p50']}ms "
        f"jitter={result['step_ms_jitter']}ms "
        f"loss {result['loss_first']:.3f} -> {result['loss_last']:.3f} "
        f"({wall:.0f}s wall)"
    )
    return result


def main() -> None:
    args = parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"未知 arm: {a}（可选: {', '.join(ARM_ORDER)}）")

    out_path = Path(args.output)
    workdir = out_path.parent / f"{out_path.stem}_runs"
    workdir.mkdir(parents=True, exist_ok=True)

    results = []
    for arm in arms:
        try:
            results.append(run_arm(arm, args, workdir))
        except subprocess.TimeoutExpired:
            print(f"[arm={arm}] 超时 {args.timeout}s，跳过")
            results.append({"arm": arm, "error": "timeout", "timeout_s": args.timeout})
        # 写入增量结果，避免中途失败丢失前面的数据
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "config": args.config,
                    "nproc": args.nproc,
                    "steps": args.steps,
                    "warmup": args.warmup,
                    "arms": results,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    render_table(results, args.nproc, Path(args.config))
    print(f"\n原始结果: {out_path}")


def render_table(results: list[dict], nproc: int, cfg_path: Path) -> None:
    from src.config import load_config

    cfg = load_config(cfg_path)
    bs = cfg.data.batch_size
    ok = [r for r in results if r.get("step_ms_p50")]

    print(f"\n{'='*84}")
    print(f"加速阶梯（{nproc} 卡 DDP，batch/GPU={bs}，累加式）")
    print(f"{'='*84}")
    header = (
        f"{'arm':<10}{'step_ms':>10}{'jitter':>9}{'fwd_ms':>9}"
        f"{'bwd_ms':>9}{'sample/s':>11}{'vs naive':>10}{'边际':>9}"
    )
    print(header)
    print("-" * 84)

    base = ok[0]["step_ms_p50"] if ok else None
    prev = None
    for r in results:
        arm = r["arm"]
        if not r.get("step_ms_p50"):
            reason = r.get("error") or f"rc={r.get('returncode')}"
            print(f"{arm:<10}{'FAILED':>10}   ({reason})")
            continue
        step = r["step_ms_p50"]
        thr = nproc * bs / (step / 1e3)
        vs_base = f"{base / step:.2f}x" if base else "—"
        marg = f"{prev / step:.3f}x" if prev else "—"
        print(
            f"{arm:<10}{step:>10.1f}{r['step_ms_jitter']:>9.1f}"
            f"{r['fwd_ms_p50']:>9.1f}{r['bwd_ms_p50']:>9.1f}"
            f"{thr:>11.2f}{vs_base:>10}{marg:>9}"
        )
        prev = step
    print("=" * 84)

    print("\nloss 合理性（应单调或抖动下降，不得出现 NaN）")
    print("-" * 84)
    for r in results:
        if r.get("losses"):
            ls = r["losses"]
            bad = any(x != x or abs(x) == float("inf") for x in ls)
            print(
                f"{r['arm']:<10}first={ls[0]:>9.3f}  last={ls[-1]:>9.3f}  "
                f"{'⚠ NaN/Inf' if bad else 'ok'}"
            )
    print("=" * 84)


if __name__ == "__main__":
    main()
