#!/usr/bin/env python3
"""解析历史训练日志并识别计时口径是否可信。

bench_dataloader / bench_step 分别测 I/O 与算力的独立上限；
本脚本读取真实 DDP 训练产生的日志，回答"实际跑起来慢在哪"。

旧训练日志在 DataLoader 取 batch 之后才开始计时，且 CUDA 阶段没有同步。
因此只能观察抖动和 stall，不能据此计算 GPU 空转率或做瓶颈归因。

用法:
    python scripts/bench/bench_epoch.py --log bench/baseline_7gpu.log
    python scripts/bench/bench_epoch.py --log <log> --world-size 7 \
        --target-epochs 800 --output bench/epoch.json
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_utils import fmt_table, write_report

STEP_RE = re.compile(
    r"\[Step\s+(?P<step>\d+)/(?P<total>\d+)\].*?"
    r"\[t=(?P<t>[\d.]+)s\s+data=(?P<data>[\d.]+)\s+fwd=(?P<fwd>[\d.]+)\s+"
    r"loss=(?P<loss>[\d.]+)\s+bwd=(?P<bwd>[\d.]+)\]"
)
SYNC_STEP_RE = re.compile(
    r"\[Step\s+(?P<step>\d+)/(?P<total>\d+)\].*?"
    r"\[t=(?P<t>[\d.]+)s\s+loader=(?P<loader>[\d.]+)\s+h2d=(?P<h2d>[\d.]+)\s+"
    r"fwd=(?P<fwd>[\d.]+)\s+loss=(?P<loss>[\d.]+)\s+bwd=(?P<bwd>[\d.]+)\s+"
    r"sync=(?P<sync>[01])\]"
)
EPOCH_RE = re.compile(
    r"Epoch\s+(?P<epoch>\d+)/(?P<total>\d+).*?time=(?P<time>[\d.]+)s"
)
INFO_RE = {
    "world_size": re.compile(r"World size:\s*(\d+)"),
    "batch_size": re.compile(r"Batch size \(per GPU\):\s*(\d+)"),
    "num_workers": re.compile(r"Num workers:\s*(\d+)"),
    "total_patches": re.compile(r"Total patches:\s*(\d+)"),
    "epochs": re.compile(r"Epochs:\s*(\d+)"),
}


# 行缓冲输出：benchmark 常在后台运行，需要日志实时可见
try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True, help="训练日志路径")
    p.add_argument("--world-size", type=int, default=None, help="覆盖日志中的 world size")
    p.add_argument("--target-epochs", type=int, default=None,
                   help="推算全量训练耗时用的目标 epoch 数，默认取日志中的配置")
    p.add_argument("--skip-steps", type=int, default=1,
                   help="统计时跳过前 N 步（预热），默认 1")
    p.add_argument("--output", type=str, default=None)
    return p.parse_args()


def parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    info: dict[str, int] = {}
    for key, rx in INFO_RE.items():
        m = rx.search(text)
        if m:
            info[key] = int(m.group(1))

    synchronized_steps = [
        {
            "step": int(m.group("step")),
            "steps_per_epoch": int(m.group("total")),
            "total": float(m.group("t")),
            "loader": float(m.group("loader")),
            "h2d": float(m.group("h2d")),
            "data": float(m.group("h2d")),
            "fwd": float(m.group("fwd")),
            "loss": float(m.group("loss")),
            "bwd": float(m.group("bwd")),
            "sync": bool(int(m.group("sync"))),
        }
        for m in SYNC_STEP_RE.finditer(text)
    ]
    legacy_steps = [
        {
            "step": int(m.group("step")),
            "steps_per_epoch": int(m.group("total")),
            "total": float(m.group("t")),
            "data": float(m.group("data")),
            "fwd": float(m.group("fwd")),
            "loss": float(m.group("loss")),
            "bwd": float(m.group("bwd")),
        }
        for m in STEP_RE.finditer(text)
    ]
    steps = synchronized_steps or legacy_steps
    timing_valid = bool(synchronized_steps) and all(step["sync"] for step in steps)
    epochs = [
        {"epoch": int(m.group("epoch")), "time_s": float(m.group("time"))}
        for m in EPOCH_RE.finditer(text)
    ]
    crashed = "ChildFailedError" in text or "Traceback" in text
    return {
        "info": info,
        "steps": steps,
        "epochs": epochs,
        "crashed": crashed,
        "timing_valid": timing_valid,
    }


def stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    s = sorted(values)
    return {
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "min": s[0],
        "max": s[-1],
        "p90": s[min(len(s) - 1, int(len(s) * 0.9))],
        "n": len(values),
    }


def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h{int((seconds % 3600) // 60):02d}m"
    return f"{seconds / 86400:.1f}d"


def main():
    args = parse_args()
    path = Path(args.log)
    if not path.exists():
        raise SystemExit(f"日志不存在: {path}")

    parsed = parse_log(path)
    info, steps, epochs = parsed["info"], parsed["steps"], parsed["epochs"]

    print("=" * 72)
    print("  End-to-End Epoch Benchmark")
    print("=" * 72)
    print(f"  日志      : {path}")
    if parsed["crashed"]:
        print("  ⚠ 日志中检测到异常堆栈，以下数字可能只覆盖崩溃前的步数")
    if not steps:
        raise SystemExit("日志中没有可解析的 [Step ...] 行")

    world = args.world_size or info.get("world_size", 1)
    bs = info.get("batch_size", 0)
    spe = steps[0]["steps_per_epoch"]
    print(f"  world_size: {world}   batch/GPU: {bs}   "
          f"有效 batch: {bs * world}")
    print(f"  num_workers: {info.get('num_workers', '?')}   "
          f"patches: {info.get('total_patches', '?')}   "
          f"steps/epoch: {spe}")
    print()

    useful = steps[args.skip_steps:] or steps
    first = steps[0]

    # ---- 阶段分解 ----
    print(f"[1/4] Step 阶段分解（跳过前 {args.skip_steps} 步，n={len(useful)}）")
    phase_names = ["total"]
    if "loader" in useful[0]:
        phase_names.extend(("loader", "h2d"))
    else:
        phase_names.append("data")
    phase_names.extend(("fwd", "loss", "bwd"))
    phases = {key: stats([step[key] for step in useful]) for key in phase_names}
    med_total = phases["total"]["median"] or 1e-9
    rows = []
    labels = {
        "total": "step 总耗时",
        "loader": "loader_wait",
        "h2d": "H2D",
        "data": "data (旧口径 H2D)",
        "fwd": "forward",
        "loss": "loss",
        "bwd": "backward/optimizer",
    }
    for name in phase_names:
        label = labels[name]
        st = phases[name]
        share = "" if name == "total" else f"{st['median']/med_total*100:5.1f}%"
        rows.append([label, f"{st['median']:.3f}", f"{st['p90']:.3f}",
                     f"{st['max']:.3f}", share])
    print(fmt_table(rows, ["阶段", "中位数(s)", "p90(s)", "最大(s)", "占比"]))
    print()

    # ---- 计时有效性 ----
    print("[2/4] 计时口径审计")
    compute = sum(phases[k]["median"] for k in ("fwd", "loss", "bwd"))
    if parsed["timing_valid"]:
        loader_time = phases["loader"]["median"]
        h2d_time = phases["h2d"]["median"]
        accounted = loader_time + h2d_time + compute
        print("  ✓ loader_wait 已计入 step 总耗时")
        print("  ✓ CUDA 阶段启用了同步测量")
        print(f"  loader={loader_time:.3f}s ({loader_time / med_total * 100:.1f}%)")
        print(f"  GPU阶段={compute + h2d_time:.3f}s "
              f"({(compute + h2d_time) / med_total * 100:.1f}%)")
        print(f"  阶段和/step={accounted / med_total:.3f}")
    else:
        print("  ✗ loader_wait 未计入 step 总耗时或 sync=0")
        print("  ✗ forward/loss/backward 未做 CUDA 同步")
        print("  ✗ DDP 慢 rank 等待可能被错误记到 loss 或 backward")
        legacy_data = phases.get("data", {}).get("median", 0.0)
        print(f"  旧口径阶段和={compute + legacy_data:.3f}s，"
              f"step 中位数={med_total:.3f}s，仅用于发现计时污染")
        print("  → 禁止根据本日志自动判断算力受限或数据受限")
    print()

    # ---- 首步惩罚与稳定性 ----
    print("[3/4] 首步惩罚与稳定性")
    penalty = first["total"] - phases["total"]["median"]
    print(f"  首步耗时      : {first['total']:.2f}s")
    print(f"  稳态中位数    : {phases['total']['median']:.3f}s")
    print(f"  一次性惩罚    : {penalty:.2f}s "
          f"({penalty/max(phases['total']['median'],1e-9):.0f}× 稳态步)")
    jitter = phases["total"]["p90"] / max(phases["total"]["median"], 1e-9)
    print(f"  抖动 p90/中位 : {jitter:.2f}×"
          + ("   ← 抖动明显，通常是 I/O 争抢" if jitter > 1.5 else ""))
    print()

    # ---- 有效信息 ----
    print("[4/4] 可用信息与限制")
    samples_per_step = bs * world
    throughput = samples_per_step / med_total if parsed["timing_valid"] else None
    rows = [
        ["有效 step 数", str(len(useful)), "可用于观察 stall 分布"],
        ["日志最大 step", f"{phases['total']['max']:.2f}s", "包含 DDP 间接等待"],
        ["epoch 实测中位数",
         fmt_duration(statistics.median([e["time_s"] for e in epochs]))
         if epochs else "—",
         f"n={len(epochs)}"],
        [
            "稳态吞吐",
            f"{throughput:.2f} samples/s" if throughput is not None else "不可计算",
            "同步短跑口径" if throughput is not None else "loader_wait 缺失",
        ],
    ]
    print(fmt_table(rows, ["指标", "值", "备注"]))

    payload = {
        "log": str(path),
        "crashed": parsed["crashed"],
        "info": info,
        "world_size": world,
        "steps_per_epoch": spe,
        "phases": phases,
        "timing_valid_for_bottleneck_classification": parsed["timing_valid"],
        "timing_issues": [] if parsed["timing_valid"] else [
            "loader_wait_missing_or_unsynchronized",
            "cuda_phases_unsynchronized",
            "ddp_wait_misattributed",
        ],
        "first_step_penalty_s": penalty,
        "jitter_p90_over_median": jitter,
        "throughput_samples_per_s": throughput,
        "epoch_times_s": [e["time_s"] for e in epochs],
        "epoch_estimate_s": None,
    }
    if args.output:
        print(f"\n报告已写入: {write_report(payload, args.output)}")


if __name__ == "__main__":
    main()
