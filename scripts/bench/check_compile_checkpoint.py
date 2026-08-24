#!/usr/bin/env python3
"""验证 torch.compile 开启后 checkpoint 仍可正确保存与加载。

这是 compile 落地里最危险的一处：包装顺序变成
``DDP(OptimizedModule(AEFModel))`` 后，若 state_dict 从错误的层级取出，
每个键都会多一层 ``_orig_mod.`` 或 ``module.`` 前缀。而项目里的
``load_state_dict(..., strict=False)`` 遇到全部键不匹配时**不会报错**，
只会静默地一个参数都不加载 —— 训练看起来正常，实际从随机初始化重新开始。

因此这里做端到端验证，而不只是检查键名：
  1. compile 后保存的 state_dict 键，与未 compile 时逐一相同（无多余前缀）
  2. 保存的权重值与 self.core 完全一致
  3. 存盘 → 改权重 → 读回，能精确恢复
  4. unwrap_model 对 compile/DDP 各种嵌套组合都返回原始模型

用法（单卡即可，DDP 需要 1 个进程组）:
    /home/heyuhang/miniconda3/envs/hyh-dl/bin/python \
        -m torch.distributed.run --nproc_per_node=1 --master_port 29777 \
        scripts/bench/check_compile_checkpoint.py \
        --config configs/config_haidian_p10c_a800_accel.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.distributed as dist

from src.config import load_config
from src.utils.accel import unwrap_model
from src.utils.device import distributed_backend, resolve_device_type, set_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    return p.parse_args()


def check_unwrap_shapes() -> list[tuple[str, bool, str]]:
    """unwrap_model 对各种包装组合都应回到原始 module。"""
    from torch import nn

    results = []
    base = nn.Linear(4, 4)

    results.append(("unwrap(raw)", unwrap_model(base) is base, ""))

    compiled = torch.compile(base)
    got = unwrap_model(compiled)
    results.append(("unwrap(compile(m))", got is base, f"got {type(got).__name__}"))
    return results


def main() -> None:
    args = parse_args()
    device_type = resolve_device_type("auto")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    set_device(device_type, local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend=distributed_backend(device_type))

    cfg = load_config(args.config)
    # 结构相关字段保持配置原值；只在本检查里缩小规模以加快编译
    cfg.training.full_eval_enabled = False

    results: list[tuple[str, bool, str]] = []
    results += check_unwrap_shapes()

    from src.training.trainer import DDPv13Trainer

    # ── 参照组：不开 compile ──
    cfg.training.compile = False
    ref = DDPv13Trainer(cfg, local_rank=local_rank, device_type=device_type)
    ref_keys = sorted(ref.core.state_dict().keys())
    del ref
    torch.cuda.empty_cache()

    # ── 实验组：开 compile ──
    cfg.training.compile = True
    tr = DDPv13Trainer(cfg, local_rank=local_rank, device_type=device_type)

    # 1) 包装顺序：DDP 在外，OptimizedModule 在内
    outer = type(tr.model).__name__
    inner = type(tr.model.module).__name__
    results.append((
        "包装顺序 DDP(OptimizedModule(...))",
        outer == "DistributedDataParallel" and inner == "OptimizedModule",
        f"{outer}({inner}(...))",
    ))

    # 2) unwrap 回到 self.core
    results.append(("unwrap_model(self.model) is self.core",
                    unwrap_model(tr.model) is tr.core, ""))

    # 3) 键名与未 compile 时完全一致（无 _orig_mod. / module. 前缀）
    got_keys = sorted(tr.core.state_dict().keys())
    same = got_keys == ref_keys
    bad = [k for k in got_keys if "_orig_mod" in k or k.startswith("module.")]
    results.append((
        f"state_dict 键与非 compile 一致 ({len(got_keys)} 键)",
        same and not bad,
        f"污染键 {bad[:3]}" if bad else ("键集合不同" if not same else ""),
    ))

    # 4) 端到端存盘 → 破坏权重 → 读回
    probe = "bottleneck.to_embedding.weight"
    sd = tr.core.state_dict()
    if probe not in sd:
        probe = next(k for k, v in sd.items() if v.dtype.is_floating_point and v.numel() > 8)

    original = sd[probe].detach().clone()
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "epoch_0.pt"
        tr.output_dir = Path(td)
        tr.save_checkpoint(epoch=0, losses={"total": 1.0})
        saved = sorted(Path(td).glob("*.pt"))
        results.append((f"save_checkpoint 产出文件", len(saved) == 1,
                        f"{[p.name for p in saved]}"))

        if saved:
            blob = torch.load(saved[0], map_location="cpu", weights_only=True)
            file_keys = sorted(blob["model_state_dict"].keys())
            file_bad = [k for k in file_keys if "_orig_mod" in k]
            results.append((
                "落盘 state_dict 无 _orig_mod 前缀",
                not file_bad and file_keys == ref_keys,
                f"污染键 {file_bad[:3]}" if file_bad else "",
            ))
            # 存盘值 == 内存值
            d_save = (blob["model_state_dict"][probe].to(original.device)
                      - original).abs().max().item()
            results.append((f"落盘权重值一致 ({probe})", d_save == 0.0, f"max|diff|={d_save:.3e}"))

            # 破坏权重后读回，必须精确恢复
            with torch.no_grad():
                tr.core.state_dict()[probe].add_(1.0)
            perturbed = tr.core.state_dict()[probe].detach().clone()
            assert (perturbed - original).abs().max().item() > 0.5, "扰动未生效"

            tr.load_checkpoint(str(saved[0]))
            restored = tr.core.state_dict()[probe].detach()
            d_load = (restored - original).abs().max().item()
            results.append((
                "load_checkpoint 精确恢复权重",
                d_load == 0.0,
                f"max|diff|={d_load:.3e}",
            ))

    if dist.get_rank() == 0:
        print("\n" + "=" * 76)
        print("compile + checkpoint 兼容性检查")
        print("=" * 76)
        for name, ok, note in results:
            flag = "PASS" if ok else "FAIL"
            print(f"  [{flag}] {name}" + (f"  — {note}" if note else ""))
        print("=" * 76)
        n_fail = sum(1 for _, ok, _ in results if not ok)
        if n_fail:
            print(f"\n{n_fail} 项失败：compile 会写出加载不回来的 checkpoint，不可用于长训。")
        else:
            print(f"\n全部 {len(results)} 项通过。")

    dist.barrier()
    dist.destroy_process_group()
    if any(not ok for _, ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
