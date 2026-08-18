# xuannv

面向多源遥感时序的通用表征学习项目，运行于 Huawei Ascend NPU。当前分支 `haidian-train-accel` 用于梳理海淀训练链路并开展训练加速。

## 核心链路

```text
YAML 配置
  -> scripts/train/train.py
  -> src/data + src/models + src/training
  -> outputs/{experiment_name}
  -> scripts/eval
```

## 目录导航

| 目录 | 用途 |
| --- | --- |
| `configs/` | 训练配置及配置索引 |
| `src/` | 数据、模型、训练和推理核心代码 |
| `scripts/train/` | 唯一活跃训练入口与 tmux 启动器 |
| `scripts/eval/` | embedding、kNN、AUC 与下游评估 |
| `scripts/preprocessing/` | 数据预处理辅助脚本 |
| `preprocessing/` | JSON 驱动的完整预处理流水线 |
| `production/` | 生产推理封装，说明见该目录 README |
| `docs/` | 设计、实验和仓库维护文档 |
| `archive/` | 废弃代码，只读参考，不参与运行 |

更详细的边界和维护建议见 [仓库指南](docs/REPOSITORY_GUIDE_20260818.md)、[配置索引](configs/CONFIG_CATALOG_20260818.md) 和 [脚本索引](scripts/SCRIPT_CATALOG_20260818.md)。

## 环境

- Python 3.11
- PyTorch 2.1.0 + `torch_npu` 2.1.0.post18
- 8 × Huawei Ascend 910B4，DDP 后端为 `hccl`

```bash
conda activate xuannv
pip install -e .
```

## 启动海淀训练

启动器会先展示 `npu-smi info`，并在 tmux 中执行训练：

```bash
bash scripts/train/launch_v13.sh \
  --config configs/config_haidian_v42_planet.yaml \
  --npus 0,1,2,3 \
  --session haidian_train_accel
```

查看训练状态：

```bash
tmux capture-pane -t haidian_train_accel -p | tail -30
```

如需直接调试入口，可在确认 NPU 空闲后执行：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
torchrun --nproc_per_node=2 scripts/train/train.py \
  --config configs/config_multires_v1_quick.yaml --save-every 1
```

全量海淀训练必须使用 320 个 patch；快速配置只用于验证流程。

## 评估

```bash
bash scripts/eval/launch_eval.sh \
  --checkpoint outputs/<experiment>/epoch_40.pt \
  --mode all
```

不同服务器上的数据、统计量和 checkpoint 不会随 Git 迁移。迁移后先核对配置中的本地路径，`manifest_path` 和 `filter_2025_monthly` 按项目约束保持不变。

## 开发约束

- 活跃训练入口只有 `scripts/train/train.py`。
- 新的一次性脚本放入相应 `one_off/` 目录，不再堆到仓库根目录。
- `archive/` 只读；不要从归档脚本启动训练。
- 训练使用 tmux，禁止使用 nohup。
- 重大修改先跑快速配置，再进行全量训练和下游评估。

完整项目背景、模型接口和运维规则见 [AGENTS.md](AGENTS.md)。
