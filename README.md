# xuannv

面向多源遥感时序的通用表征学习项目。当前分支 `haidian-train-accel` 以本服务器的 NVIDIA A800 为主训练平台，同时保留 Huawei Ascend NPU 兼容能力。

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

## 本服务器环境

- conda 环境：`hyh-dl`
- Python 3.10，CUDA 版 PyTorch
- 8 × NVIDIA A800-SXM4-80GB，DDP 后端为 `nccl`
- 设备后端默认自动识别：A800 使用 CUDA，Ascend 使用 NPU

```bash
conda activate hyh-dl
pip install -e .
```

## 最新海淀训练

生产配置基于数据包的最新 `haidian_embedding_v1.yaml` 整理，使用完整 320 个 patch、2025-12 至 2026-05 六个月、五路输入和 13 个 OSM 弱语义任务：

```bash
bash scripts/train/launch_haidian_p10c_a800.sh
```

启动器会先检查所选 GPU 显存占用，再在 tmux 中运行。默认避开当前有服务的 GPU 0，使用物理 GPU 1-7；可通过 `--gpus` 覆盖。

查看训练状态：

```bash
/home/heyuhang/miniconda3/envs/hyh-dl/bin/tmux \
  capture-pane -t haidian_p10c_a800 -p | tail -30
```

单卡快速验证：

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/test_smoke.py \
  --config configs/config_haidian_p10c_a800_quick.yaml \
  --device-backend cuda
```

全量海淀训练必须使用 320 个 patch；快速配置只用于验证流程。

详细环境结论、配置映射和已验证命令见 [A800 适配说明](docs/A800_SERVER_ADAPTATION_20260818.md)。原 Ascend 启动方式仍保留在 `scripts/train/launch_v13.sh`。

## 评估

```bash
bash scripts/eval/launch_eval.sh \
  --checkpoint outputs/<experiment>/epoch_40.pt \
  --mode all
```

不同服务器上的数据、统计量和 checkpoint 不会随 Git 迁移。当前 A800 配置已指向 `/data/heyuhang/dataset/haidian_embedding_v1_p10c_filtered_training_data_202512_202605/`；迁移后需要同步修改服务器配置中的本地路径。

## 开发约束

- 活跃训练入口只有 `scripts/train/train.py`。
- 新的一次性脚本放入相应 `one_off/` 目录，不再堆到仓库根目录。
- `archive/` 只读；不要从归档脚本启动训练。
- 训练使用 tmux，禁止使用 nohup。
- 重大修改先跑快速配置，再进行全量训练和下游评估。

完整项目背景、模型接口和运维规则见 [AGENTS.md](AGENTS.md)。
