# 仓库结构与迁移指南（2026-08-18）

## 本次整理结论

这个仓库不是单一版本的产品代码，而是长期研究实验的累积。混乱主要来自四类内容混放：活跃训练链路、历史配置、生产交付代码、一次性数据与可视化脚本。本次整理采用低风险策略，不批量删除历史实验，不修改只读的 `archive/`，先明确边界并清理仓库根目录。

当前活跃分支为 `haidian-train-accel`，目标是基于海淀分支继续做训练加速。分支上的基线行为仍需通过快速训练和下游指标确认，不能仅根据文件名判断配置优劣。

## 代码边界

| 路径 | 状态 | 维护方式 |
| --- | --- | --- |
| `src/` | 活跃 | 模型、数据、训练、推理的核心实现 |
| `scripts/train/train.py` | 活跃 | 唯一标准训练入口 |
| `scripts/train/launch_v13.sh` | 活跃 | NPU 检查与 tmux 启动 |
| `scripts/eval/` | 活跃 | 提取 embedding 和下游评估 |
| `preprocessing/` | 活跃 | 可复用的完整预处理流水线 |
| `scripts/preprocessing/one_off/` | 手工工具 | 特定批次数据处理，不作为通用流水线 |
| `scripts/visualize/one_off/` | 手工工具 | 论文图、诊断图及历史验证脚本 |
| `production/` | 独立交付 | 按子目录 README 使用，不反向依赖训练实验 |
| `archive/` | 只读 | 废弃实现，仅用于追溯，不得修改或运行 |

## 根目录规则

仓库根目录只保留项目级入口和元数据：

- `README.md`
- `AGENTS.md`
- `pyproject.toml`
- `.gitignore`

新的 Python 脚本必须放进 `src/`、`scripts/` 或 `preprocessing/`。一次性脚本使用 `one_off/`，生成的图片、日志和模型不得写到仓库根目录。

## 服务器迁移检查

Git 只迁移代码和小型清单，不迁移 `data_raw/`、`statistics/`、`outputs/` 和 checkpoint。在新服务器上按以下顺序核对：

1. 激活 `xuannv` 环境并执行 `pip install -e .`。
2. 核对 `data_raw/haidian/scenes` 和 `statistics/haidian` 是否存在。
3. 核对配置中除 `manifest_path` 外的本地数据、teacher token、输出目录和 checkpoint 路径。
4. 保持 `manifest_path` 指向项目内海淀 scenes，保持 `filter_2025_monthly: false`。
5. 快速配置只验证流程；全量海淀训练使用全部 320 个 patch。
6. 启动前运行 `npu-smi info`，训练统一通过 tmux。

训练入口和周期评估现在会从脚本位置推导项目根目录，不再要求仓库必须位于 `/workspace/xuannv`。历史脚本中的绝对路径仍可能存在，执行 `one_off/` 脚本前必须人工检查。

## 配置维护

配置仍保留在扁平目录中，因为大量 checkpoint、命令记录和文档可能引用原路径，批量移动会产生高风险断链。新增实验建议：

1. 从最接近的已验证配置继承，而不是复制整份文件。
2. 名称包含区域、机制和版本，例如 `config_haidian_accel_v1.yaml`。
3. 快速版本使用 `_quick` 后缀，显式限制 `max_patches` 或 `max_steps_per_epoch`。
4. 在 `configs/CONFIG_CATALOG_20260818.md` 登记用途和基线 checkpoint。
5. 配置加载器会警告未识别字段；警告意味着该字段不会生效，不能忽略。

本次审计的 50 份 YAML 均能完成语法加载，但其中 47 份历史配置含有当前数据类不识别的字段。当前无警告的海淀配置为 `config_haidian_v42_planet.yaml`、`config_multires_v1.yaml` 和继承它的 `config_multires_v1_quick.yaml`。旧配置应作为实验记录看待，复用前先消除加载警告。

代码、脚本和配置中仍有超过百个文件包含 `/workspace/xuannv` 一类旧服务器绝对路径，主要集中于历史评估、下载和生产交付脚本。本次只修复标准训练/评估链路以及移出的 one-off 脚本；其余路径应在真正复用对应功能时，结合数据部署方式逐项迁移，不能全局字符串替换。

## 后续训练加速建议

仓库结构整理完成后，训练加速应按可测量顺序进行：

1. 用 `scripts/profile_train_step.py` 建立单 step 基线。
2. 分别记录数据预加载、前向、反向、优化器和周期评估耗时。
3. 优先处理 NPU/CPU 同步、重复数据解码和过密评估。
4. 每次只改变一个机制，使用同一 quick 配置对比吞吐与显存。
5. 加速改动通过后，再用 320 patch 全量海淀配置验证指标无退化。

## 本次移动

- 根目录数据处理脚本移动到 `scripts/preprocessing/one_off/`。
- 根目录可视化脚本移动到 `scripts/visualize/one_off/`。
- 三张诊断图移动到 `docs/references/charts/diagnostics/`。
- 海淀原始标注压缩包移动到 `haidian_label/source/`。
- 海淀场景清单移动到 `configs/`。
- 删除两个已跟踪的 `.bak` 备份文件；历史版本由 Git 保留。
