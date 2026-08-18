# 脚本索引（2026-08-18）

## 标准入口

| 脚本 | 用途 |
| --- | --- |
| `train/train.py` | 唯一活跃的 DDP 训练入口 |
| `train/launch_v13.sh` | 检查 NPU 并通过 tmux 启动训练 |
| `eval/launch_eval.sh` | embedding、kNN 和 AUC 一站式评估 |
| `eval/run_periodic_eval.py` | 训练中的周期下游评估 |
| `../preprocessing/run.py` | JSON 驱动的标准预处理入口 |
| `test_smoke.py` | 数据、前向与损失的冒烟测试 |
| `profile_train_step.py` | 单卡训练 step 性能分析 |

## 专项目录

| 目录 | 内容 |
| --- | --- |
| `eval/` | 下游评估、embedding 提取、AUC、few-shot |
| `distill/` | AEF/OlmoEarth teacher 数据生成 |
| `preprocessing/` | 统计、云筛选和下载辅助工具 |
| `visualize/` | 可复用可视化工具 |
| `ablation/` | 消融实验 |
| `debug/` | 诊断脚本，不作为训练入口 |

## 一次性脚本

`preprocessing/one_off/` 和 `visualize/one_off/` 中的脚本来自历史服务器或特定数据批次，可能包含绝对路径、固定 patch ID 或未迁移依赖。它们仅用于人工参考，运行前必须检查：

1. 输入与输出路径是否位于当前项目。
2. 数据源、坐标系和时间范围是否匹配。
3. import 是否仍存在。
4. 输出是否会覆盖已有数据。

一次性脚本不应被标准训练、评估或生产代码 import。

## 禁用入口

- 不从 `archive/` 运行任何训练脚本。
- 不使用文档中遗留的 `train_xuannv_v2.py` 或 `train_ddp_v13.py`；它们不是当前入口。
- 不使用 nohup 启动训练。
