# 配置索引（2026-08-18）

配置数量较多，文件名中的版本号只表示实验演进，不保证越新越好。运行前必须检查继承关系、数据路径、patch 数量和 checkpoint 兼容性。

## 当前关注配置

| 配置 | 用途 | 备注 |
| --- | --- | --- |
| `config_haidian_v42_planet.yaml` | 当前海淀五源/Planet 实验 | `launch_v13.sh` 默认配置，仍需建立加速基线 |
| `config_multires_v1.yaml` | 海淀多分辨率参考基线 | 已有较好的海淀下游结果，适合做正确性对照 |
| `config_multires_v1_quick.yaml` | v1 快速验证 | 只验证训练链路，不代表全量指标 |
| `config_multires_v2_quick.yaml` | v2 快速验证 | 用于 v2 流程检查 |
| `config_multires_v2c_quick.yaml` | v2c 快速验证 | 用于 v2c 流程检查 |
| `config_multires_v2d_quick.yaml` | v2d 快速验证 | 用于 v2d 流程检查 |

## 区域与蒸馏配置

| 配置组 | 用途 |
| --- | --- |
| `config.yaml` | 哈尔滨基础训练配置 |
| `config_harbin_distill_v1.yaml` | 哈尔滨蒸馏训练 |
| `config_harbin_distill_smoke.yaml` | 哈尔滨蒸馏冒烟验证 |
| `config_dual_teacher_v1.yaml` | 双教师蒸馏实验 |
| `config_dual_teacher_v1_quick.yaml` | 双教师快速验证 |
| `config_recon_distill_v1.yaml` | 重建蒸馏实验 |
| `config_aef_haidian.yaml` | 海淀 AEF 对照实验 |

## 历史实验系列

以下配置为研究轨迹，暂不删除，也不建议直接作为新实验起点：

- `config_haidian_v1.yaml`、`config_haidian_v24.yaml` 至 `config_haidian_v41.yaml`
- `config_v14_anti_collapse.yaml` 至 `config_v19_fix_collapse.yaml`
- `config_v27_quick_diag.yaml` 至 `config_v29_quick_diag.yaml`
- `config_multires_v2.yaml`、`config_multires_v2b.yaml`、`config_multires_v2c.yaml`、`config_multires_v2d.yaml`
- `v14/v14_multi_baseline.yaml`

判断历史配置是否有效时，应同时查看对应 commit、训练日志和 checkpoint；不要根据文件编号推断。

## 数据清单

| 文件 | 用途 |
| --- | --- |
| `haidian_scenes_manifest_v1.txt` | 海淀场景清单 |
| `harbin_only_manifest.json` | 哈尔滨单区域清单 |
| `multi_region_manifest.json` | 多区域混合清单 |
| `mini_batch_manifest.json` | 小规模诊断清单 |
| `mini_batch_patches.json` | 小规模 patch 列表 |

## 新配置检查表

- 海淀全量训练：`data.num_samples` 对应 320 个 patch。
- 哈尔滨全量训练：`data.num_samples` 对应 424 个 patch。
- `manifest_path` 保持项目约定路径，不因服务器迁移随意改写。
- `filter_2025_monthly` 保持 `false`。
- 配置加载出现“未识别字段”警告时先修复字段，不要直接开训。
- 实验输出名遵循 `{前缀}_{版本}_{实验名}_{MMDD}`。
