# 海淀区域特定代码归档

本目录包含海淀区域训练和评估的历史代码，在迁移到全国训练后归档。

## 归档时间

2026-08-19

## 内容

### 配置文件 (`configs/`)
- `config_haidian_v1.yaml` - 最早期海淀配置
- `config_haidian_v24.yaml` ~ `v35.yaml` - 中期实验配置
- `config_haidian_v38.yaml` ~ `v42_planet.yaml` - 后期实验配置
- 共 19 个历史配置文件

**保留在主仓库：** 
- `config_haidian_v36.yaml`, `v37.yaml` - 最新稳定版本
- `config_haidian_p10c_a800.yaml` 系列 - A800 训练配置（当前活跃）

### 评估脚本 (`eval_scripts/`)
- `convert_haidian_npz.py` - 海淀 embedding 格式转换
- `evaluate_haidian2026_labels.py` - 2026 标注数据评估
- `extract_haidian_embeddings.py` - 海淀 embedding 提取
- `mlp_eval_haidian.py` - MLP 头评估
- `quick_eval_haidian.py` - 快速评估
- `train_haidian_mlp_heads.py` - MLP 头训练
- `visualize_haidian2026_predictions.py` - 预测可视化

### 标注数据 (`haidian_label/`)
- 63 个 patch 的 2026 年标注数据
- 6 个下游任务类别（拆除、道路变化、工地、建筑用地、农用地、违建）
- 标注格式：labelme JSON
- 参考文档：`说明文档.docx`

### 生产代码 (`production_v1/`)
- 海淀 v1 模型的生产推理封装
- 包含推理引擎和部署配置

## 用途

1. **参考区域训练的配置模式** - 为全国训练配置提供模板
2. **复现海淀实验结果** - 用于对比和验证
3. **作为全国训练的对比基准** - 评估模型在区域 vs 全国数据上的表现差异

## 注意事项

- ⚠️ 这些代码**仅供参考，不再主动维护**
- 归档的配置可能依赖已移除的数据路径，使用前需要调整
- 海淀标注数据评估脚本与当前主干评估流程不兼容，需要独立运行
- 生产代码基于旧版模型接口，可能与当前版本不兼容

## 相关文档

- 海淀实验总结见 `docs/archive/` 中的历史文档
- 最新海淀配置说明见主仓库 `README.md`
- 全国迁移指南见 `docs/NATIONAL_MIGRATION_GUIDE.md`（待创建）
