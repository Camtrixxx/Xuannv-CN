# xuannv 仓库精简计划

> 从海淀区域训练扩展到全国训练的仓库清理方案
> 日期：2026-08-19

## 一、立即删除（减小 Git 仓库体积）

### 1.1 大文件资料（~960MB，建议移至外部存储）

```bash
# 移出 Git 追踪，转移到外部文档库或云盘
git rm -r --cached docs/references/earth_embedding_papers/  # 934MB 论文集
git rm --cached docs/references/aef_paper.pdf              # 25MB
git rm --cached docs/references/玄女底座汇报_v5.pptx        # 1.3MB

# 保留到本地但不追踪
mkdir -p ../xuannv_archive_docs
mv docs/references/earth_embedding_papers ../xuannv_archive_docs/
mv docs/references/aef_paper.pdf ../xuannv_archive_docs/
mv docs/references/玄女底座汇报_v5.pptx ../xuannv_archive_docs/

# 在 docs/references/README.md 中添加说明链接
```

**原因：** 这些文件对代码运行无影响，属于参考资料，不应纳入版本控制。

### 1.2 AI 助手冗余配置（二选一）

```bash
# 如果主要使用 Claude/Copilot，删除 Kimi 配置
git rm -r .kimi/

# 或者如果主要使用 Kimi，删除 GitHub Copilot 配置
git rm -r .github/copilot-instructions.md .github/skills/
```

**原因：** 两套 AI 助手配置功能重复，维护成本高。建议保留主要使用的一套。

### 1.3 海淀区域特定内容（迁移到全国架构前先归档）

```bash
# 归档海淀标注数据到 archive/
mkdir -p archive/haidian_specific
git mv haidian_label/ archive/haidian_specific/
git mv production/v1_haidian/ archive/haidian_specific/production_v1/

# 归档海淀特定评估脚本
mkdir -p archive/haidian_specific/eval_scripts
git mv scripts/eval/*haidian* archive/haidian_specific/eval_scripts/

# 归档旧版海淀配置（保留最新的 2-3 个即可）
mkdir -p archive/haidian_specific/configs
git mv configs/config_haidian_v{1..23}.yaml archive/haidian_specific/configs/ 2>/dev/null
git mv configs/config_haidian_v{24..35}.yaml archive/haidian_specific/configs/
# 保留 v36, v37 和 p10c_a800 系列作为迁移参考
```

**原因：** 转向全国数据后，海淀特定的标注、评估流程不再是主干功能。

## 二、整合与重命名（提升可维护性）

### 2.1 配置文件整合

```bash
# 清理冗余配置，建立清晰的配置体系
cd configs/

# 建议的全国训练配置体系：
# configs/
#   ├── base/
#   │   ├── model_base.yaml          # 模型基础配置
#   │   ├── training_base.yaml       # 训练基础配置
#   │   └── data_base.yaml           # 数据基础配置
#   ├── regional/                    # 区域实验配置（可选）
#   │   ├── haidian_p10c_a800.yaml
#   │   └── haidian_p10c_a800_quick.yaml
#   ├── national/                    # 全国配置（新增）
#   │   ├── national_china_full.yaml
#   │   └── national_china_quick.yaml
#   └── config.yaml -> national/national_china_full.yaml  # 软链接到当前活跃配置

mkdir -p base regional national
# 将当前 config.yaml 作为基础配置重构
```

### 2.2 文档整合

```bash
# 归档过时的计划文档
git mv docs/PLAN_*.md docs/archive/plans/
git mv docs/*_20260[56]*.md docs/archive/legacy_plans/

# 保留核心文档：
# - README.md
# - AGENTS.md
# - docs/REPOSITORY_GUIDE_20260818.md
# - docs/A800_SERVER_ADAPTATION_20260818.md
# - docs/BUG_FIX_LOG.md
# - docs/PROJECT_STATUS.md（更新为全国版本）

# 创建简明的全国迁移文档
touch docs/NATIONAL_MIGRATION_GUIDE.md
```

### 2.3 脚本整理

```bash
# scripts/ 目录按功能分类清理
cd scripts/

# 建议保留的核心脚本：
# train/
#   ├── train.py                    # 唯一训练入口
#   ├── launch_national.sh          # 全国训练启动脚本（新建）
#   └── launch_haidian_p10c_a800.sh # 保留作为参考
# 
# eval/
#   ├── launch_eval.sh
#   ├── extract_embeddings.py
#   ├── knn_eval.py
#   ├── auc_eval.py
#   └── pipeline.py
#
# preprocessing/
#   └── compute_statistics.py
#
# 归档或删除：
# - distill/ 目录（如果不再使用蒸馏）
# - ablation/ 目录（实验性脚本，按需归档）
# - visualize/ 目录（可选，按需保留）
```

## 三、.gitignore 优化

添加更多应该忽略的内容：

```bash
# 追加到 .gitignore
cat >> .gitignore << 'EOF'

# 大型参考文档（应存储在外部）
docs/references/**/*.pdf
docs/references/**/*.pptx
docs/references/earth_embedding_papers/

# 区域特定数据（本地保留但不提交）
haidian_label/
/data/haidian_raw/
/data/harbin_raw/

# AI 助手临时文件
.claude/
.cursor/

# 实验输出（已有但补充）
out/**/*.npz
out/**/*.pkl
evaluation/
EOF
```

## 四、执行步骤

### 阶段 1：备份与准备（必须先做）

```bash
# 1. 完整备份当前仓库
cd /data/heyuhang/
tar -czf xuannv_backup_$(date +%Y%m%d).tar.gz xuannv/

# 2. 确认当前分支干净
cd xuannv/
git status
git add -A
git commit -m "清理前的完整快照" || echo "工作区干净"

# 3. 创建清理分支
git checkout -b cleanup-for-national-training
```

### 阶段 2：移除大文件（减小仓库体积）

```bash
# 1. 移除大型文档
mkdir -p ../xuannv_external_docs
git mv docs/references/earth_embedding_papers ../xuannv_external_docs/
git mv docs/references/aef_paper.pdf ../xuannv_external_docs/
git mv docs/references/玄女底座汇报_v5.pptx ../xuannv_external_docs/

# 2. 更新 references 的 README 说明外部文档位置
cat > docs/references/EXTERNAL_DOCS.md << 'EOF'
# 外部文档说明

以下大型文档已移至外部存储（不纳入 Git 版本控制）：

- `earth_embedding_papers/` - 相关论文集（934MB）
- `aef_paper.pdf` - AEF 原始论文（25MB）
- `玄女底座汇报_v5.pptx` - 项目汇报 PPT（1.3MB）

**本地路径：** `/data/heyuhang/xuannv_external_docs/`
**云盘备份：** [待补充]
EOF

git add docs/references/EXTERNAL_DOCS.md
git commit -m "移除大型文档到外部存储，减小仓库体积"
```

### 阶段 3：归档区域特定内容

```bash
# 归档海淀相关内容
mkdir -p archive/haidian_specific/{configs,eval_scripts,production}

# 配置文件（保留最新 3 个版本作参考）
git mv configs/config_haidian_v{1..35}.yaml archive/haidian_specific/configs/ 2>/dev/null
# 保留: config_haidian_v36.yaml, v37.yaml, config_haidian_p10c_a800*.yaml

# 评估脚本
git mv scripts/eval/convert_haidian_npz.py archive/haidian_specific/eval_scripts/
git mv scripts/eval/evaluate_haidian2026_labels.py archive/haidian_specific/eval_scripts/
git mv scripts/eval/extract_haidian_embeddings.py archive/haidian_specific/eval_scripts/
git mv scripts/eval/mlp_eval_haidian.py archive/haidian_specific/eval_scripts/
git mv scripts/eval/quick_eval_haidian.py archive/haidian_specific/eval_scripts/
git mv scripts/eval/train_haidian_mlp_heads.py archive/haidian_specific/eval_scripts/
git mv scripts/eval/visualize_haidian2026_predictions.py archive/haidian_specific/eval_scripts/

# 标注数据和生产代码
git mv haidian_label/ archive/haidian_specific/
git mv production/v1_haidian/ archive/haidian_specific/production_v1/

# 创建归档说明
cat > archive/haidian_specific/README.md << 'EOF'
# 海淀区域特定代码归档

本目录包含海淀区域训练和评估的历史代码，在迁移到全国训练后归档。

## 内容
- `configs/` - 海淀历史训练配置（v1-v35）
- `eval_scripts/` - 海淀 2026 标注数据评估脚本
- `haidian_label/` - 海淀标注数据（63 patches，6 类下游任务）
- `production_v1/` - 海淀 v1 生产推理代码

## 用途
- 参考区域训练的配置模式
- 复现海淀实验结果
- 作为全国训练的对比基准

**注意：** 这些代码仅供参考，不再主动维护。
EOF

git add archive/haidian_specific/
git commit -m "归档海淀区域特定代码和配置"
```

### 阶段 4：清理 AI 助手配置（可选）

```bash
# 如果决定只保留一套 AI 配置（例如保留 .github，删除 .kimi）
git rm -r .kimi/
git commit -m "移除冗余的 Kimi AI 配置"

# 或者反过来
# git rm -r .github/copilot-instructions.md .github/skills/
# git commit -m "移除冗余的 GitHub Copilot 配置"
```

### 阶段 5：文档整理

```bash
# 归档过时计划文档
mkdir -p docs/archive/plans_2026
git mv docs/PLAN_*.md docs/archive/plans_2026/
git mv docs/*_20260[56]*.md docs/archive/plans_2026/ 2>/dev/null

git commit -m "归档过时的计划文档"
```

### 阶段 6：（可选）Git 历史清理

如果需要彻底减小 .git 目录大小（当前 602MB），需要重写历史：

```bash
# ⚠️ 警告：这会改写 Git 历史，需要团队协调
# 移除历史中的大文件
git filter-repo --path docs/references/earth_embedding_papers/ --invert-paths
git filter-repo --path docs/references/aef_paper.pdf --invert-paths

# 强制推送（需要团队成员重新克隆）
git push origin cleanup-for-national-training --force
```

**注意：** 历史清理是破坏性操作，建议先完成功能性清理，确认无误后再考虑。

## 五、清理后的仓库结构

```
xuannv/
├── README.md                    # 更新为全国训练说明
├── AGENTS.md                    # 更新项目描述
├── pyproject.toml
├── .gitignore                   # 优化后的忽略规则
├── configs/
│   ├── base/                    # 基础配置模板
│   ├── regional/                # 区域实验配置（可选）
│   │   └── haidian_p10c_a800.yaml  # 保留 1-2 个作参考
│   ├── national/                # 全国训练配置（新增）
│   │   ├── national_china_full.yaml
│   │   └── national_china_quick.yaml
│   └── config.yaml -> national/national_china_full.yaml
├── src/                         # 核心代码（保持不变）
├── scripts/
│   ├── train/
│   │   ├── train.py
│   │   └── launch_national.sh   # 新建全国训练启动脚本
│   ├── eval/                    # 保留通用评估脚本
│   └── preprocessing/
├── preprocessing/               # 预处理流水线（保持不变）
├── docs/
│   ├── REPOSITORY_GUIDE.md
│   ├── NATIONAL_MIGRATION_GUIDE.md  # 新建迁移指南
│   ├── A800_SERVER_ADAPTATION.md
│   ├── BUG_FIX_LOG.md
│   ├── PROJECT_STATUS.md        # 更新为全国版本
│   ├── references/              # 保留文本文档
│   │   ├── EXTERNAL_DOCS.md     # 说明外部文档位置
│   │   └── charts/              # 保留图表
│   └── archive/                 # 归档过时文档
├── archive/
│   ├── haidian_specific/        # 海淀区域代码归档
│   │   ├── configs/
│   │   ├── eval_scripts/
│   │   ├── haidian_label/
│   │   └── production_v1/
│   └── (其他已有归档内容)
└── tools/
```

## 六、预期效果

### 仓库大小
- **清理前：** Git 仓库 602MB，工作区 ~1.5GB
- **清理后（不重写历史）：** 工作区 ~500MB，新提交不再包含大文件
- **清理后（重写历史）：** Git 仓库 ~50-100MB，工作区 ~500MB

### 文件数量
- **清理前：** 1639 个追踪文件
- **清理后：** ~800-1000 个追踪文件

### 可维护性
- ✅ 清晰的配置层级（base/regional/national）
- ✅ 移除区域特定代码，聚焦全国架构
- ✅ 减少 AI 助手配置冗余
- ✅ 核心文档精简到 10 个以内
- ✅ Git 仓库体积大幅减小

## 七、风险提示

1. **数据丢失风险：** 执行前务必完整备份
2. **团队协作影响：** 如果是多人协作，需要提前沟通
3. **历史追溯：** 归档的代码仍可在 `archive/` 中找到
4. **外部依赖：** 移除的大文档需要确保有其他访问途径

## 八、后续任务

清理完成后，建议立即进行：

1. **更新 README.md** - 反映全国训练的新定位
2. **创建全国配置模板** - 基于现有海淀配置改造
3. **编写迁移文档** - 记录从区域到全国的关键变更
4. **更新 AGENTS.md** - 修改项目描述和数据路径说明
5. **建立全国数据预处理流程** - 基于 `preprocessing/` 扩展

---

**执行建议：** 分阶段执行，每完成一个阶段提交一次，方便回滚。建议顺序：阶段1 → 阶段2 → 阶段3 → 测试 → 阶段4-5 → （可选）阶段6
