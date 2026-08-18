# A800 服务器适配说明（2026-08-18）

## 结论

`hyh-dl` 环境可以训练当前海淀 P10C 模型。主训练链路已经从 NPU/HCCL 硬编码改为设备自动识别，在本服务器使用 CUDA/NCCL/BF16，在原服务器仍可使用 NPU/HCCL。

## 使用的生产输入

- 数据包：`/data/heyuhang/dataset/haidian_embedding_v1_p10c_filtered_training_data_202512_202605/`
- 上游最新配置：数据包内 `configs/haidian_embedding_v1.yaml`
- 本仓库全量配置：`configs/config_haidian_p10c_a800.yaml`
- 本仓库快速配置：`configs/config_haidian_p10c_a800_quick.yaml`
- Manifest：`manifest_p6a_202512_202605_pixelmask_clean_osm_landcover.json`
- 样本：完整 320 patch，未修改 `filter_2025_monthly: false`

## 配置映射

服务器配置保留了上游生产配置的核心参数：

- 64 维 embedding，6 个 STP block，`space/time/precision = 512/256/128`。
- 五路输入：S2、S1、Landsat、高分光学、高分 SAR。
- 六路重建：五路连续源加 11 类 OSM landcover。
- 重建权重：`[0.8, 0.25, 0.45, 0.45, 0.9, 0.35]`。
- Uniformity 权重 `0.06`、60 epoch warmup。
- 13 个 OSM 二分类语义任务，权重、正例权重和 hard-negative 参数保持一致。
- 800 epoch、学习率 `2e-6`、梯度累积 2、BF16、梯度 checkpoint。
- 输入遮挡保留按源 dropout、月份限制和空间块遮挡。

旧仓库没有上游 `xuannv-embedding-v2` 的完整实现，因此本次是在现有 STP/VMF 主干上落地相同的数据与训练合同；checkpoint 结构不保证与同事原始生产仓库逐参数兼容。

## 已验证结果

验证使用物理 GPU 1（A800 80GB），没有占用运行服务的 GPU 0：

1. 读取 P10C 样本成功：5 路输入、6 路目标、13 路语义标签。
2. CUDA 前向成功，embedding shape 为 `[1, 64, 64, 64]`。
3. 六路重建 loss 为有限值。
4. 单卡 `torchrun + NCCL + BF16` 完成 forward、backward、optimizer step、kNN eval 和 checkpoint 保存。
5. 双卡 DDP 完成 NCCL 通信、跨 rank gather、梯度同步和 optimizer step。
6. 生产每卡 batch=3 与梯度 checkpoint 配置在 A800 上完成训练；单卡单步约 `1.88s`，双卡单步约 `2.23s`。
7. P10C DataLoader 不丢弃尾批，7 卡训练会覆盖全部 320 个 patch（DistributedSampler 仅为对齐各 rank 补少量重复样本）。

冒烟测试生成的 5.8GB 临时 checkpoint 已清理，未保留为正式模型。

## 启动训练

启动前脚本会显示并检查 GPU 占用。默认使用当前空闲的物理 GPU 1-7：

```bash
bash scripts/train/launch_haidian_p10c_a800.sh
```

自定义 GPU 和 session：

```bash
bash scripts/train/launch_haidian_p10c_a800.sh \
  --gpus 1,2,3,4 \
  --session haidian_p10c_a800_4gpu
```

查看状态：

```bash
/home/heyuhang/miniconda3/envs/hyh-dl/bin/tmux \
  capture-pane -t haidian_p10c_a800 -p | tail -40
```

禁止使用 `nohup`。如果 GPU 占用变化，重新选择空闲卡后再启动。
