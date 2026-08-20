# 训练加速第一阶段：数据与测量结果

**日期：** 2026-08-20

**分支：** `train-acceleration`

**环境：** 8 × NVIDIA A800-SXM4-80GB，PyTorch 2.13.0+cu126，CUDA 12.6，`hyh-dl`

## 1. 结论摘要

第一阶段已经确认：当前训练的首要瓶颈不是 A800 算力，而是原始 GeoTIFF 在 `fuse.quarkfs_client` 上的随机小文件读取。

1. 原始 FUSE TIFF 的最佳含启动吞吐只有 **0.195 sample/s**，8 worker 会在首 batch 超时；单样本 p50 为 **5.57 秒**。
2. 同一批 TIFF 顺序复制到本地 overlay 后，含启动吞吐达到 **16.0 sample/s**，提升约 **82 倍**。
3. 本地逐文件 NPY 达到 **33.2 sample/s**，说明绕过 GDAL 初始化和 Deflate 解压仍可再带来约 **2.1 倍**收益。
4. FUSE 上的聚合 NPY 在逐文件 cache eviction hint 后仍达到 **19.3 sample/s**，比原始 FUSE TIFF 提升约 **99 倍**；文件数和解码共同构成根因。
5. A800 上最新配置 batch 3、BF16、checkpoint 的纯计算速度为 **5.28 sample/s/GPU**。原始 FUSE TIFF 连一张 GPU 都无法持续供数。
6. 关闭 gradient checkpointing 可把 step 从 569.5ms 降到 451.0ms，提升约 **20.8%**，峰值显存从 8.29GiB 增到 18.39GiB；A800 80GiB 显存足够。
7. TIFF 与两种 NPY reader 已对 32/32 patch 的全部 Dataset 输出做逐元素比较，包含两个缺失高分 SAR 的 patch，差异数为 **0**。
8. 全量聚合缓存进一步完成 320/320 patch 逐字段比较，差异数仍为 **0**；7 卡真实 Trainer 稳态达到 **33.33 sample/s**，loader 等待低于日志 0.01 秒分辨率。

建议第二阶段采用“**原始 TIFF 保持只读 + 可重建的聚合 NPY 缓存**”。优先把生产缓存放到持久化本地盘；若只能使用 FUSE，聚合 NPY 仍值得采用，但必须通过全量 7 卡长于一个 epoch 的持续吞吐验收。

## 2. 测量口径

### 2.1 数据范围

- 原始 manifest：320 patch；
- 唯一引用文件：56,656；
- 压缩 TIFF 总量：13,219,263,980 bytes，约 12.31GiB；
- 代表性原型：前 30 个 patch，加 `patch_000232`、`patch_000249` 两个缺失高分 SAR 的边界样本；
- 单个训练样本原始 reader：约 72 次文件打开；
- 聚合 NPY reader：约 12 次文件打开。

原 reader 曾把同一连续帧分别作为输入和 target 再读一次。本阶段增加单样本生命周期缓存后，target 复用输入 tensor，文件打开估算从约 82 次降到 72 次，训练语义不变。

### 2.2 统计规则

- Dataset 固定为 `training=False`，确保两种格式选择完全相同的月份和候选帧；
- 使用生产 `multires_collate_fn`；
- worker 扫描为 0/1/2/4/8；
- 每组重复 3 次；FUSE TIFF 因单次很慢，重复 2 次；
- `steady_state` 只表示预取后的上限；
- `startup_inclusive` 从创建 iterator 到取完测试 batch，包含首批 worker 启动和预取成本，是本报告横向比较的主要口径；
- GPU 各阶段前后执行设备同步，避免 CUDA 异步执行把耗时错误归入后续阶段；
- 不执行全局 `drop_caches`，避免影响服务器其他任务；E 组仅逐文件调用 `POSIX_FADV_DONTNEED`，因此标记为 cold-hint，不宣称绝对冷读。

32 patch 微基准在 8 worker 时仍会把后续 batch 预取完，因此稳态值会虚高。本报告不使用该值推算生产 epoch 时间。

## 3. 数据读取结果

### 3.1 A-E 对照

| 组 | 存储与格式 | 单样本 p50 | 最优 worker | 含启动吞吐 | 相对 A |
|---|---|---:|---:|---:|---:|
| A | FUSE TIFF | 5.569s | 2 | 0.195 sample/s | 1.0× |
| B | 本地 TIFF | 0.628s¹ | 8 | 15.997 sample/s | 82.1× |
| C | 本地逐文件 NPY | 0.181s¹ | 8 | 33.204 sample/s | 170.5× |
| D | 本地聚合 NPY | 0.127s¹ | 8 | 29.061 sample/s | 149.2× |
| E | FUSE 聚合 NPY，cold-hint | 0.133s | 4 | 19.347 sample/s | 99.4× |

¹ B/C/D 同时运行过一次，单样本延迟受 CPU/本地盘竞争影响；横向结论使用包含 3 次重复的 DataLoader 吞吐。单独运行 B 时曾测得 0.237s。

关键解释：

- A→B 的 82 倍差距证明 FUSE 随机小文件访问是最大单项；顺序复制全量 12.31GiB 只用了 118.96 秒，说明问题不是顺序带宽不足。
- B→C 的 2.1 倍差距隔离出 GeoTIFF/GDAL/Deflate 解码成本。
- C 与 D 在本地 32 patch 微基准中没有形成稳定的 20% 差距，不能仅凭本地结果证明“聚合”优于逐文件。
- A→E 的约 99 倍差距证明在 FUSE 上，聚合和 NPY 解码路径能把最严重的问题消掉；但 E 组数据刚顺序写入，仍可能受到 FUSE 客户端缓存影响。
- 逐文件 NPY 仅作为因果对照，不建议作为生产格式：它仍有 6,224 个文件/32 patch，全量会延续小文件管理问题。

### 3.2 端到端单 GPU

| 数据格式 | worker | loader p50 | H2D p50 | GPU 阶段 p50 | step p50 |
|---|---:|---:|---:|---:|---:|
| FUSE TIFF | 4 | 1,764.3ms | 4.1ms | 571.7ms | 2,340.5ms |
| 本地 TIFF | 4 | 0.1ms | 4.0ms | 568.9ms | 573.0ms |
| 本地逐文件 NPY | 4 | 0.1ms | 4.0ms | 567.7ms | 571.8ms |
| 本地聚合 NPY | 4 | 0.1ms | 4.0ms | 567.9ms | 571.9ms |

FUSE TIFF 的 6 个记录 step 中出现 16.37s、20.74s 和 3.53s loader stall，loader p99 为 20.74s；本地三组均能完全把数据读取隐藏在 GPU 计算后面。

这也解释了旧日志为什么误判：旧训练循环进入 `for batch in dataloader` 后才开始计时，`next(iterator)` 的等待没有进入 `data`；CUDA 未同步又会把异步耗时挪到 `loss/backward`。旧日志中的 `data=0` 和 `loss≈39.8s` 不能用于判断瓶颈。

## 4. GPU 计算结果

### 4.1 当前配置分解

batch 3、BF16、gradient checkpointing 开启，数据常驻显存：

| 阶段 | p50 | 占比 |
|---|---:|---:|
| forward | 201.2ms | 35.4% |
| loss | 4.1ms | 0.7% |
| backward | 348.5ms | 61.3% |
| optimizer | 13.9ms | 2.4% |
| total | 568.1ms | 100% |

- 参数量：161.56M；
- 单卡吞吐：5.28 sample/s；
- 峰值显存：8.29GiB allocated，9.37GiB reserved。

### 4.2 checkpoint 与 dtype

| 设置 | step p50 | 峰值显存 | 结论 |
|---|---:|---:|---|
| checkpoint=true，BF16 | 569.5ms | 8.29GiB | 当前配置 |
| checkpoint=false，BF16 | 451.0ms | 18.39GiB | 快 20.8%，推荐 A800 |
| checkpoint=true，FP32 | 767.7ms | 10.37GiB | 比 BF16 慢 25.6% |

### 4.3 batch size 扫描

| batch/GPU | step p50 | sample/s/GPU | 峰值显存 |
|---:|---:|---:|---:|
| 1 | 231.7ms | 4.32 | 4.17GiB |
| 2 | 406.0ms | 4.93 | 6.15GiB |
| 3 | 571.1ms | 5.25 | 8.30GiB |
| 4 | 743.7ms | 5.38 | 10.42GiB |
| 6 | 1,082.0ms | 5.55 | 14.71GiB |
| 8 | 1,424.8ms | 5.61 | 18.97GiB |
| 12 | 2,113.3ms | 5.68 | 27.54GiB |

checkpoint 开启时，batch 3→12 的单卡吞吐只提升 8.2%，但显存仍很充裕。第二阶段应优先测试“关闭 checkpoint + batch 6/8/12”，而不是只增大 checkpoint 模式的 batch。

## 5. 完整数据与元数据审计

全量 56,656 文件在本地副本上逐个 `stat + rasterio.open`，耗时约 75 秒，0 缺失、0 读取错误。

| 类别 | 文件数 | dtype/shape | CRS | 压缩 | 布局变体 |
|---|---:|---|---|---|---:|
| S2 + mask | 2,519 + 2,519 | float32 12×128×128 / uint8 | EPSG:32650 | Deflate | 各 1 |
| S1 + mask | 7,217 + 7,217 | float32 2×128×128 / uint8 | EPSG:32650 | Deflate | 各 1 |
| Landsat + mask | 3,558 + 3,558 | float32 7×128×128 / uint8 | EPSG:32650 | Deflate | 各 1 |
| 高分光学 + mask | 1,920 + 1,920 | float32 3×427×427 / uint8 | EPSG:32650 | Deflate | 各 1 |
| 高分 SAR + mask | 10,874 + 10,874 | float32 1×427×427 / uint8 | EPSG:32650 | Deflate | 各 1 |
| landcover | 320 | uint8 1×128×128 | EPSG:32650 | Deflate | 1 |
| 13 类语义标签 | 4,160 | uint8 1×128×128 | EPSG:32650 | Deflate | 每类 1 |

每个 patch 的 transform 和 tags 按地理位置不同，这是预期差异；排除空间位置后，所有类别均只有一种存储布局，没有发现 dtype、shape、CRS、nodata 或 compression 异构。

## 6. NPY 信息保真

单独使用 `numpy.save()` 只会保存数组 dtype、shape 和像素值，不会保存 CRS、transform、bounds、nodata、波段描述、scale/offset、units、tags、mask flags 和日期/来源语义。本阶段缓存额外保存：

- 所有候选帧原始 float32 数组，不固化归一化；
- 每帧 companion mask，dtype 为 bool；
- 原始相对路径和候选顺序；
- 13 个语义标签的固定任务顺序；
- CRS WKT、transform、bounds、nodata、descriptions、scale、offset、units、color interpretation、mask flags、tags 和 block shape；
- 源文件大小、mtime，可选源 SHA-256；
- 每个缓存文件大小和 SHA-256；
- 缓存版本、转换时 Git commit 和转换报告；
- 临时文件 + `fsync` + 原子重命名，支持中断后重跑。

原始 TIFF 始终是只读真源，NPY 是可删除、可重建的训练缓存，不替代原始数据备份。

### 6.1 正确性结果

| Reader | 检查 patch | 全部训练字段逐元素差异 | 结果 |
|---|---:|---:|---|
| TIFF vs 逐文件 NPY | 32/32 | 0 | 通过 |
| TIFF vs 聚合 NPY | 32/32 | 0 | 通过 |

校验覆盖 `source_frames`、时间戳、frame/input mask、targets、target mask、relative time、loss type、source index、landcover label、13 类 semantic labels 和缺失源行为。语义标签最初曾因 128→64 resize 缺失导致测试失败，转换器修正为 Rasterio nearest 后才通过；这说明测试确实能拦截信息语义变化。

### 6.2 空间成本

- 32 patch 原始压缩 TIFF：约 1.415GiB；
- 32 patch 聚合 NPY：2,216,408,838 bytes，约 2.064GiB；
- 未压缩 NPY 相对 TIFF 约膨胀 46%；
- 全量 320 patch 聚合缓存：19,263,950,162 bytes，约 17.94GiB；
- 全量转换耗时 988.3 秒；首次实现每 patch 重写增长中的 JSON，后半程明显变慢，转换器现已改为每 10 patch checkpoint；
- 全量缓存相对 12.31GiB TIFF 膨胀约 46%，空间不是本服务器的限制。

## 7. 7 卡 DDP 验收

32 patch 原型在 7 rank 下每 rank 只有 1 个完整 batch，曾产生约 313ms 的 iterator 重建假等待。全量缓存使每 rank 有 15 个连续 batch，消除了该偏差。

| worker/rank | rank-max loader p50 | rank-max loader p99 | rank-max step p50 | rank-max step p99 |
|---:|---:|---:|---:|---:|
| 0 | 205.57ms | 237.74ms | 789.36ms | 868.17ms |
| 1 | 0.288ms | 0.374ms | 593.07ms | 701.75ms |
| 2 | 0.284ms | 0.356ms | 587.48ms | 594.23ms |

worker 1/2 均能完全隐藏数据读取；worker 2 的短跑长尾更小，作为当前建议起点。7 卡 global batch 21 的模型/重建语义微基准吞吐约 35.75 sample/s。

随后使用真实 `scripts/train/train.py`、完整 Trainer、梯度累积 2 和当前启用损失跑 10 step：跳过前两步后 step p50 0.63s、p90 0.65s，global 吞吐 33.33 sample/s；forward 0.21s、loss 0.01s、backward/optimizer 0.41s，loader 和 H2D 均低于 0.01s 日志分辨率。首步 2.98s 包含 worker、模型与 CUDA 一次性启动，不代表稳态。

因此“本地聚合 NPY + 2 worker/rank”已通过第一阶段 7 卡数据供给验收。正式长训仍应关闭同步测量，并观察至少一个完整 epoch 的低开销 loader 长尾。

## 8. 生产决策

### 8.1 推荐方案

1. 保留原 TIFF，不改 manifest 和原数据；
2. 使用 `p10c_numpy_cache_v1` 聚合缓存作为训练热路径；
3. 持久化本地 overlay/NVMe 有 2.1TiB 可用，生产缓存应放在明确分配给本项目的本地目录；`/tmp` 仅用于本次 benchmark；
4. 配置使用 `dataset_type: p10c_numpy` 和 `data.numpy_cache_root` 切换，随时可回退 `p10c_manifest`；
5. 正式训练从 `num_workers=1~2/rank` 起步，不沿用原始 TIFF 的 8 worker；
6. A800 配置优先关闭 gradient checkpointing，继续保留 BF16；
7. 在 batch 6/8/12 中做端到端 7 卡扫描，以实际 samples/s 和收敛等效性选择，而不是只看显存。

### 8.2 不推荐方案

- 不推荐在 FUSE 上直接使用 56,656 个原始 TIFF + 56 个 worker；
- 不推荐“一 TIFF 一 NPY”作为最终格式；
- 不推荐删除 TIFF 或只保留 NPY；
- 不推荐把 `/data` 当成本地盘，它实际是 `fuse.quarkfs_client`；
- 不推荐根据旧日志的 `data=0` 判断 compute-bound；
- 不推荐直接把 32 patch 热缓存吞吐线性外推到全量 7 卡训练。

## 9. 第二阶段任务

1. 在确定的持久化本地目录原子发布缓存，不把 `/tmp` 写入正式配置；
2. 7 卡聚合 NPY 正式配置连续跑至少一个完整 epoch，记录低开销 loader p50/p90/p99；
3. 补充 `prefetch_factor=2/4` 和 worker 1/2 的长跑复核；
4. 扫描 checkpoint=false 下 batch 3/6/8/12，确认 OOM、吞吐和梯度累积等效关系；
5. 训练日志开启短时 `benchmark_sync=true` 验证分段，正式长训恢复 false；
6. 若全量聚合 NPY 在 FUSE 仍有长尾，评估 WebDataset/wids shard 或 Zarr v3 sharding，不再增加 DataLoader worker 硬顶 FUSE。

验收门槛：7 卡 rank-max loader p99 小于 step 的 10%，数据持续供给至少为 GPU 消费的 1.3 倍，且正确性检查 100% 通过。

## 10. 原始结果索引

原始 JSON 位于 `bench/results_phase1/`：

- `inventory_full_local.json`：全量文件和布局审计；
- `stage_full_local_tiff.json`、`conversion_*.json`：暂存和转换时间/空间；
- `dataloader_A_fuse_tiff.json` 至 `dataloader_E_fuse_aggregate_numpy_cold_hint.json`：A-E 对照；
- `equivalence_aggregate_32.json`、`equivalence_per_file_32.json`：逐字段等价性；
- `equivalence_aggregate_full_320.json`：全量 320 patch 逐字段等价性；
- `step_compute_bf16_ckpt.json`、`step_compute_flag_sweeps.json`、`step_compute_batch_sweep.json`：GPU 计算；
- `pipeline_fuse_tiff.json`、`pipeline_local_*.json`：单 GPU 端到端；
- `pipeline_ddp7_local_aggregate_numpy.json`：32 patch DDP 路径 smoke，不能作生产吞吐结论；
- `pipeline_ddp7_local_aggregate_numpy_full_320*.json`：全量 7 卡 worker 扫描；
- `trainer_ddp7_full_numpy_epoch_parse.json`：真实 Trainer 同步短跑解析。

## 11. 资料依据

- PyTorch DataLoader 文档：`prefetch_factor` 是每个 worker 预取的 batch 数，`persistent_workers` 保持 worker 内 Dataset 实例；见 <https://docs.pytorch.org/docs/stable/data.html>。
- NumPy I/O 文档：NPY 支持 `np.load(..., mmap_mode=...)`，但不是带 chunk/compression 和地理元数据的容器；见 <https://numpy.org/doc/stable/user/how-to-io.html>。
- GDAL Raster Data Model：栅格语义还包含 CRS、geotransform、nodata、mask、scale/offset、band descriptions 和 units；见 <https://gdal.org/en/stable/user/raster_data_model.html>。
- Zarr v3 performance：sharding 用于缓解大量小对象/文件的存储问题；见 <https://zarr.readthedocs.io/en/v3.0.10/user-guide/performance.html>。
- WebDataset 与 wids：以 shard 顺序读取或 mmap 索引 tar，适合在大量样本中保持局部性；见 <https://github.com/webdataset/webdataset> 和 <https://github.com/webdataset/wids>。
- Mohan 等，*Analyzing and Mitigating Data Stalls in DNN Training*，分析数据 stall 对训练吞吐的影响；见 <https://arxiv.org/abs/2007.06775>。
- Kumar 等，*Importance of Data Loading Pipeline in Training Deep Neural Networks*，说明数据加载配置可主导端到端性能；见 <https://arxiv.org/abs/2005.02130>。
- Lee 等，*Where Is My Training Bottleneck?*，讨论输入流水、算力与资源配置之间的隐藏权衡；见 <https://arxiv.org/abs/2202.08679>。
