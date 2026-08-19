# 训练加速第一阶段：数据与测量执行方案

**日期：** 2026-08-19  
**适用分支：** `train-acceleration`  
**阶段目标：** 建立可信的端到端性能基线，定位数据供给瓶颈，并验证 GeoTIFF 转换为 NPY 缓存是否值得投入。

## 1. 背景与当前基线

当前海淀 P10C 数据位于 `fuse.quarkfs_client` 文件系统。一次样本读取包含 5 个输入源、6 个月份、连续目标、土地覆盖和 13 个语义标签，首个 patch 约产生 82 次文件打开。7 个 DDP rank、每 rank 8 个 worker 时，理论并发读取进程达到 56 个，容易触发 FUSE 元数据和 inode 锁竞争。

已有单进程只读测量结果如下：

| 项目 | 当前结果 |
|---|---:|
| 数据集 patch 数 | 320 |
| TIFF 文件数 | 56,656 |
| TIFF 总体积 | 约 12.3 GiB |
| 单样本文件打开次数 | 约 82 |
| 单样本延迟，`num_workers=0` | 约 6.5 秒 |
| batch size 3 延迟，`num_workers=0` | 约 21.2 秒 |
| 文件系统 | `fuse.quarkfs_client` |

这些数字只能证明数据供给存在严重问题，尚不能区分以下因素各自的占比：

1. FUSE 远端读取和元数据锁竞争；
2. 大量小文件的 `open/stat/close`；
3. GeoTIFF Deflate 解压与 Rasterio/GDAL 开销；
4. 在线归一化、mask 合并、one-hot 和 tensor 构造；
5. DataLoader collate、页锁定内存和 H2D 拷贝；
6. DDP 中慢 rank 导致的同步等待。

第一阶段必须先把这些因素拆开测量，再决定缓存格式和训练参数。

## 2. 阶段边界

### 2.1 本阶段包含

- 修正 DataLoader 和训练 step 的计时边界；
- 建立可复现的数据读取 benchmark；
- 审计 TIFF 中必须保留的像素与地理信息；
- 对比 FUSE TIFF、本地 TIFF、本地 NPY 和聚合 NPY；
- 实现小规模转换原型和保真校验；
- 给出第一阶段结论及第二阶段输入。

### 2.2 本阶段不包含

- 不直接转换全量数据，先用代表性 patch 做原型；
- 不删除、不覆盖原始 TIFF；
- 不修改训练损失、模型结构和训练数据语义；
- 不因为 benchmark 方便而减少正式训练使用的 patch 数；
- 不在没有正确性验证的情况下切换生产训练格式。

## 3. 测量体系修正

### 3.1 修正训练计时边界

当前训练循环在 `for step, batch in enumerate(iterator)` 进入循环体后才开始计时，因此日志中的 `data` 基本只包含 H2D，而不包含等待 DataLoader 产出 batch 的时间。CUDA 又是异步执行的，未同步的 wall time 可能把前一阶段或 DDP 等待错误记入后续阶段。

需要新增以下互不重叠的指标：

| 指标 | 起止边界 | 计时方式 |
|---|---|---|
| `loader_wait` | 调用 `next(iterator)` 前后 | CPU `perf_counter` |
| `collate_cpu` | worker 内 collate 前后 | CPU `perf_counter`，抽样记录 |
| `h2d_wall` | batch `.to(device)` 前后 | 设备同步 + `perf_counter` |
| `forward_gpu` | forward 前后 | CUDA Event 或同步 wall time |
| `loss_gpu` | loss 前后 | CUDA Event 或同步 wall time |
| `backward_gpu` | backward 前后 | CUDA Event 或同步 wall time |
| `optimizer_gpu` | clip、step、zero_grad 前后 | CUDA Event 或同步 wall time |
| `step_wall` | `next(iterator)` 前到 optimizer 完成 | CPU `perf_counter` |
| `rank_wait` | DDP collective/barrier 等待 | rank 最大值减中位数辅助判断 |

正式训练不应每一步强制同步，否则会改变流水并降低吞吐。建议提供两种模式：

- `benchmark_sync=true`：短跑 benchmark 使用，获得精确阶段耗时；
- `benchmark_sync=false`：正式训练仅记录低开销 wall time 和滑动统计。

### 3.2 修正 DataLoader benchmark

现有 benchmark 需要补充以下能力：

1. 使用生产路径相同的 `multires_collate_fn`；
2. 固定每个 patch、source、month 的候选帧选择，保证 TIFF 与 NPY 读取的是同一数据；
3. 分别记录 `open`、`read/decode`、resize、mask、normalize、tensor、collate 时间；
4. 吞吐按“总样本数 / 总时间”计算，中位数只用于延迟分布，不能代替总吞吐；
5. 输出 p50、p90、p99、最大值和变异系数；
6. 输出每个数据源的读取次数、字节数和耗时占比；
7. 记录 worker 的 `D` 状态、CPU 使用率、磁盘/FUSE 等待和进程数；
8. 每个测试至少重复 3 次并轮换执行顺序，减少共享存储负载波动造成的偏差。

不执行全局 `drop_caches`。冷读采用不重叠 patch 集合近似，热读使用完全相同的文件选择计划重复读取，避免影响服务器其他任务。

## 4. TIFF 转 NPY 的可行性

### 4.1 预期收益

`.npy` 是简单的数组头加连续二进制数据，读取时不需要 GDAL 数据集初始化和 Deflate 解压，通常比压缩 GeoTIFF 更适合训练热路径。它还支持 `mmap_mode="r"`，在本地文件系统上可以减少重复拷贝和内存峰值。

但“一份 TIFF 对应一份 NPY”不一定能解决当前最大问题：文件数仍是约 5.6 万，FUSE 上的 `open/stat` 风暴依然存在。因此必须分别验证：

- 编解码收益：本地 TIFF 对比本地逐文件 NPY；
- 文件打开收益：逐文件 NPY 对比按 patch/source 聚合 NPY；
- 存储位置收益：FUSE TIFF 对比本地 TIFF。

如果只做一种方案，优先验证“本地 SSD + 按 patch/source 聚合 NPY”，而不是在 FUSE 上逐文件替换扩展名。

### 4.2 NPY 默认不会保存的信息

抽样 TIFF 中实际存在以下信息，单独调用 `numpy.save()` 只会保留数组形状、dtype 和像素值，其他信息会丢失：

- CRS：当前抽样为 `EPSG:32650`；
- 仿射变换和地理范围；
- width、height、band count；
- nodata；
- 波段名称，例如 S2 的 `B02...SCL`、S1 的 `vv/vh`；
- scale、offset、units；
- dataset/band tags、color interpretation、mask flags；
- TIFF 压缩、block、interleave 等存储 profile；
- 文件名中携带的 source、日期和 patch id；
- 外置 `_mask.tif` 所表达的有效像素语义。

特别注意：不能仅用 `pixel != nodata` 重建有效 mask。当前数据已经提供伴随 mask，合法的零值和无效像素不能混为一谈。

### 4.3 推荐缓存结构

原始 TIFF 是只读真源，NPY 只是可删除、可重建的训练缓存。推荐缓存版本为 `p10c_numpy_cache_v1`：

```text
p10c_numpy_cache_v1/
├── cache_manifest.json
├── geospatial_metadata.json
├── conversion_report.json
└── patches/
    └── patch_000000/
        ├── s2_values.npy
        ├── s2_masks.npy
        ├── s1_values.npy
        ├── s1_masks.npy
        ├── landsat_values.npy
        ├── landsat_masks.npy
        ├── highres_optical_values.npy
        ├── highres_optical_masks.npy
        ├── highres_sar_values.npy
        ├── highres_sar_masks.npy
        ├── landcover.npy
        └── semantic_labels.npy
```

设计要求：

- `*_values.npy` 保存该 patch/source 的全部候选帧，shape 为 `[N, C, H, W]`；
- `*_masks.npy` 保存对应有效像素，shape 为 `[N, H, W]`，dtype 为 `bool`；
- 不只保存每月随机选中的一帧，否则会改变训练随机性；
- 日期、月份、原始相对路径和数组下标写入 `cache_manifest.json`；
- 13 个二值语义标签按固定任务顺序合并为一个 `[13, H, W]` 数组；
- landcover 保存原始整数类别，不预先转 one-hot；
- target 直接复用已加载 source 数组，不再重复打开文件；
- 连续源优先保存原始 float32，不在第一版缓存中固化归一化结果；
- 标签保持原始整数 dtype，避免统一转 float32 增加空间并丢失类别语义；
- 每个 NPY 使用临时文件写入、校验后原子重命名，支持断点续转；
- 禁止 object array 和 `allow_pickle=True`，避免安全性和跨版本问题。

上述结构把每个样本的文件打开次数从约 82 次降到约 12 次，同时保留所有候选帧。若 12 次打开仍然是瓶颈，再评估 uncompressed NPZ、Zarr、HDF5 或固定大小 shard；不要在第一阶段过早引入复杂容器。

### 4.4 元数据保存规范

`geospatial_metadata.json` 至少为每个源或每个空间网格保存：

```json
{
  "crs_wkt": "...",
  "transform": [10.0, 0.0, 435014.2363, 0.0, -10.0, 4416563.0214],
  "width": 128,
  "height": 128,
  "count": 12,
  "dtype": "float32",
  "nodata": 0.0,
  "descriptions": ["B02", "B03"],
  "scales": [1.0],
  "offsets": [0.0],
  "units": [null],
  "tags": {"AREA_OR_POINT": "Area"},
  "colorinterp": ["gray"],
  "mask_semantics": "companion_mask_and_all_bands_finite"
}
```

如果同一 source 的不同文件 metadata 不一致，不能只保存 source 级模板；转换器必须检测差异，并升级为逐文件 metadata 或直接失败。原始路径、源文件大小、mtime、内容哈希、缓存数组哈希、转换器版本和当前 Git commit 也要写入清单。

这里的目标是“语义无损并可重建为等价 GeoTIFF”，不是保存原 TIFF 压缩字节的 bitwise 副本。原 TIFF 必须继续保留，直到缓存经过训练验证并有独立备份。

## 5. 对照实验矩阵

选取至少 32 个 patch，覆盖正常 patch、缺失高分 SAR 的 patch，以及不同文件数量和高分辨率数据量的 patch。固定随机帧选择计划，按以下矩阵测试：

| 编号 | 存储位置 | 格式 | 目的 |
|---|---|---|---|
| A | FUSE | 原始 TIFF | 当前基线 |
| B | 本地 SSD | 原始 TIFF | 分离 FUSE 影响 |
| C | 本地 SSD | 一 TIFF 一 NPY | 分离 GDAL/Deflate 影响 |
| D | 本地 SSD | patch/source 聚合 NPY | 测减少 open 次数后的收益 |
| E | FUSE | patch/source 聚合 NPY | 判断只有聚合、没有本地盘是否足够 |

每组依次执行：

1. Dataset 单样本读取，至少 32 个样本；
2. DataLoader worker 扫描：`0,1,2,4,8`；
3. batch size 固定为生产配置，至少 30 个有效 batch；
4. 单 GPU 端到端 50 step；
5. 7 GPU 短跑 50 step，记录每 rank 的 loader p50/p90/p99；
6. 记录 GPU 利用率、CPU、内存、进程状态和文件打开次数。

本地路径必须先通过 `findmnt -T <path>` 确认真正位于本地 SSD/NVMe。`/data` 当前是 FUSE，不能因为路径名看起来像本地盘就视为本地。`/tmp` 可用于短期 benchmark，但不能作为生产缓存的默认持久化位置。

## 6. 保真校验

### 6.1 文件级校验

每个转换文件验证：

- shape、dtype 完全一致；
- 原始数组与 NPY `array_equal(..., equal_nan=True)`；
- finite、NaN、Inf、nodata 像素计数一致；
- companion mask 与缓存 bool mask 完全一致；
- 每通道 min、max、mean、std 一致；
- CRS WKT、transform、bounds、band descriptions、scale/offset 和 tags 已写入 metadata；
- 日期、source、patch id 和候选帧顺序一致；
- 源文件与缓存文件哈希写入报告。

### 6.2 Dataset 级校验

使用同一份固定选择计划，分别通过 TIFF reader 和 NPY reader 构造样本，比较所有训练字段：

- `source_frames`；
- `source_timestamps_ms`；
- `source_frame_mask` 和 `source_input_mask`；
- `target_images`、`target_mask`、`target_relative_time`；
- `target_loss_type` 和 `target_source_idx`；
- `label` 和 `semantic_labels`。

原始数组缓存应要求逐元素完全相等。若未来测试“离线归一化缓存”，可使用 `atol=1e-6, rtol=1e-6`，并单独标记为不同缓存版本。

### 6.3 训练级校验

固定随机种子、关闭随机增强，使用同一 checkpoint 和同一 batch：

- forward 输出差异在约定容差内；
- reconstruction 和 semantic loss 差异在约定容差内；
- 连续运行 20 step 不出现 NaN/Inf；
- TIFF 与 NPY 的样本/月份/缺失源统计完全一致。

任何正确性检查失败，都不得用性能收益作为放行理由。

## 7. 任务拆分与产出

### T1：测量口径修正

**工作：** 修正训练和 DataLoader 的计时边界，增加设备同步 benchmark 模式、每 rank 统计和环境指纹。  
**产出：** benchmark 脚本、JSON schema、一次原始 TIFF 基线报告。  
**验收：** 各阶段之和能解释 `step_wall`，误差小于 5%；`loader_wait` 能捕获当前约 20 秒/batch 的等待。

### T2：数据清单与 metadata 审计

**工作：** 扫描全量 TIFF 的 shape、dtype、CRS、transform、nodata、band metadata 和异常项。  
**产出：** `inventory.json`、异常列表、预计 NPY 空间占用。  
**验收：** 文件数和 manifest 引用数可对账；metadata 不一致项有明确处理策略。

### T3：32 patch 转换原型

**工作：** 实现可断点续转的 NPY 转换器、缓存清单、metadata 和哈希报告。  
**产出：** `p10c_numpy_cache_v1` 原型，不纳入 Git。  
**验收：** 文件级和 Dataset 级校验全部通过，原始 TIFF 无修改。

### T4：格式与位置对照 benchmark

**工作：** 执行 A-E 对照，扫描 worker，记录单 GPU 和短 DDP 数据。  
**产出：** 原始 JSON、汇总表、性能火焰图或阶段占比图。  
**验收：** 每组至少 3 次重复；报告包含 p50/p90/p99、总吞吐、抖动和失败情况。

### T5：决策评审

**工作：** 根据统一门槛决定第二阶段采用本地 TIFF、聚合 NPY，还是更强的 shard 格式。  
**产出：** 第一阶段结论和第二阶段实施清单。  
**验收：** 能回答瓶颈主要来自存储位置、文件数、解码还是 CPU 处理，并量化各项收益。

## 8. 决策门槛

只有同时满足正确性和性能条件，才切换生产读取路径。

### 8.1 正确性门槛

- 文件级、Dataset 级测试 100% 通过；
- 无 patch、帧、mask、标签或 metadata 丢失；
- 缺失源如 `highres_sar_haidian=null` 行为与 TIFF reader 一致；
- 原始 TIFF 保持只读且可回退。

### 8.2 性能门槛

- DataLoader 持续供给能力至少为测得 GPU 消费能力的 1.3 倍；
- 7 GPU 短跑无 30 秒以上 stall，`loader_wait` p99 可控；
- p90/p50 建议不高于 2；
- GPU 因数据等待产生的空转率低于 10%；
- 相比“本地 TIFF”，聚合 NPY 至少提升 20%，否则优先采用更简单的本地 TIFF；
- 若逐文件 NPY 快但仍受 open 数量限制，不作为最终生产格式。

## 9. 推荐执行顺序

1. 先完成 T1，避免继续用错误指标做判断；
2. 完成 T2，同时确认可用的持久化本地 SSD 路径和剩余空间；
3. 复制同一批 32 个 patch 到本地，先跑 A/B，判断 FUSE 占比；
4. 完成 T3，再跑 C/D/E；
5. 通过保真校验后执行短训练；
6. 根据决策门槛确定是否转换全量 320 patch；
7. 全量转换采用临时目录、断点续转、原子发布和版本化 manifest；
8. 第二阶段再处理异步预取、batch size、gradient checkpointing 和模型计算优化。

## 10. 第一阶段完成定义

第一阶段结束时必须具备：

- 一套可信且可重复的 benchmark；
- 一份完整的数据与 metadata 清单；
- 一个通过保真校验的 NPY 小规模缓存；
- A-E 五组可比较的性能数据；
- 一个有数字支撑的格式决策；
- 一条不修改原始 TIFF、可随时回退的生产迁移路径。

在这些条件满足前，不建议直接进行全量 TIFF→NPY 转换。
