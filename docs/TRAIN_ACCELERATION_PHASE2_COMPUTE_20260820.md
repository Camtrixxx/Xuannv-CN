# 训练加速第二阶段：计算侧加速与朴素 DDP 对比

**日期：** 2026-08-20（2026-08-24 修订：TF32 结论有误，见 §3.2）

**分支：** `train-acceleration`

**环境：** 8 × NVIDIA A800-SXM4-80GB，PyTorch 2.13.0+cu126，CUDA 12.6，`hyh-dl`

**约束：** 加速方案参考 `/data/heyuhang/yajiang-aef/`，**模型结构以海淀为准**。本阶段所有
改动都不改变参数量、`state_dict` 键与损失语义，海淀已训练的 checkpoint 仍可加载。

## 1. 结论摘要

1. 8 卡累加式阶梯从 `naive` 的 1640ms/step 降到 `compile` 的 320ms/step，**净加速 5.13 倍**，
   全局吞吐从 14.6 sample/s 升到 75.0 sample/s。
2. **TF32 在海淀的真实收益是 2.45x（单卡 kernel 时间）/ 2.40x（墙钟），不是最初记录的
   1.12x。** 1.12x 是一个测量错误：`configure_backend` 漏了 else 分支，而
   `torch.backends.cudnn.allow_tf32` 的 PyTorch 默认值是 **True**，所以 `naive`
   对照组的卷积一直在跑 TF32。本模型 conv 占 kernel 时间 73.5%，基线因此已经吃掉
   了 TF32 的绝大部分收益。详见 §3.2。
3. 收益最大的单项是 **torch.compile（1.41x）**，其次是关闭 gradient checkpointing
   （1.22x）与 BF16 AMP（1.19x）。compile 把 forward 压掉 2.43 倍（170ms → 70ms）。
4. `channels_last` 在 1x1 conv 上意外贡献了 1.11x（原预期为速度中性），推测来自
   `LearnedSpatialResampling` 里密集的 1x1 conv 与 cudnn.benchmark 的算法选择联动。
5. compile 有两个**必需**配置，都是踩坑得出而非调优选择：
   `compile_mode: default`（`max-autotune-no-cudagraphs` 在 8 卡并发下 SIGSEGV，
   已复现两次）与 `compile_dynamic: false`（动态形状使 inductor 在 STPBlock 处
   符号推导失败）。详见 §4。
6. SDPA 替换手写 attention 的等价性已验证：**15/15 项通过，max|diff| 1.6e-06**，
   包含「整行 key 全无效」这个原 NaN 防护覆盖的边界。
7. compile 下 checkpoint 存取已端到端验证：**9/9 项通过**，485 个键无 `_orig_mod`
   污染，存盘与读回权重差异 0.000e+00。
8. 七档的 `loss_first → loss_last` 完全一致（0.579 → 0.513），交叉验证了这些开关
   确实没有改变数值语义。
9. 聚合 NPY 缓存下 loader p50/p99 均为 **0.00ms**，Phase 1 的数据供给结论在 8 卡复现。

## 2. 阶梯口径

沿用雅江 `v1.2_training_acceleration.md` 的约定，这是结论可信的前提：

1. **每个 arm 一次全新 torchrun**：TF32/cudnn.benchmark/compile 都是进程级全局状态，
   同进程内切换会互相污染。
2. **停表前同步设备**：通过 `cfg.training.benchmark_sync=true` 复用 Trainer 里已有的
   同步点，而不是新造计时代码，避免口径漂移。
3. **报中位数与抖动**：只报均值会被首步编译和长尾带偏。
4. **必须有对照组**：`naive` 档刻意关掉全部加速，代表同事原始代码的等效状态。

阶梯是**累加式**的，每档相对上一档只多开一项，因此相邻两行的比值就是该项的边际收益。

测量配置：`configs/config_haidian_p10c_a800_accel.yaml`，batch/GPU=3，
`max_steps_per_epoch=15`，丢弃前 3 步预热，统计后 12 步。

## 3. 8 卡累加阶梯

| arm | 新增开关 | step p50 | 抖动 | forward | backward | sample/s | vs naive | 边际 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| naive | （全关，fp32） | 1640ms | 40 | 480ms | 1150ms | 14.63 | 1.00x | — |
| tf32 | `allow_tf32` + `cudnn_benchmark` | 740ms | 50 | 220ms | 500ms | 32.43 | 2.22x | **2.216x** |
| amp | `amp: true` (bf16) | 620ms | 10 | 200ms | 400ms | 38.71 | 2.65x | 1.194x |
| sdpa | `fast_attention: true` | 610ms | 50 | 200ms | 400ms | 39.34 | 2.69x | 1.016x |
| nockpt | `gradient_checkpointing: false` | 500ms | 110 | 200ms | 280ms | 48.00 | 3.28x | 1.220x |
| chanlast | `channels_last_1x1_conv` | 450ms | 130 | 170ms | 270ms | 53.33 | 3.64x | 1.111x |
| compile | `compile: true` (default, static) | 320ms | 80 | 70ms | 230ms | 75.00 | **5.13x** | 1.406x |

各档 loader p50 与 p99 均为 0.00ms（低于日志分辨率），首步耗时 3.10s（naive，无编译）
到 44.04s（chanlast，含 cudnn autotune）。

`naive` 一行是 2026-08-24 修掉 `configure_backend` 的开关 bug 后重测的（1640ms，
原记录 830ms）。`amp` 及之后各档本就配置 `allow_tf32: true`，标志位状态正确，
数值无需重测；各档的**边际**倍率全部不变，只有 `tf32` 的边际和所有档的
`vs naive` 列被修正。两次 naive 的 `loss_first → loss_last` 都是 0.579 → 0.513，
交叉验证了改动没有改变数值语义。

### 3.2 TF32 的 1.12x 是测量错误

最初记录「TF32 在海淀只有 1.12x，远低于雅江的 3.10x」，并归因为模型更小、
gradient checkpointing 压低了矩阵乘占比。**这个结论和这个解释都是错的。**

解释首先自相矛盾：gradient checkpointing 会重算 forward，是**增加** matmul 工作量，
应该放大而不是压制 TF32 的收益。

真实原因是 `src/utils/accel.py:configure_backend` 漏了 else 分支，只在
`allow_tf32=True` 时写标志位。而 PyTorch 2.13.0+cu126 的出厂默认值是：

```
torch.backends.cuda.matmul.allow_tf32   = False
torch.backends.cudnn.allow_tf32         = True     ← 默认就是 True
torch.set_float32_matmul_precision      = "highest"
```

`cudnn.allow_tf32` 默认为 True，所以「不设置」不等于「关闭」。`naive` 档写着
`allow_tf32: false`，**卷积却一直在跑 TF32**。

用 `scripts/bench/profile_tf32_share.py` 做算子分类 profiling（单卡、grad ckpt 开、
fast_attention 关、fwd+bwd、batch=3、T=6），只统计 `aten::` 事件：

| 算子类别 | tf32 全关 | 占比 | tf32 全开 | 加速 |
|---|---:|---:|---:|---:|
| conv ★ | 1168.14ms | **73.5%** | 314.59ms | **3.71x** |
| interp | 129.08ms | 8.1% | 129.91ms | 0.99x |
| matmul ★ | 123.79ms | 7.8% | 36.60ms | 3.39x |
| elementwise/其他 | 93.11ms | 5.9% | 93.57ms | 1.00x |
| norm | 52.03ms | 3.3% | 52.27ms | 1.00x |
| datamove | 12.71ms | 0.8% | 12.80ms | 0.99x |
| reduction | 10.00ms | 0.6% | 10.16ms | 0.98x |
| softmax | 0.99ms | 0.1% | 0.99ms | 1.00x |
| **kernel 合计** | **1589.84ms** | | **650.89ms** | **2.44x** |
| 墙钟 | 1601.76ms | | 666.93ms | 2.40x |

★ = TF32 可作用的类别。conv 占 73.5%，matmul 只占 7.8% —— 这个模型是**卷积主导**的，
TF32 的收益几乎全部来自 conv。

再把两个开关拆开单独测（每个 arm 一个独立进程）：

| arm | matmul TF32 | conv TF32 | conv | matmul | kernel 合计 | 墙钟 | vs 全关 |
|---|---|---|---:|---:|---:|---:|---:|
| tf32_off | off | off | 1168.35 | 123.78 | 1590.05 | 1599.83 | 1.00x |
| matmul_only | **on** | off | 1169.55 | 36.22 | 1503.58 | 1520.78 | 1.06x |
| conv_only | off | **on** | 312.57 | 124.73 | 736.39 | 747.16 | 2.16x |
| tf32_on | on | on | 313.16 | 36.43 | 648.65 | 665.03 | **2.45x** |

阶梯里的 `naive` 实际等于 `conv_only`，`tf32` 档等于 `tf32_on`，比值
`736.39 / 648.65 = 1.135x` —— 与阶梯实测的 1.122x、以及单卡真实 `train.py`
复测的 1.13x 全部吻合。**1.12x 是一个被污染基线的真实差值，不是 TF32 的收益。**

**海淀结构上 TF32 的真实收益是 2.45x（kernel）/ 2.40x（墙钟）**，8 卡阶梯实测
2.216x（1640 → 740ms，含 DDP 通信摊薄）。

修法是两个标志位始终显式写 True/False，并让 `set_float32_matmul_precision`
跟随（`"highest"` 才是真 fp32）。已修，见 `src/utils/accel.py`。

### 3.3 与雅江的对照

| 项目 | 雅江倍率 | 海淀倍率 | 说明 |
|---|---:|---:|---|
| TF32 | 3.10x | **2.22x** | 同一量级；剩余差距来自口径（见下） |
| AMP (bf16) | 1.30x | 1.19x | 量级接近 |
| SDPA | 1.038x | 1.016x | 量级接近；主要价值在显存而非速度 |
| compile | 1.32x | **1.41x** | 海淀更高；但 mode 只能用 default，见 §4.3 |
| 关闭 checkpoint | 1.208x | 1.220x | 高度一致 |

雅江的 `scripts/bench_naive_ddp.py` 一开始就把两个标志位都显式写了，并带 else 分支：

```python
torch.backends.cuda.matmul.allow_tf32 = arm["tf32"]
torch.backends.cudnn.allow_tf32 = arm["tf32"]
if not arm["tf32"]:
    torch.set_float32_matmul_precision("highest")
else:
    torch.set_float32_matmul_precision("high")
```

所以他们的 naive 档卷积 TF32 是真关的，量到的是完整倍率。修正后 2.22x（8 卡）
/ 2.45x（单卡）vs 3.10x 属同一量级，剩余差距来自结构与口径差异
（batch 4 vs 3、frames 13 vs 6、3 源 vs 5 源），不再是需要解释的异常。

**这一轮真正的教训不是「倍率不能跨仓库平移」，而是：对照组必须验证它真的关掉了
被测项。** 差异过大时应先怀疑测量，而不是先编结构性解释 —— 尤其当那个解释
（「checkpoint 压低 matmul 占比」）本身在方向上就站不住。

## 4. torch.compile

### 4.1 max-autotune-no-cudagraphs 失败

8 卡并发下崩溃在 inductor 的 kernel 搜索阶段：

```
site-packages/torch/_inductor/select_algorithm.py:4799
...
rank 3 exitcode -11 (SIGSEGV)
```

崩溃栈全在 CPython C 层，没有 Python 异常，`[Step` 一次都没打印 —— 即模型编译尚未完成
就已崩溃。已排除包装顺序问题（`default` mode 用同一份代码可正常编译，见 §4.2）。

不建议在此环境继续调 `max-autotune`：8 个进程同时在同一节点上做 kernel benchmark，
彼此争抢 SM 与显存，本身就不是该 mode 的设计场景。

### 4.2 dynamic=False 是必需项，不是调优选项

`default` mode 首次运行也失败，但错误类型不同 —— 是 Python 异常而非 SIGSEGV：

```
InductorError: AssertionError: For 30*s31, expected [s31] to have been codegen-ed.
While executing %submod_1 = call_module[target=submod_1](
    ... stp_encoder.blocks.0.precision_to_space.conv.weight ...)
```

根因：`month_dropout_prob=0.65` 使每个 batch 的有效帧数 `T` 不同，Dynamo 默认把 `T`
标记为动态维度（`s31`），而 inductor 在 `STPBlock` 的跨尺度交换处解不出 `30*s31`
这个符号约束。表现是前 11 步正常（约 260–320ms），第 12 步遇到新的 `T` 值触发重编译
（该步耗时 124.48s）后崩溃。

修正为 `torch.compile(..., dynamic=False)`：每种 `T` 各编译一份静态图。`T` 取值有限
（受 `max_frames=6` 与 `max_months_per_sample=4` 约束）且会复用，编译代价可摊销。

### 4.3 max-autotune 在本环境不可用（已复现两次）

加上 `dynamic=False` 后 `max-autotune-no-cudagraphs` 仍然 SIGSEGV，确认与动态形状无关：

```
site-packages/torch/_inductor/select_algorithm.py:4799
rank 3 exitcode -11 (SIGSEGV)   # 首次
rank 2 exitcode -11 (SIGSEGV)   # dynamic=False 重跑
```

崩溃栈全在 CPython C 层，`[Step` 一次都没打印。8 个进程同时在同一节点做 kernel
benchmark、争抢 SM 与显存，本身不是该 mode 的设计场景。

**决定：生产采用 `compile_mode: default`，不再在 max-autotune 上投入。**

### 4.4 compile 结果

| arm | mode | dynamic | step p50 | 抖动 | forward | backward | 首步 | 结果 |
|---|---|---|---:|---:|---:|---:|---:|---|
| compile_default | default | 动态（默认） | 320ms\* | — | 70ms | 230ms | — | 第 12 步 InductorError |
| compile_default | default | **False** | **320ms** | 80 | **70ms** | 230ms | 72.4s | **通过 (rc=0)** |
| compile | max-autotune-no-cudagraphs | False | — | — | — | — | — | SIGSEGV |

\* 崩溃前的稳态值，仅作参考。

compile 把 forward 从 170ms 压到 **70ms（2.43x）**，是所有加速项里对 forward 效果最强的一项；
backward 从 270ms 到 230ms（1.17x）。整体 step 450ms → 320ms，边际 **1.41x**。

### 4.5 完整阶梯（含 compile）

| arm | step p50 | sample/s | vs naive | 边际 |
|---|---:|---:|---:|---:|
| naive | 1640ms | 14.63 | 1.00x | — |
| tf32 | 740ms | 32.43 | 2.22x | 2.216x |
| amp | 620ms | 38.71 | 2.65x | 1.194x |
| sdpa | 610ms | 39.34 | 2.69x | 1.016x |
| nockpt | 500ms | 48.00 | 3.28x | 1.220x |
| chanlast | 450ms | 53.33 | 3.64x | 1.111x |
| **compile (default)** | **320ms** | **75.00** | **5.13x** | **1.406x** |

**净加速 5.13 倍，全局吞吐 14.63 → 75.00 sample/s。**

## 5. 数值等价性验证

### 5.1 SDPA

`scripts/bench/check_sdpa_equivalence.py`，纯 fp32、TF32 关闭下比对手写与 SDPA 两条分支：

| 检查项 | max\|diff\| | 结果 |
|---|---:|---|
| SpaceOperator | 5.960e-07 | 通过 |
| TimeOperator[mask=None] | 4.768e-07 | 通过 |
| TimeOperator[mask=all_valid] | 4.768e-07 | 通过 |
| TimeOperator[mask=partial] | 4.768e-07 | 通过 |
| TimeOperator[mask=one_sample_all_invalid] | 4.768e-07 | 通过 |
| AEFOutput.embedding_map | 3.278e-07 | 通过 |
| AEFOutput.embedding | 1.043e-07 | 通过 |
| AEFOutput.reconstructions (6 源) | 1.132e-06 | 通过 |
| AEFOutput.logits | 7.153e-07 | 通过 |
| AEFOutput.pre_norm_embedding | 1.788e-07 | 通过 |
| AEFOutput.pre_norm_map | 1.550e-06 | 通过 |
| AEFOutput.aux_logits | 2.980e-07 | 通过 |
| AEFOutput.summary_pooled | 4.321e-07 | 通过 |
| AEFOutput.bottleneck_logits | 9.537e-07 | 通过 |
| AEFOutput.semantic_seg_logits | 1.788e-07 | 通过 |

全部在 fp32 舍入噪声量级（雅江同项实测 5.1e-07，量级一致）。

**TimeOperator 的 mask 语义迁移**是这里唯一需要设计的地方。原手写实现有两层语义：
无效帧的 key 置 `-inf`；若某 query 行的 key 全部无效，则整行 score 置 0，使 softmax
退化为均匀分布而不是 NaN。SDPA 传入整行 `-inf` 的 additive mask 会直接产生 NaN，
因此把第二层前移到 mask 构造阶段——对全无效样本直接放开所有 key：

```python
valid = valid | ~valid.any(dim=-1, keepdim=True)
```

数学结果与原实现一致，`mask=one_sample_all_invalid` 这一档就是为覆盖该路径而设。

### 5.2 一个测量陷阱

首次运行整模型比对时 `pre_norm_*` 通过而 `embedding_map` 之后全部失败
（max|diff| 达 1.5e-01）。原因不是 SDPA：`VMFBottleneck` 在 eval 下注入 vMF 随机噪声，
两次 forward 消耗了不同的 RNG 状态。分界线正好落在 bottleneck 上。修正为每次 forward
前重置种子后全部通过。

**这条值得记下来**：在有随机采样的模型上做等价性比对，必须固定 RNG，否则会把噪声差异
误判为实现差异。

## 6. 代码改动

| 文件 | 改动 |
|---|---|
| `src/utils/accel.py` | 新增。`configure_backend` / `apply_channels_last_1x1` / `maybe_compile` / `unwrap_model` 四个函数，训练入口、Trainer、benchmark 共用。`configure_backend` 已修：两个 TF32 标志位始终显式赋值，见 §3.2 |
| `src/config.py` | `ModelConfig.fast_attention`；`TrainingConfig` 加 `allow_tf32`/`cudnn_benchmark`/`compile`/`compile_mode`/`channels_last_1x1_conv`；`DataConfig.prefetch_factor` |
| `scripts/train/train.py` | 建模型前调 `configure_backend`；启动日志打印全部加速开关 |
| `src/training/trainer.py` | 引入 `self.core` 持有未包装模型；`channels_last → compile → DDP` 顺序；包装顺序 assert；12 处 `self.model.module` 改为 `self.core` |
| `src/models/blocks.py` | `SpaceOperator`/`TimeOperator` 加 `fast_attention` 分支；`STPBlock`/`STPEncoder` 透传 |
| `src/models/model.py` | 从 `cfg.model.fast_attention` 读取并传入 `STPEncoder` |
| `src/data/builder.py` | 暴露 `prefetch_factor` |
| `configs/config_haidian_p10c_a800_accel.yaml` | 新增。继承同事配置，只覆盖加速字段 |
| `scripts/bench/bench_accel_ladder.py` | 新增。累加式阶梯基准 |
| `scripts/bench/check_sdpa_equivalence.py` | 新增。SDPA 等价性验证 |
| `scripts/bench/check_compile_checkpoint.py` | 新增。compile 下 checkpoint 存取验证 |
| `scripts/bench/profile_tf32_share.py` | 新增。算子分类 profiling + TF32 双开关隔离，用于 §3.2 |

### 6.1 `self.core` 的必要性

`trainer.py` 原有 12 处 `self.model.module`，用于访问 `bottleneck.kappa`、
`named_parameters()`、`state_dict()` 等。开启 compile 后包装变成
`DDP(OptimizedModule(AEFModel))`，`self.model.module` 指向 `OptimizedModule` 而非
`AEFModel`，这些访问会失败或——更糟——`state_dict()` 的每个键都会多出 `_orig_mod.`
前缀。项目里的 `load_state_dict(..., strict=False)` 遇到全部键不匹配时**不报错**，
只会静默地一个参数都不加载，训练看起来正常但实际从随机初始化重新开始。

因此引入 `self.core` 始终指向未包装的 `AEFModel`，并加了包装顺序断言：

```python
assert unwrap_model(self.model) is self.core
```

## 7. 生产建议

### 7.1 推荐配置

`configs/config_haidian_p10c_a800_accel.yaml` 已按最优档（`compile`）设置：

```yaml
model:
  gradient_checkpointing: false   # +1.22x，显存 8.29 → 18.39 GiB
  fast_attention: true            # 等价性 15/15 通过
training:
  allow_tf32: true                # +2.22x（8 卡）/ 2.45x（单卡），见 §3.2
  cudnn_benchmark: true
  channels_last_1x1_conv: true    # +1.11x
  amp: true                       # +1.19x（原配置已开）
  amp_dtype: bfloat16
  compile: true                   # +1.41x，forward 170 → 70ms
  compile_mode: default           # ⚠️ 不可用 max-autotune*，见 §4.3
  compile_dynamic: false          # ⚠️ 必需，见 §4.2
```

累计 5.13x，320ms/step，75.0 sample/s。8 卡端到端短跑已通过（`--epochs 1`，rc=0）。

### 7.2 尚未解决的事项

1. **`numpy_cache_root` 仍指向 `/tmp`**。`/tmp` 会被系统清理，正式长训前必须迁到
   持久化本地盘（overlay 有 2.1TiB 可用）。这是 Phase 1 §9 任务 1，仍然开放。
2. **`num_workers=2` 基于 320 patch 暖 page cache 得出**，全国尺度缓存远超内存，
   必须重测。不要沿用 2。
3. **GPU 0 有其他进程占用 8055 MiB**。当前 batch 3 + 关 checkpoint 峰值约 18.4 GiB，
   加上占用仍在 80 GiB 内；但若后续增大 batch 需重新核算 GPU 0 的余量。
4. **`sensor_encoders.py` 仍用 `nn.BatchNorm2d`**，padding 帧槽会污染 BN 统计量。
   雅江用 `stem_norm: group` 解决，但**会破坏 checkpoint 兼容**（丢 18 个 BN
   running-stat 键）。全国尺度 padding 比例随地区变化，此问题会比海淀更严重。
   需要决定：沿用海淀权重，还是从头训练换 GroupNorm。本阶段未改动。
5. **batch size 未扫描**。关闭 checkpoint 后显存余量大，应扫 6/8/12 看端到端吞吐。
6. **28.6% 量级的零 FLOP 数据搬运**（`STPBlock` 的 reshape/permute 链）在两个仓库
   都未处理。雅江给出的优先级是：存储与数据管线 > 修数据搬运 > 换硬件。
7. **conv 占 kernel 时间 73.5%**（§3.2）。这个模型是卷积主导而非 attention 主导的，
   后续加速应优先看卷积：`LearnedSpatialResampling` 里密集的 1x1 conv、per-source
   stem 的 stride 设计。attention 侧（SDPA 1.016x、softmax 0.1%）已无空间。

## 8. 复现命令

```bash
# 阶梯基准（8 卡，约 8 分钟）
/home/heyuhang/miniconda3/envs/hyh-dl/bin/python scripts/bench/bench_accel_ladder.py \
    --config configs/config_haidian_p10c_a800_accel.yaml \
    --nproc 8 --steps 12 --warmup 3 \
    --output bench/results_phase2/accel_ladder.json

# SDPA 等价性
CUDA_VISIBLE_DEVICES=1 /home/heyuhang/miniconda3/envs/hyh-dl/bin/python \
    scripts/bench/check_sdpa_equivalence.py \
    --config configs/config_haidian_p10c_a800.yaml

# compile 下 checkpoint 存取
/home/heyuhang/miniconda3/envs/hyh-dl/bin/python -m torch.distributed.run \
    --nproc_per_node=1 --master_port 29777 \
    scripts/bench/check_compile_checkpoint.py \
    --config configs/config_haidian_p10c_a800_accel.yaml

# TF32 算子占比与双开关隔离（§3.2）。每个 arm 必须独立进程 —— TF32 是进程级状态。
for arm in tf32_off matmul_only conv_only tf32_on; do
    CUDA_VISIBLE_DEVICES=1 /home/heyuhang/miniconda3/envs/hyh-dl/bin/python \
        scripts/bench/profile_tf32_share.py \
        --config configs/config_haidian_p10c_a800_accel.yaml \
        --gradient-checkpointing on --fast-attention off \
        --arm $arm --steps 8 --warmup 3 \
        --output bench/results_phase2/tf32_share_$arm.json
done
```

原始结果：`bench/results_phase2/accel_ladder.json`，各 arm 完整日志在
`bench/results_phase2/accel_ladder_runs/`。

> 本机无 `tmux`，长任务用 `setsid` 脱离控制终端启动。`setsid` 创建新 session leader，
> 从根上避免 SIGHUP 杀掉 torchrun 子进程，比 `nohup` 更彻底，满足 `AGENTS.md` 的约束。
