# 1. TGAT 论文最终版的 Edge Softmax 前向剖析

## 调用与固定输入

论文最终版启用 `--fast_esm 1 --csr_out 1`，并把缓存比例设为 0.2。TGAT 在每层对 Q/K 点积应用 LeakyReLU 后，取采样器生成的 `fm.cntE[layer]`，调用 `ESM_Function_TGAT.apply`。该路径经过 `fastAgg.forward_edge_softmax`，启动 `forward_edge_softmax_cuda_kernel<float>`。同一个 CSR 指针也传给接口的 `indices` 参数，主 kernel 仅使用 CSR 指针和 logits。测量保留论文命令的默认同步行为。相关代码见 [layers.py](../layers.py#L190)、[efficientGOP.py](../fast_util/efficientGOP.py#L78)、[operators.cpp](../getFastAgg/cuda_operators/operators.cpp#L169) 和 [edge_softmax.cu](../getFastAgg/cuda_operators/edge_softmax.cu#L58)。

实验固定使用 6,000 个目标节点，每个节点恰有 10 条入边，两个注意力头。6,000 对应默认训练批大小 2,000 下正样本源、正样本目标和负样本目标组成的根节点数。均匀度数为合成设定，真实采样的度数及两层块尺寸会变化。

| 张量 | 尺寸 | 类型 |
| --- | ---: | --- |
| CSR 指针 | `[6001]` | CUDA INT32 |
| logits 和输出 | 各 `[60000, 2]` | CUDA FP32 |

固定随机种子 42，与 `torch.softmax(logits.reshape(6000, 10, 2), dim=1)` 对比，最大绝对误差为 `2.98e-8`，每个目标节点、每个头的权重和通过归一化检查。预热 20 次后独立计时 100 次，完整同步接口的 CPU 墙钟时间中位数为 **121.50 µs**，最小值为 **119.45 µs**。

## NCU 实测

GPU 为 RTX 4060 Ti，34 个 SM。实验使用 cp38 和当前安装的 CUDA 11.8 fastAgg 扩展。CUDA 11.8 自带的 NCU 2022.3 普通权限报 `ERR_NVGPUCTRPERM`，提权后仍报告设备不受支持。计数器由提权运行的 NCU 2025.1.1（CUDA 12.8 工具目录）采集。两轮采集均保留当前时钟和预热后的缓存状态。

| 调用范围内的 CUDA kernel | NCU 单次时长 |
| --- | ---: |
| 输出清零 `FillFunctor<float>` | 1.568 µs |
| `forward_edge_softmax_cuda_kernel<float>` | **6.016 µs** |
| `isnan` 逐元素检查 | 1.728 µs |
| `any` 归约 | 11.520 µs |

单独对主 kernel 采集细项时，时长为 **5.984 µs**。它启动 12 个 block，每块 `dim3(2,512,1)`，每个线程负责一个目标节点的一个头，串行扫描该节点的邻边三次，依次求最大值、指数和及归一化输出。一个 block 有 1,024 个线程，12 个 block 最多覆盖 34 个 SM 中的 12 个。NCU 的理论占用率为 66.67%，达到的占用率为 59.90%，每个调度器平均有 1.10 个可发射 warp，64.91% 的周期没有可发射 warp。

该轮 DRAM 读写分别为 9,088 B 和 154,112 B，L2 记录 77,584 个 sector。NCU 的 L2 吞吐为 53.45%，DRAM 吞吐为 9.58%，SM 吞吐为 9.81%。这次热缓存测量主要体现了有限的 SM 覆盖与线程内串行访存和计算依赖，计数器未显示 DRAM 带宽饱和。

Nsight Systems 在同一 NVTX 范围内还记录到 `cudaDeviceSynchronize`、整份 480,000 B 输出回传和 1 B 检查结果回传。单次 trace 的 480,000 B GPU 拷贝为 36.193 µs，对应 `cudaMemcpyAsync` 在 CPU 上耗时 74.053 µs，两者时间重叠。测得的完整接口中位数约为主 kernel 时长的 20 倍。分析模型端主 kernel 的吞吐时，应使用约 6 µs 的 NCU 数据。估算当前训练调用的同步成本时，应使用完整接口计时。

## 理论下界

按本机 `deviceQuery` 的显存时钟 9,001 MHz 和 128 位总线计算，GDDR6 理论带宽约为 `2 × 9.001 GHz × 128 / 8 = 288.032 GB/s`。

- **冷数据往返显存的带宽下界为 3.42 µs。** 在假设 CSR、logits 各从 DRAM 读取一次且输出全部写回 DRAM 的条件下，最少流量为 `6001 × 4 + 2 × 60000 × 2 × 4 = 984004 B`，除以理论带宽得到 3.42 µs。若只要求从冷 DRAM 读取输入，单独的读取项为 1.75 µs。两项均假设完美合并及峰值带宽。
- **按本次实测 DRAM 字节数计算，热缓存运行的 DRAM 时间下限为 0.57 µs。** `(9088 + 154112) / 288.032 GB/s` 仅约束实际跨 DRAM 的流量。主 kernel 实测 5.984 µs 还包含缓存访问、指数运算、串行归约与指令调度。3.42 µs 的冷数据模型不能用作本次热缓存时延的下界。
- **完整同步调用还有串行的 PCIe 回传成本。** 仅回传 480,000 B 输出，在 PCIe 4.0 ×8（16 GT/s、128b/130b 编码）的峰值单向带宽 15.75 GB/s 下至少需要约 30.5 µs。实验单次 trace 为 36.193 µs。这个估算以链路达到 Gen4 ×8 为条件，忽略协议开销、同步和检查成本。

## 复现

在 `07-FAST` 目录运行。第一条生成正确性数据、墙钟时间和两份 NCU CSV，第二条补充调用范围内的 CUDA API 和拷贝时间。

```sh
sudo env NCU_BIN=/usr/local/cuda-12.8/bin/ncu bash docs/exp-07/run.sh /tmp/exp-07-ncu-results
bash docs/exp-07/trace.sh /tmp/exp-07-nsys-results
```

## TGAT 注意力算子单测

从投影后的 Q/K/V 开始，覆盖按边计算 Q/K 点积、LeakyReLU、按目标节点做 CSR softmax、注意力 Dropout 和消息求和。输出是每个目标节点、每个头的聚合向量。测试直接调用论文版的 fastAgg softmax 和聚合算子，并与按目标节点独立执行 PyTorch softmax 和加权求和的参考实现比较输出及 Q/K/V 梯度。

单测固定 6,000 个目标节点、60,000 条边、2 个头和每头 50 维。节点度数按 `0, 1, 9, 10, 15, 25` 循环，覆盖孤立节点和非均匀归约。分别验证注意力 Dropout 为 0 和 0.1 的训练路径。第 1 节的独立 Edge Softmax 剖析使用每个节点度数恒为 10 的输入。

```sh
/home/l8w/miniconda3/envs/cp38/bin/python docs/exp-07/test_tgat_attention.py
```

### 融合前后性能对比

在 `07-FAST` 目录运行以下命令。默认交替测量融合前的论文版 fastAgg 路径（`original`）和融合 Attention（`fused`），并输出各阶段耗时和加速比。用 `--backend original` 或 `--backend fused` 可单独计时。

```sh
/home/l8w/miniconda3/envs/cp38/bin/python docs/exp-07/test_tgat_attention.py --benchmark
```

RTX 4060 Ti、CUDA 11.8、FP32 实测。两条路径共用单测的非均匀度数、连续 Q/K/V、预建图索引和上游梯度。每个 Dropout 配置下各预热 20 次，再各采样 100 次。计时从投影后的 Q/K/V 到聚合输出，并计算 Q/K/V 梯度。表中为同步 CPU 墙钟时间的中位数，单位为 µs。脚本同时输出 CUDA Event 时间。

| Dropout | 路径 | 前向 | 反向 | 前后向合计 | 合计加速 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 融合前 fastAgg | 1082.21 | 1329.79 | 2410.51 | 1.00× |
| 0 | 融合 Attention | 270.44 | 409.31 | 674.90 | 3.57× |
| 0.1 | 融合前 fastAgg | 1108.03 | 1348.96 | 2468.54 | 1.00× |
| 0.1 | 融合 Attention | 292.51 | 425.46 | 742.44 | 3.32× |

合计取每次前后向总耗时的中位数，加速比为融合前耗时除以融合后耗时。计时包含 fastAgg 接口自身的同步开销，范围限于注意力算子及其梯度。

# 2. 算子优化
## 融合 Attention 优化优先级

同一固定输入下，融合前向和反向的 DRAM 吞吐分别达到峰值的 92.37% 和 88.97%，耗时分别为 242.34 µs 和 409.31 µs。NCU 在两阶段均报告约 9% 的额外全局内存 sector 请求。[NCU 原始报告](exp-07/fused_tgat_attention.ncu-rep)

1. **P0 · 减少训练路径的中间拷贝。** 先让融合 kernel 支持合并 K/V 投影产生的跨边 stride，直接读取现有 K、V 视图，省掉两次 `contiguous()`。将含空行的完整 CSR 在采样或 block 准备阶段生成一次，随 block 传入，省掉前向的 `searchsorted`。用 Nsight Systems 核对拷贝和 CSR 构造的时间变化，并复测整段训练前后向。
2. **P1 · 优先压低反向 K/V 流量。** 对 K/V 读取和 dK/dV 写回试验 BF16 或 FP16，点积、在线 softmax 和 dQ 累加保留 FP32。先验证相对 FP32 的输出、梯度和验证集 AP/AUC，再比较反向 DRAM 读写字节数与 kernel 耗时。低精度直接接投影输出，避免额外的逐边转换拷贝抵消收益。
3. **P2 · 定位并减少额外 sector。** 用带 `-lineinfo` 的构建复采 NCU Source Counters，定位 K/V load 和 dK/dV store 中的额外请求。针对 `D=50` 测试适合实际地址对齐的向量访问和尾部处理。若试验 padding，同时比较 sector 数、总 DRAM 字节数和耗时，把新增填充字节计入成本。

每项改动单独复测固定输入和真实训练批次。固定输入对照保留 60,000 条边和 Dropout 0.1，并核对输出与 Q/K/V 梯度。

### P0 实施与复测

训练和验证在构建 DGL block 时，用采样器的目标行索引生成含空行的 INT32 CSR，并随 block 保存。融合内核直接读取合并投影拆出的 K/V 视图，支持跨边 stride，K/V 梯度仍连续写回。真实 LASTFM 训练配置开启 `--fused_kv --fused_adam --host_cache_fetch --fused_tgat_attention`，完整跑通一轮训练与验证，AP 0.695578、AUC 0.756783。新 Nsight Systems 时间线中未发现 `searchsorted` GPU kernel。

NCU 使用相同的固定输入、Dropout 0.1 和 Detailed 指标集。P0 连续布局用于分离新内核和布局变化，跨边 stride 布局对应训练中的合并 K/V 投影。表内耗时只覆盖融合 CUDA kernel。

| 版本及布局 | 前向耗时（µs） | 反向耗时（µs） | 前向 DRAM 吞吐 | 反向 DRAM 吞吐 | 实测占用率（前向 / 反向） |
| --- | ---: | ---: | ---: | ---: | ---: |
| P0 前，连续 | 242.34 | 409.31 | 92.37% | 88.97% | 79.85% / 85.31% |
| P0 后，连续 | 232.00 | 387.78 | 92.77% | 89.93% | 60.24% / 77.30% |
| P0 后，跨边 stride | 239.10 | 405.34 | 93.21% | 89.06% | 59.72% / 79.93% |

P0 实际布局的前后向 kernel 总时长为 644.44 µs，较原报告的 651.65 µs 少约 1.1%。同版内核的跨边 stride 布局比连续布局前向多 7.10 µs、反向多 17.56 µs。三次采样的额外全局访存 sector 数相同，前向 198,000，反向 396,000，均约为 9%。两阶段仍接近 DRAM 带宽上限。占用率下降值得保留在对照中，单次采样不足以把变化归因于 stride。

NCU 原始报告见 [P0 前](exp-07/fused_tgat_attention.ncu-rep)、[P0 连续](exp-07/fused_tgat_attention_p0_contiguous.ncu-rep) 和 [P0 跨边 stride](exp-07/fused_tgat_attention_p0_strided.ncu-rep)。采集入口是 [profile_fused_attention.py](exp-07/profile_fused_attention.py)，使用 `--strided-kv` 选择跨边布局。连续与跨边布局的输出和 Q/K/V 梯度均通过参考单测。

同轮交替 A/B 使用同一个 P0 内核与同一个已合并的 K/V 张量。旧路径在前向边界内做 `searchsorted` 和两次 `contiguous()`，新路径直接使用预建 CSR 与 K/V 视图。两组均包含 Dropout、对 Q 和合并 K/V 的反向传播。预热 20 对后各采 100 次，CUDA Event 中位数如下。

| 计算边界内的路径 | 前向（µs） | 反向（µs） | 前后向合计（µs） |
| --- | ---: | ---: | ---: |
| 旧式准备与拷贝 | 645.07 | 786.46 | 1431.60 |
| P0 预建 CSR、直接读视图 | 290.62 | 791.65 | 1081.34 |

这组对照的前后向耗时减少 24.5%，收益主要在前向。新路径的计时从 CSR 准备完成后开始，未计入完整训练中的 CPU 构造和上传时间，因此这项结果仅用于衡量算子调用路径的收益。真实 epoch 已验证功能，尚无同轮完整训练 A/B 数据。

### P1 历史实验

P1 和 P2 的实现均已回退。当前训练与采集脚本使用 P0，以下数据和 NCU 文件用于查阅历史实验。

实验使用训练开关 `--fused_tgat_kv_fp16`，与 `--fused_tgat_attention --fused_kv` 同用。合并 K/V 投影通过局部 CUDA autocast 直接输出 FP16，内核从该 stride 视图读取 K/V，反向直接写出 FP16 的 dK/dV。Q、输出、dQ、点积、在线 softmax 和累加保留 FP32。模型参数与优化器沿用训练配置的 FP32 路径。局部 autocast 仍需转换投影输入及参数。FP32 路径继续作为默认配置。

在相同的 60,000 条边、2 个头、每头 50 维、Dropout 0.1 和合并 K/V stride 布局下，用 NCU Detailed 对照采集。显存字节数取 `dram__bytes_read.sum` 和 `dram__bytes_write.sum`，单位为十进制 MB。计时仅包括融合 CUDA kernel。

| 阶段 | K/V 精度 | 耗时（µs） | DRAM 读取（MB） | DRAM 写入（MB） | DRAM 吞吐 | SM 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 前向 | FP32 | 204.54 | 50.92 | 4.03 | 93.37% | 17.94% |
| 前向 | FP16 | 107.84 | 26.92 | 1.25 | 90.81% | 34.07% |
| 反向 | FP32 | 355.55 | 55.84 | 37.18 | 90.92% | 19.79% |
| 反向 | FP16 | 219.58 | 31.90 | 24.82 | 89.78% | 32.06% |

前向和反向耗时分别下降约 47.3% 和 38.2%。反向 DRAM 总流量从 93.02 MB 降至 56.72 MB，下降约 39.0%。FP16 两阶段的 DRAM 吞吐仍接近 90%，带宽依旧是主要限制。报告见 [FP32](exp-07/fused_tgat_attention_p1_fp32.ncu-rep) 和 [FP16](exp-07/fused_tgat_attention_p1_fp16.ncu-rep)。历史采集使用 `--strided-kv`，FP16 组曾追加 `--kv-fp16`。

正确性单测通过。固定输入在 Dropout 0 和 0.1 下，相对 FP32 的输出和 Q/K/V 梯度的相对 L2 误差均低于 2%。LASTFM 使用论文配置加 `--fused_kv --fused_adam --host_cache_fetch --fused_tgat_attention`，两种精度各完成 1 个 epoch。

| K/V 精度 | 训练总计时（s） | 前向（s） | 反向（s） | 验证 AP | 验证 AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 4.26 | 1.08 | 0.62 | 0.695578 | 0.756783 |
| FP16 | 4.41 | 1.14 | 0.68 | 0.695331 | 0.756642 |

FP16 的 AP 和 AUC 分别下降 0.000247 和 0.000141。这轮训练中，内核收益未转化为整轮加速。局部 autocast 的转换及投影前后向均在整轮计时内，需用训练时间线量化各项成本并重复多轮确认差异。实验中未观察到整轮收益。

### P2 历史实验

P2 沿用 P0 的 **FP32、预建 CSR 和 K/V stride 视图**。对满足 8 字节地址对齐、偶数 head 维度和偶数 K/V 跨边 stride 的输入，每个有效 lane 用 `float2` 读写相邻两个 FP32 元素。对于 `D=50`，每个 warp 使用 25 个有效 lane，张量尺寸保持 50 维。奇数维度、未对齐输入和 FP16 继续使用标量路径。

NCU 两组均使用 60,000 条边、2 个头、每头 50 维、Dropout 0.1 和相同的 FP32 跨边 stride。用 `-lineinfo` 编译并将源码导入报告。标量版 Source Counters 显示，前向有 189,000 个额外 sector 归于特征读取，另有 9,000 个归于输出写回。反向的 dK/dV 写回各贡献 90,000 个额外 sector。向量版 SASS 中对应传输使用 `LDG.E.64` 和 `STG.E.64`，两个 kernel 的 `L2 Theoretical Sectors Global Excessive` 均为零。

| 阶段 | 读写方式 | 额外 sector | DRAM 总流量（MB） | DRAM 吞吐 | Kernel 耗时（µs） |
| --- | --- | ---: | ---: | ---: | ---: |
| 前向 | 标量 | 198,000 | 69.50 | 85.75% | 281.76 |
| 前向 | float2 | 0 | 58.39 | 94.06% | 215.81 |
| 反向 | 标量 | 396,000 | 105.10 | 88.45% | 412.93 |
| 反向 | float2 | 0 | 102.33 | 90.49% | 393.02 |

同轮 NCU 采样的融合前向耗时下降 23.4%，反向下降 4.8%，合计从 694.69 µs 降至 608.83 µs，下降 12.4%。额外 sector 是指令级计数，减少的 sector 不能直接折算为 DRAM 字节，两阶段仍接近 DRAM 带宽上限。原始计数器和源码关联见 [标量报告](exp-07/fused_tgat_attention_p2_scalar.ncu-rep)、[float2 报告](exp-07/fused_tgat_attention_p2_vector.ncu-rep)。历史采集中两组都传入 `--strided-kv`，标量组曾追加 `--scalar-io`。

固定输入的输出和 Q/K/V 梯度通过原有 PyTorch 对照单测。真实 LASTFM 训练关闭 P1，沿用 `--fused_kv --fused_adam --host_cache_fetch --fused_tgat_attention`，按标量、向量、向量、标量顺序各跑两个独立的单 epoch。标量整轮计时为 4.33 / 4.25 s，向量为 4.29 / 4.25 s，差异落在这四次运行的波动范围内。标量验证 AP/AUC 为 0.695578 / 0.756783，向量为 0.695402 / 0.756771。向量路径改变了 warp 内点积加法顺序，训练结果存在小幅数值差异。当前结果确认了合并访存和融合 kernel 的收益，尚未测到稳定的整轮加速。

## aggegrator 算子分析

## 独立 TGAT 聚合算子单测与 NCU

`--fast_agg 1` 在未开启 `--fused_tgat_attention` 时调用 `MA_Function_TGAT`，对应 [aggregate_acc_kernel.cu](../getFastAgg/cuda_operators/aggregate_acc_kernel.cu) 中的前向和反向 CUDA kernel。文档中的优化 4 启用了融合 Attention，聚合在融合 kernel 内完成，前向于独立聚合分支之前返回。下表测的是异步 ESM 等配置仍使用的独立聚合路径。

单测复用 Attention 的固定拓扑。6,000 个目标节点、60,000 条边，度数按 `0, 1, 9, 10, 15, 25` 循环。输入和梯度为 FP32，边消息维度为 100。逐边消息放在 6,000 行零前缀之后，源索引各自对应一个边消息，目标索引包含重复项和孤立节点。前向输出 `[6000, 100]` 和输入梯度 `[66000, 100]` 均通过 PyTorch `index_add` 与 autograd 对照，梯度逐元素一致。

RTX 4060 Ti 使用 cp38/CUDA 11.8 的 fastAgg 和 NCU 2025.1.1。预热 20 次后采集一对 kernel，计时范围为主 kernel，输出张量的清零由另外的 kernel 完成。

| Kernel | 耗时（µs） | DRAM 吞吐 | SM 计算吞吐 | 实测占用率 | 额外全局 sector |
| --- | ---: | ---: | ---: | ---: | ---: |
| 前向 | 190.94 | 50.00%（143.84 GB/s） | 19.21% | 61.09% | 198,000 |
| 反向 | 210.30 | 64.65%（185.99 GB/s） | 17.46% | 62.64% | 198,000 |

两个 kernel 均启动 7,500 个 `dim3(128, 8)` block。特征宽度为 100，沿特征轴每条边预留 128 个线程位置，28 个在边界检查处退出。额外 sector 占各自理论请求数约 9%。前向对同一目标节点的多条边使用 `atomicAdd`，可能产生写入竞争。反向也使用原子加，而这一 TGAT 布局中的源行索引唯一，值得单独对照普通写入。当前 NCU 数字量化了吞吐和额外访存，尚未单独量化原子竞争和线程利用率各自造成的耗时。

在 `07-FAST` 目录复现。原始报告为 [tgat_aggregate_acc.ncu-rep](exp-07/tgat_aggregate_acc.ncu-rep)。

```sh
sudo /usr/local/cuda-12.8/bin/ncu --profile-from-start off \
  --kernel-name-base function \
  --kernel-name 'regex:^computation_aware_(forward|backward)_tgat_cuda_kernel$' \
  --set detailed --export docs/exp-07/tgat_aggregate_acc_repro \
  /home/l8w/miniconda3/envs/cp38/bin/python docs/exp-07/test_tgat_aggregate.py --profile
```

### 独立聚合内核优化优先级

1. **P0 · 反向对唯一消息行直接写回。** TGAT 普通采样给每条边分配独立消息行。在调用方能保证该约束时，把反向的 `atomicAdd` 改为 `d_values[src[e], f] = d_output[dst[e], f]`。首版保留输出清零，确认正确后再试验只清零未被写回的前缀。合并邻居或复用消息行的调用继续走原子累加路径。用 NCU 比较反向耗时和原子指令数，另用 CUDA Event 测量包含清零的完整反向。
2. **P1 · 前向按目标节点做 CSR 归约。** 给每个 warp 分配一个目标行，lane 沿特征维连续访问。按 CSR 遍历入边，在寄存器内累加，最后每个输出元素写一次。空行直接写零，可省掉独立的输出清零。CSR 必须包含空行并与边顺序一致，优先复用采样或 block 准备阶段的结果。先对照现有 `--fast_agg 2` 实现的 CSR 格式，再决定能否复用其内核。复测前向耗时、DRAM 读写量及高低度数行的负载，计入新增 CSR 准备成本。
3. **P2 · 针对 100 维检查访存和线程块配置。** 当前两阶段各有 198,000 个额外 sector。使用带源码行号的 NCU 报告定位具体指令，再比较较小线程块及满足对齐条件的向量读写。向量写回适用于 P0 的普通存储和 P1 的归约输出。尾部单独处理，并保留通用维度路径。比较额外 sector、实际 DRAM 字节量和耗时，避免只根据占用率或单项计数器选方案。

每项改动独立对照当前 60,000 边的单测，再用真实 LASTFM 批次复测 `--fast_agg 1 --async_esm`。验收覆盖重复目标节点、孤立节点和共享消息行的回退路径，同时记录主 kernel 与完整聚合接口的耗时。

#### P0 实施与复测

普通时序采样给每条边分配独立的源消息行。构建 block 时记录这一约束，反向将每个边梯度直接写到对应源行。共享消息行继续累加。输出仍整张清零，保障前缀和其它未写入行的梯度为零，并使本次对照只改变写回方式。加载旧 fastAgg 时自动走原子累加。独立聚合单测覆盖唯一行的两个实现和共享行回退，前向与 PyTorch 参考一致，反向梯度逐元素一致。

同一扩展在同一轮 NCU 采样中比较两个反向 kernel。固定输入沿用 60,000 条边、100 维 FP32。源码关联确认原子版写回编译为 `RED.E.ADD.F32`，直接写回版为 `STG.E`。

| 反向主 kernel 指标 | 原子累加 | 直接写回 |
| --- | ---: | ---: |
| 耗时（µs） | 241.28 | 187.39 |
| DRAM 读取（MB） | 26.98 | 2.99 |
| DRAM 写入（MB） | 24.33 | 20.85 |
| DRAM 吞吐占峰值 | 73.92% | 44.24% |
| 实测占用率 | 52.47% | 57.00% |
| 额外全局 sector | 198,000 | 198,000 |

主 kernel 耗时下降 **22.3%**，DRAM 总流量从 51.31 MB 降到 23.85 MB，下降约 **53.5%**。额外 sector 数保持 198,000，特征布局和线程块形状留待 P2。包含梯度张量分配与清零的完整聚合反向，预热 20 对后交替测各 100 次，CUDA Event 中位数从 **189.18 µs** 降到 **174.08 µs**（下降 **8.0%**），同步墙钟中位数从 193.65 µs 降到 177.99 µs。完整路径与 NCU kernel 计时来自独立运行，NCU 使用计数器重放，两组绝对值不可直接相减。

真实 LASTFM 在相同扩展上分别运行一轮，使用 `--fast_agg 1 --async_esm --fused_kv --fused_adam --host_cache_fetch`。两轮各触发 906 次对应反向。原子版和直接写回版的整轮计时分别为 4.78 s 和 4.73 s，反向阶段分别为 0.80 s 和 0.79 s，验证 AP/AUC 分别为 0.695414 / 0.756698 和 0.695360 / 0.756719。单轮对照不足以确认稳定的整轮收益。

在 `07-FAST` 目录运行。已构建的 cp38 扩展位于 `getFastAgg/build/agg-p0-local`。原始 NCU 报告为 [tgat_aggregate_p0.ncu-rep](exp-07/tgat_aggregate_p0.ncu-rep)。

```sh
export PYTHONPATH="$PWD/getFastAgg/build/agg-p0-local${PYTHONPATH:+:$PYTHONPATH}"
/home/l8w/miniconda3/envs/cp38/bin/python docs/exp-07/test_tgat_aggregate.py
/home/l8w/miniconda3/envs/cp38/bin/python docs/exp-07/test_tgat_aggregate.py --benchmark
sudo env PYTHONPATH="$PYTHONPATH" /usr/local/cuda-12.8/bin/ncu \
  --profile-from-start off --kernel-name-base function \
  --kernel-name 'regex:^computation_aware_backward_tgat_cuda_kernel$' \
  --set detailed --import-source yes --export docs/exp-07/tgat_aggregate_p0_repro \
  /home/l8w/miniconda3/envs/cp38/bin/python docs/exp-07/test_tgat_aggregate.py --profile-p0
```

#### P2 实施与复测

独立聚合沿用 P0 的唯一源消息行约束。FP32 行首满足 16 字节对齐且特征维可整除 4 时，反向使用 `float4` 搬运。一个 warp 对应一条边，100 维时由 25 个 lane 各读写 4 个相邻元素。线程块为 `32×8`，原始张量保持 100 维，无需 padding。奇数维度、未对齐的梯度输入和共享源行走各自的标量路径。三个 CUDA 单测通过，包括 99 维和地址偏移的回退用例。

同一扩展和 NCU 采样范围内比较五种配置。输入为原有固定 60,000 条边、100 维 FP32。完整接口 CUDA Event 包含输出分配与清零，预热后交替测量各 100 次，表中为中位数。NCU 时间和 sector 仅覆盖主 kernel。

| 方向 | 访存与线程块 | NCU 耗时（µs） | DRAM 总流量（MB） | DRAM 吞吐 | 额外 sector | 完整接口（µs） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 前向 | 标量 `128×8` | 204.58 | 33.17 | 56.36% | 198,000 | 110.78 |
| 前向 | 标量 `32×8` | 156.54 | 35.01 | 77.75% | 198,000 | 115.50 |
| 反向 | P0 标量 `128×8` | 183.14 | 20.69 | 39.27% | 198,000 | 187.09 |
| 反向 | 标量 `32×8` | 120.22 | 13.67 | 39.52% | 198,000 | 118.78 |
| 反向 | `float4` `32×8` | 66.75 | 16.89 | 88.06% | 0 | 90.62 |

仅缩小反向线程块就降低了耗时。保持 `32×8` 后，`float4` 又将完整反向从 118.78 µs 降至 90.62 µs。相对 P0，反向主 kernel 耗时下降 **63.6%**，完整接口下降 **51.6%**。NCU 源码关联显示 `LDG.E.128` 与 `STG.E.128`，额外 sector 从 198,000 降到零。向量版的 DRAM 总流量比同线程块的标量版更高，但实际吞吐更高。前向 `32×8` 在 NCU 重放中较快，完整接口计时却从 110.78 µs 增至 115.50 µs，训练继续使用 `128×8`。

已验证的 cp38 扩展位于 `getFastAgg/build/agg-p2-local`。训练时将该目录加到 `PYTHONPATH` 前面，独立聚合的合格反向自动启用向量路径。复现入口为 [test_tgat_aggregate.py](exp-07/test_tgat_aggregate.py) 的 `--benchmark-p2` 和 `--profile-p2`，详细原始计数器与源码见 [P2 NCU 报告](exp-07/tgat_aggregate_p2.ncu-rep)。

LASTFM 使用 `--fast_agg 1 --async_esm --fused_kv --fused_adam --host_cache_fetch`，按标量、向量、向量、标量顺序各跑两个独立的单 epoch，每轮核实 906 次对应反向调用。

| 路径 | 整轮计时（s） | 反向阶段（s） | 验证 AP | 验证 AUC |
| --- | --- | --- | --- | --- |
| P0 标量 | 4.87 / 4.64 | 0.80 / 0.78 | 0.695420 / 0.695479 | 0.756809 / 0.756742 |
| P2 向量 | 4.62 / 4.61 | 0.78 / 0.77 | 0.695537 / 0.695389 | 0.756777 / 0.756734 |

两次向量训练均完成，验证指标与标量组接近。整轮差异与标量组自身波动同量级，当前可确认固定输入的聚合收益，整轮加速幅度仍需更多轮次确认。

# 3. 采样器

### 采样正确性

对照 [01-baseline.md](01-baseline.md#1-cmd) 的原始版和论文最终版。两组均加载当前训练使用的 `sampler_core` 扩展、LASTFM 和 TGAT 配置，使用 8 个线程、两层 recent 采样、每层 fanout 10、批大小 2,000。单测生成固定种子 42 的负样本，逐批向两组传入相同的根节点及时间戳。原始版使用 `configOMP(8, 2, [])`、`sample(..., [])`，最终版使用训练入口将 `thread_bind=4` 映射后的 mode 3、现有 `static_8.npy` 及 `sample(..., [1,1,1])`。其余缓存和 GPU 算子参数在采样器接口外。

**453 个训练批次、906 个层 block 全部通过。** 以原始版的输出为标准，最终版的 `row/col/eid/nodes/ts/dts` 及 `dim_in/dim_out` 逐元素一致。两组的 `uniE[invE]` 均还原逐边 EID，`cntE` 均匹配从基线 COO 计算的非空目标行前缀和。去重表的排列可随线程进入临界区的顺序变化，因此按映射语义校验。正确性测试在同一进程维护两个独立采样器，性能测试则使用独立子进程隔离线程亲和性。

### 采样 CPU 耗时

每组完整重放三次，每轮保留采样器的时间游标，并剔除开头 20 批，统计余下 433 批。各列为三轮对应统计量的中位数，单位为 µs。总计时从 `configOMP` 开始，到 `get_ret` 返回。COO 是 `sample` 内部的计时项，包含结果合并及元数据构建。固定静态绑核表的加载、数据集读取、根节点生成、DGL block 构造、Python 侧各数组的展开和 GPU 计算均在计时外。宿主机为 16 逻辑 CPU、10 物理核心、单 NUMA 节点。

| 配置 | mode / flags | configOMP | sample | 其中 COO | get_ret | 总计中位数 | 总计 P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始版 | 2 / 空 | 0.47 | 2416.27 | 1133.97 | 49.37 | 2465.59 | 3068.78 |
| 仅更改 flags | 2 / 1,1,1 | 0.52 | 2514.82 | 1219.81 | 49.65 | 2565.40 | 3129.13 |
| 仅更改绑核 | 3 / 空 | 5.03 | 2453.68 | 1198.47 | 53.33 | 2515.89 | 3178.55 |
| 论文最终版 | 3 / 1,1,1 | 4.74 | 2407.36 | 1121.38 | 50.34 | 2462.92 | 3052.38 |

最终版比原始版每批中位数低约 **0.11%**。三轮原始版总计中位数为 2500.61 / 2448.67 / 2465.59 µs，最终版为 2462.92 / 2455.51 / 2480.55 µs，差异处在运行波动内。最终版 COO 约占 `sample` 的 **47%**，是当前最值得拆分定位的区间。

### 优化版源码中的性能不足

1. **运行时 flags 没有把原始版变成纯 COO 路径。** 空 flags 时 block 的 `uniFlag/invFlag/cntFlag` 默认均为 1。非空参数只写 `ret[0]`，且当前合并代码里 inverse 和 CSR 分支仍由编译宏控制。实际测试两组都生成元数据，所以表中的 flags 对照不能用来估算构建元数据的独立成本。先使 flags 作用于每个 block 和对应分支，再比较纯 COO 与带元数据的成本。[sampler_core.cpp](../getSamplerCore/sampler_core.cpp#L51) · [flags 赋值](../getSamplerCore/sampler_core.cpp#L687)
2. **COO 合并内有重复扫描、临界区和串行哈希。** 线程先把 EID 抄入临时向量，再在 `critical(all_eids_append)` 中串行拼接。线程本地哈希及去重向量没有参与后面的全局去重，全局路径又串行构建哈希并逐边查询 inverse。CSR 扫描还写入未用于最终输出的 `row_counts` 和 `unique_rows`。可先去掉无消费者的写入，再利用已合并的 `_ret.eid` 消除临界区拼接，分段测量合并、CSR 和去重的收益。[线程合并](../getSamplerCore/sampler_core.cpp#L286) · [CSR 与全局去重](../getSamplerCore/sampler_core.cpp#L384)
3. **每批重新设置线程亲和性。** 本机只有一个 NUMA 节点，mode 3 进入固定的 spread 分支，静态表里的配对在该分支未使用。当前每批进入 OpenMP 并调用 `pthread_setaffinity_np`，配置中位数从 0.47 增至 4.74 µs。可在同一线程团队的绑定状态未变化时复用设置，再在多 NUMA 主机验证拓扑表。[configOMP](../getSamplerCore/sampler_core.cpp#L922)
4. **临时分配和 Python 接口复制仍存在。** 每层为每个线程创建并销毁多个向量，`get_ret` 按值复制结果，随后各数组 getter 还从 C++ vector 再复制一次。本次仅测到 `get_ret` 约 50 µs，数组 getter 开销尚未计入。可分别测量缓冲复用与边界复制，同时校验 Python 持有的 block 在下一批采样后仍有效。[线程缓冲](../getSamplerCore/sampler_core.cpp#L502) · [Python 绑定](../getSamplerCore/sampler_core.cpp#L1104)

在 `07-FAST` 下运行 [test_tgat_sampler.py](exp-07/test_tgat_sampler.py) 可复现。

```sh
/home/l8w/miniconda3/envs/cp38/bin/python docs/exp-07/test_tgat_sampler.py
/home/l8w/miniconda3/envs/cp38/bin/python docs/exp-07/test_tgat_sampler.py --benchmark --repeats 3
```

### 论文配置的采样器优化优先级

以论文最终版的 **2,462.92 µs/批**为基线，其中 `sample` 为 **2,407.36 µs**，COO 合并和元数据构建为 **1,121.38 µs**。优先缩短这段约占采样耗时 47% 的路径。各实验继续生成论文配置下游需要的 `uniE`、`invE` 和 `cntE`。

| 优先级 | 方案 | 首轮验证 |
| --- | --- | --- |
| **P0** | **直接在合并后的 EID 上生成去重表和反查。** 删掉线程本地无人消费的去重表、临时 `thread_eids` 及 `critical(all_eids_append)`。使用已经按边位置写好的 `_ret.eid`，每条边只做一次哈希查询或插入，当场生成 `invE`。CSR 保持当前紧凑格式，移除无消费者的 `row_counts` 和 `unique_rows`。 | 对比合并、CSR、去重三段的时间和 `sample` P50/P95。校验 `uniE[invE] == eid`，并在真实训练批次确认特征还原一致。 |
| **P1** | **复用每线程缓冲，减少串行元数据构建。** 先把采样线程的 COO 临时向量改为 sampler 持有的缓冲，跨批保留容量。按实际静态分块大小预留空间。若 P0 后去重仍占主导，再单独对照哈希和按 EID 直接索引的代际标记表。标记表的空间按 EID 范围计算，记录峰值内存及大图上的适用条件。 | 分开测缓冲复用和去重结构的贡献，记录两层耗时、分配次数和峰值内存。 |
| **P2** | **缩短 C++ 到 Python 的结果交付。** 给返回 block 明确的共享所有权，再为只读数组提供可安全跨批持有的 NumPy 视图。先单测 `get_ret`，再测训练实际读取的全部 getter。 | 对照当前约 50 µs 的 `get_ret`，补测 getter 和 block 构造耗时。验证下一次 `sample` 或 `reset` 后，前一批数组仍然有效。 |
| **P3** | **减少重复绑核。** 同一线程团队、线程数及目标映射均不变时复用绑定。单 NUMA 主机先验证配置开销，多 NUMA 主机再验证论文静态配对表的效果。 | 对照当前 4.74 µs 的 `configOMP` 中位数及实际 CPU 映射。保留重新建立线程团队、改变线程数或映射时重新绑定的能力。 |

每次只比较一项变更。使用相同的 453 批样本、8 线程和 `[1,1,1]`，先跑基线答案对照，再在独立进程交替跑优化前后版本，至少各三轮。记录 `sample`、COO 和调用总耗时的 P50/P95，实际训练另测采样到 block 就绪的时长。以全量 COO 和时间戳逐元素一致、元数据映射等价为正确性门槛。运行时 flags 的修复可辅助拆分诊断，但关闭下游所需元数据得到的节省不计入论文配置的加速。

#### 采样器 P0 实施与复测

COO 合并完成后，直接按 `_ret.eid` 的顺序遍历，每条边通过一次 `try_emplace` 确定去重表位置并写入 `invE`。删除线程本地的无效去重、EID 临时复制和临界区拼接。紧凑 CSR 直接记录目标行变化处的边偏移，保留原有的非空行分段语义。去重表现在按 EID 在 COO 中首次出现的顺序排列，与旧版临界区拼接顺序可能不同。[合并和去重实现](../getSamplerCore/sampler_core.cpp#L329)

正确性对照使用相同工具链重编译 P0 前后的采样器。论文配置下，453 批、906 个 block 的有序 COO、节点、时间差和尺寸的 SHA-256 指纹一致，两版均通过 `uniE[invE] == eid` 和紧凑 CSR 校验。P0 新版本也通过原始配置与论文配置的全量单测。替换项目根目录的本地采样器扩展后，论文训练命令跑完一轮 LASTFM 训练和验证，AP 为 0.695477，AUC 为 0.756763。

使用同一主机、cp38、8 线程和 `[1,1,1]`，按前、后、后、前、前、后顺序交替运行，每次独立进程。每轮完整采样 453 批，剔除前 20 批后统计 433 批。表内是三轮对应统计量的中位数，单位为 µs。

| 指标 | P0 前 P50 | P0 后 P50 | P50 降幅 | P0 前 P95 | P0 后 P95 | P95 降幅 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COO 合并与元数据 | 1196.15 | 558.41 | 53.3% | 1731.82 | 733.86 | 57.6% |
| `sample` | 2496.46 | 1815.09 | 27.3% | 3174.30 | 2148.19 | 32.3% |
| `configOMP + sample + get_ret` | 2549.28 | 1873.36 | 26.5% | 3252.35 | 2233.12 | 31.3% |

总耗时 P50 为 **1.36× 加速**。三轮总耗时中位数分别从 2583.49 / 2521.98 / 2549.28 µs 变为 1873.36 / 1855.22 / 1887.32 µs。COO 计时汇总了结果合并、CSR 和去重，未单独分解三者的收益。此对照未计入 DGL block 构建与 GPU 训练，一轮真实训练用于确认下游功能。

[采样器测试脚本](exp-07/test_tgat_sampler.py) 支持通过 `TGAT_SAMPLER_EXTENSION_DIR` 指定扩展目录。对两份构建分别运行 `--fingerprint` 做跨版本校验，再交替运行 `--worker optimized --repeats 1` 复测论文配置。

#### 采样器 P1 实施与复测

P1 在 P0 上分两步。先把每线程的六个 COO 暂存 vector 放进采样器实例，跨层和跨批清空长度并复用已分配的容量，按线程实际负责的根节点数和 fanout 预留空间。然后用按 EID 直接寻址的代际表生成去重和 inverse，以每个 block 一次更新的代号区分旧记录。两种去重路径都按 COO 内首次出现的顺序生成 `uniE`。

代际表仅在 EID 非负、槽位数不超过输入 EID 数量的两倍且表大小不超过 16 MiB 时启用。其它图使用 P0 的哈希去重。LASTFM 表占用 1,293,103 个 8 字节槽位，约 9.87 MiB。缓冲容量随采样器实例保留，表中的峰值 RSS 是整个基准进程的测量值。

三组单独构建，并以 P0、缓冲复用、缓冲加代际表交替重放，各跑三轮。每轮 453 批，排除前 20 批，保持 8 线程、论文绑核模式和 `[1,1,1]`。表中为三轮对应统计量的中位数。

| 版本 | `sample` P50（µs） | COO P50（µs） | 调用总 P50（µs） | 调用总 P95（µs） | 峰值 RSS（KiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| P0 | 1824.60 | 544.63 | 1876.16 | 2343.59 | 156776 |
| 仅缓冲复用，保留哈希 | 1368.78 | 565.90 | 1425.82 | 1880.83 | 156308 |
| 缓冲复用 + 代际表 | 926.34 | 152.83 | 975.78 | 1141.22 | 161668 |

缓冲复用使总 P50 下降 24.0%，收益集中在 COO 计时区间之外。加入代际表后，总 P50 相对缓冲复用版再降 31.6%。相对 P0，最终 P1 的总 P50/P95 分别下降 **48.0% / 51.3%**，P50 为 **1.92×**，COO P50 下降约 72.0%。相比 P0，最终版的进程峰值 RSS 中位数增加 4,892 KiB。计时范围沿用 P0 的 `configOMP + sample + get_ret`。

三组的 453 批、906 个 block 的有序采样输出指纹一致，CSR 和逆映射校验通过。另将 EID 放大 1,000 倍构造稀疏编号，P1 回退到哈希后也与 P0 一致。新版采样器已放入 `07-FAST` 的默认扩展路径。分离复测时，在临时源码副本中将 `TGAT_DENSE_EID` 默认值改为 0 后构建纯缓冲复用版。通过 `TGAT_SAMPLER_EXTENSION_DIR` 选择构建，使用 `--worker optimized --repeats 1` 计时，使用 `--fingerprint --sparse-eids` 检查稀疏回退。[采样器单测](exp-07/test_tgat_sampler.py)

默认扩展路径上的论文配置已完成 1 个 LASTFM 训练 epoch 和验证，AP 为 0.695284，AUC 为 0.756681。日志中的 `t_sample` 和 `t_engine` 分别为 0.49 s 和 0.09 s。该轮用于验证训练接入，整轮训练加速未进行同轮 A/B 测量。

Ran 1 test in 2.294s
        train loss:1069469.6934  val ap:0.695578  val auc:0.756783
        t_tot, t_sample, t_engine, t_prep, t_forward, t_backward: 3.46, 0.47, 0.08, 1.25, 1.04, 0.59
=== AVG : t_tot, t_sample, t_engine, t_prep, t_forward, t_backward: 3.46, 0.47, 0.08, 1.25, 1.04, 0.59

#### 采样器 P2 实施与复测

采样器与 Python block 共享 C++ block 的所有权。每次采样生成新的 block，`get_ret()` 只交付引用。各字段 getter 保留默认的可写副本，同时支持 `copy=False` 返回只读 NumPy 视图。视图持有 block 的引用。DGL 构造、CSR 上传和缓存特征读取已接入只读路径，旧扩展仍走原 getter。单测验证视图和同字段的第二个视图共享地址，可写副本独立，且视图在下一次采样、`reset()` 和采样器销毁后仍保留原值。453 批、906 个 block 的有序输出指纹与 P1 一致，CSR 及逆映射也通过校验。

两组按 P1、P2、P2、P1、P1、P2 交替启动独立进程。每轮 453 批，排除前 20 批，保持论文配置的线程和 flags。数组阶段每层读取 `row/col/eid/nodes/ts/dts/uniE/invE/cntE` 各一次，两层共 18 个字段，保留所有返回数组直到计时结束。表中为三轮对应统计量的中位数，单位为 µs。

| 阶段 | P1 P50 | P2 P50 | P1 P95 | P2 P95 |
| --- | ---: | ---: | ---: | ---: |
| `get_ret` | 45.03 | 2.22 | 58.95 | 3.65 |
| 18 个数组 getter | 51.37 | 19.01 | 66.93 | 36.04 |
| 合计交付阶段 | 96.95 | 21.21 | 124.86 | 39.56 |
| 采样调用至交付完毕 | 1031.90 | 929.80 | 1153.49 | 1189.41 |

交付阶段 P50 下降 **78.1%（4.57×）**，其中 `get_ret` P50 下降 95.1%。采样到交付的总 P50 下降 **9.9%**，P95 本轮上升约 **3.1%**，暂未观察到总链路尾延迟改善。使用 [采样器单测](exp-07/test_tgat_sampler.py) 的 `--worker optimized --read-arrays --repeats 1` 复测，`TGAT_SAMPLER_EXTENSION_DIR` 用于选择对照扩展。

真实训练按 P1、P2、P2、P1 各跑一个独立 LASTFM epoch。记录每轮前 453 次 `to_dgl_blocks`，剔除前 20 次调用后统计。该函数计时包含其调用内的 CPU 构造和设备迁移提交。

| 版本 | DGL block 构建 P50（µs，两轮） | DGL block 构建 P95（µs，两轮） | 训练总计时（s，两轮） |
| --- | ---: | ---: | ---: |
| P1 | 1983.16 / 1787.71 | 3121.21 / 2096.93 | 9.17 / 6.64 |
| P2 | 1987.58 / 1830.59 | 2836.22 / 2277.44 | 8.98 / 7.59 |

四轮训练和验证均完成，尚未测到稳定的 DGL block 构建或整轮训练加速。当前训练会在首次将只读 NumPy 视图包装为 PyTorch tensor 时打印一条提示，相关路径只读或搬运这些 CPU 张量。默认训练扩展已更新为 P2，需要修改数组的调用仍可使用 getter 的默认副本。

Ran 2 tests in 2.599s
        train loss:1069469.6934  val ap:0.695578  val auc:0.756783
        t_tot, t_sample, t_engine, t_prep, t_forward, t_backward: 3.39, 0.43, 0.08, 1.24, 1.04, 0.58
=== AVG : t_tot, t_sample, t_engine, t_prep, t_forward, t_backward: 3.39, 0.43, 0.08, 1.24, 1.04, 0.58


#### 采样器 P3 历史实验

P3 实现已回退，当前默认训练扩展使用 P2。下文保留 P3 的历史测量数据。

P3 按采样器实例缓存线程数、绑核模式和配对表。同样的配置再次到来时，`configOMP` 只恢复 OpenMP 线程数，省去为绑核单独进入并行区。配置变化时会重建 CPU 映射并应用。实际采样工作线程在游标更新和邻居采样的现有 OpenMP 并行区中检查自己的线程本地记录与当前 CPU。新线程、更换目标或偏离目标时重新绑核。显式清除亲和性会使缓存失效。

单 NUMA 宿主机上验证了论文 mode 3 的 8 线程映射 `[0, 2, 4, 6, 8, 10, 12, 13]`，以及重复配置、切换 close 模式、线程数 8→4→8 和清除后重新绑核。P2、P3 的 453 批、906 个 block 输出指纹一致，CSR、逆映射和 P2 的视图生命周期测试均通过。多 NUMA 映射按已配置的配对表构造，本机未覆盖多 NUMA 运行验证。

按 P2、P3、P3、P2、P2、P3 顺序交替执行，每轮 453 批并剔除前 20 批，固定论文参数及同一批负样本。表中为三轮对应统计量的中位数，单位为 µs。

| 阶段 | P2 P50 | P3 P50 | P2 P95 | P3 P95 |
| --- | ---: | ---: | ---: | ---: |
| `configOMP` | 4.43 | 0.55 | 5.73 | 1.01 |
| `sample` | 909.41 | 889.57 | 1069.93 | 1081.23 |
| 采样调用至数组交付完毕 | 935.68 | 912.18 | 1114.67 | 1117.38 |

`configOMP` P50 下降 **87.6%**，P95 下降 **82.4%**。含采样和数组交付的总 P50 下降 **2.5%**，P95 相近。CPU 配置节省稳定可见，总链路数据仅反映这三轮固定批次，整轮训练加速没有做 A/B。复测继续使用 [test_tgat_sampler.py](exp-07/test_tgat_sampler.py) 的 `--worker optimized --read-arrays --repeats 1`，通过 `TGAT_SAMPLER_EXTENSION_DIR` 选择扩展。

实验期间，默认训练入口加载 P3 扩展后，论文配置完成 1 个 LASTFM 训练 epoch 和验证，AP 为 0.695572，AUC 为 0.756727。
