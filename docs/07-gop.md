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

单测固定 6,000 个目标节点、60,000 条边、2 个头和每头 50 维。节点度数按 `0, 1, 9, 10, 15, 25` 循环，覆盖孤立节点和非均匀归约。分别验证注意力 Dropout 为 0 和 0.1 的训练路径。性能实验仍使用每个节点度数恒为 10 的输入。

```sh
/home/l8w/miniconda3/envs/cp38/bin/python docs/exp-07/test_tgat_attention.py
```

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
