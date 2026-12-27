
# baseline

本文件存储基本的命令。

## 1. cmd

```sh
# 原始版本
/home/l8w/miniconda3/envs/cp38/bin/python train.py \
  --cache_method 0 --cache_ratio 0 --csr_out 0 \
  --fast_agg 0 --fast_esm 0 --slim_trans 0 --thread_bind 2

# 论文最终版本
/home/l8w/miniconda3/envs/cp38/bin/python train.py \
  --cache_method 2 --cache_ratio 0.2 --csr_out 1 \
  --fast_agg 1 --fast_esm 1 --slim_trans 2 --thread_bind 4

# 优化1：K/V 投影合并和融合 Adam
/home/l8w/miniconda3/envs/cp38/bin/python train.py \
  --cache_method 2 --cache_ratio 0.2 --csr_out 1 \
  --fast_agg 1 --fast_esm 1 --slim_trans 2 --thread_bind 4 \
  --fused_kv --fused_adam

# 优化2：cacheOpt
/home/l8w/miniconda3/envs/cp38/bin/python train.py \
  --cache_method 2 --cache_ratio 0.2 --csr_out 1 \
  --fast_agg 1 --fast_esm 1 --slim_trans 2 --thread_bind 4 \
  --fused_kv --fused_adam --host_cache_fetch

# 优化3：同步
PYTHONPATH="$PWD/getFastAgg/build/esm-local${PYTHONPATH:+:$PYTHONPATH}" \
/home/l8w/miniconda3/envs/cp38/bin/python train.py \
--cache_method 2 --cache_ratio 0.2 --csr_out 1 --fast_agg 1 \
--fast_esm 1 --slim_trans 2 --thread_bind 4 \
--fused_kv --fused_adam --host_cache_fetch --async_esm

# 优化4：FlashGraphAttention
CUDA_HOME=/usr/local/cuda-11.8 /home/l8w/miniconda3/envs/cp38/bin/python train.py   --cache_method 2 --cache_ratio 0.2 --csr_out 1   --fast_agg 1 --fast_esm 1 --slim_trans 2 --thread_bind 4 --fused_kv --fused_adam --host_cache_fetch  --fused_tgat_attention
```

## 2. profile

```
/home/l8w/miniconda3/envs/cp38/bin/python
/usr/local/cuda-12.8/bin/nsys
/usr/local/cuda-12.8/bin/ncu
```