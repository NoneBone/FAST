"""Generate deterministic FP32 feature rows on CUDA from graph IDs."""

import torch
import triton
import triton.language as tl


STREAMS = {"node": 0x243F6A88, "edge": 0x85A308D3}
DEFAULT_BITS = 4


@triton.jit
def mix32(value):
    # MurmurHash3's uint32 finalizer, used here as a stateless integer mixer.
    value = (value ^ (value >> 16)) * tl.full((1,), 0x85EBCA6B, tl.uint32)
    value = (value ^ (value >> 13)) * tl.full((1,), 0xC2B2AE35, tl.uint32)
    return value ^ (value >> 16)


@triton.jit
def fill_features(ids, out, count, width: tl.constexpr, key: tl.constexpr, random_bits: tl.constexpr,
                  tile_rows: tl.constexpr, tile_cols: tl.constexpr):
    row = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    col = tl.program_id(1) * tile_cols + tl.arange(0, tile_cols)
    index = tl.load(ids + row, mask=row < count, other=0).to(tl.uint64)
    high = (index >> 32).to(tl.uint32)
    row_key = mix32(index.to(tl.uint32) ^ mix32(high ^ tl.full((1,), key, tl.uint32)))
    counter = col.to(tl.uint32) * tl.full((1,), 0x9E3779B9, tl.uint32)
    bits = mix32(row_key[:, None] + counter[None, :])
    center: tl.constexpr = 1 << (random_bits - 1)
    value = ((bits >> (32 - random_bits)).to(tl.int32) - center).to(tl.float32) * (1.0 / center)
    offset = row[:, None].to(tl.int64) * width + col[None, :]
    tl.store(out + offset, value, (row[:, None] < count) & (col[None, :] < width))


def generate_features(ids, width, *, kind, seed=42, bits=DEFAULT_BITS, out=None):
    """Return contiguous FP32 rows from a grid of 2**bits exactly representable values."""
    if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64) or not ids.is_cuda:
        raise ValueError("ids must be a 1D CUDA int32 or int64 tensor")
    if width < 1:
        raise ValueError("width must be positive")
    if not isinstance(bits, int) or not 1 <= bits <= 25:
        raise ValueError("bits must be an integer from 1 to 25")
    if kind not in STREAMS:
        raise ValueError("kind must be 'node' or 'edge'")
    shape = (ids.numel(), width)
    if out is None:
        out = torch.empty(shape, dtype=torch.float32, device=ids.device)
    if out.shape != shape or out.dtype != torch.float32 or out.device != ids.device or not out.is_contiguous():
        raise ValueError("out must be contiguous FP32 with the expected shape and device")
    if ids.numel():
        tile_cols = min(128, triton.next_power_of_2(width))
        tile_rows = 512 // tile_cols
        key = (seed & 0xFFFFFFFF) ^ STREAMS[kind]
        fill_features[(triton.cdiv(ids.numel(), tile_rows), triton.cdiv(width, tile_cols))](
            ids.contiguous(), out, ids.numel(), width, key, bits, tile_rows, tile_cols,
        )
    return out


def feature_tables(node_count, edge_count, node_width, edge_width, *, mode, seed=42,
                   bits=DEFAULT_BITS):
    """Materialize host feature tables for training and matched transfer tests."""
    if mode == "uniform":
        rng = torch.Generator(device="cpu").manual_seed(seed)
        return tuple(
            torch.rand((count, width), generator=rng).mul_(2).sub_(1)
            for count, width in ((node_count, node_width), (edge_count, edge_width))
        )
    if mode != "id":
        raise ValueError("mode must be 'uniform' or 'id'")
    return tuple(
        generate_features(torch.arange(count, dtype=torch.int32, device="cuda"), width,
                          kind=kind, seed=seed, bits=bits).cpu()
        for kind, count, width in (("node", node_count, node_width), ("edge", edge_count, edge_width))
    )
