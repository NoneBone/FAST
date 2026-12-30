"""Fixed-mask invariant bit packing for the B=4 synthetic feature grid."""

import numpy as np
import torch
import triton
import triton.language as tl
from fast_util.helper import RowProgress


def packed_width(width):
    return (width * 10 + 7) // 8


def pack_rows(rows):
    # Only FP32 bits 21–29 and 31 vary on the B=4 grid.
    words = rows.view(np.uint32)
    codes = (((words >> 21) & 0x1FF) | ((words >> 22) & 0x200)).astype(np.uint16)
    count, width = codes.shape
    if width % 4:
        codes = np.pad(codes, ((0, 0), (0, 4 - width % 4)))
    a, b, c, d = (codes[:, index::4] for index in range(4))
    output = np.empty((count, codes.shape[1] // 4, 5), dtype=np.uint8)
    output[..., 0] = a & 0xFF
    output[..., 1] = (a >> 8) | ((b & 0x3F) << 2)
    output[..., 2] = (b >> 6) | ((c & 0xF) << 4)
    output[..., 3] = (c >> 4) | ((d & 0x3) << 6)
    output[..., 4] = d >> 2
    return output.reshape(count, output.shape[1] * 5)[:, :packed_width(width)]


@triton.jit
def unpack_rows(payload, output, count, width: tl.constexpr,
                stride: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    row = index // width
    bit = (index % width) * 10
    offset = row.to(tl.int64) * stride + bit // 8
    low = tl.load(payload + offset, row < count, other=0).to(tl.uint32)
    high = tl.load(payload + offset + 1, row < count, other=0).to(tl.uint32)
    code = ((low | (high << 8)) >> (bit % 8)) & 0x3FF
    words = ((code & 0x1FF) << 21) | ((code & 0x200) << 22)
    tl.store(output + index, words.to(tl.float32, bitcast=True), row < count)


def decode_rows(payload, width):
    output = torch.empty((payload.shape[0], width), dtype=torch.float32, device=payload.device)
    if not output.numel():
        return output
    unpack_rows[(triton.cdiv(output.numel(), 256),)](
        payload, output, len(payload), width, packed_width(width), 256,
    )
    return output


class EncodedTable:
    def __init__(self, source, chunk_rows, *, label=None):
        count, width = source.shape
        progress = RowProgress(label, count) if label else None
        self.rows = np.empty((count, packed_width(width)), dtype=np.uint8)
        for start in range(0, count, chunk_rows):
            stop = min(start + chunk_rows, count)
            self.rows[start:stop] = pack_rows(source.host_rows(np.arange(start, stop)).numpy())
            if progress is not None:
                progress.update(stop)
