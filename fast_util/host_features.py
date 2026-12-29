"""Deterministic feature rows generated in CPU memory."""

import numpy as np
import torch

STREAMS = {'node': 0x243F6A88, 'edge': 0x85A308D3}


def mix32(value):
    value = (value ^ (value >> 16)) * np.uint32(0x85EBCA6B)
    value = (value ^ (value >> 13)) * np.uint32(0xC2B2AE35)
    return value ^ (value >> 16)


class OnlineFeatures:
    def __init__(self, count, width, kind, seed=42):
        self.shape = (count, width)
        self.key = np.uint32((seed & 0xFFFFFFFF) ^ STREAMS[kind])
        self.counter = np.arange(width, dtype=np.uint32) * np.uint32(0x9E3779B9)

    def host_rows(self, ids):
        ids = np.asarray(ids, dtype=np.uint64)
        high = (ids >> 32).astype(np.uint32)
        keys = mix32(ids.astype(np.uint32) ^ mix32(high ^ self.key))
        bits = mix32(keys[:, None] + self.counter[None, :])
        rows = (bits >> 28).astype(np.float32)
        rows -= 8
        rows *= 0.125
        return torch.from_numpy(rows)

    def fetch(self, ids):
        if isinstance(ids, torch.Tensor):
            ids = ids.cpu().numpy()
        return self.host_rows(ids).cuda()
