"""Training feature uploads with optional sampling deduplication and IBP."""

from pathlib import Path
import sys

import numpy as np
import torch

from fast_util.host_features import OnlineFeatures
from fast_util.slimCache import PinnedTransferBuffer, maxinumCacheHitRate
from utils import prepare_input_slim_cache, sampled_array

ROW_CHUNK = 32768


def host_rows(source, ids):
    if isinstance(source, OnlineFeatures):
        return source.host_rows(ids)
    return source.index_select(0, torch.from_numpy(ids.astype(np.int64, copy=False))).float()


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def ibp_backend():
    from torch.utils.cpp_extension import load

    directory = Path(__file__).resolve().parents[1] / 'docs' / 'exp-05'
    sys.path.insert(0, str(directory))
    try:
        from ibp_transfer import EncodedTable, StagedRows
    finally:
        sys.path.pop(0)
    pack = load(name='ibp_pack', sources=[str(directory / 'ibp_pack.cpp')], extra_cflags=['-O3'])
    return EncodedTable, StagedRows, pack.pack_rows


class FeatureIO:
    def __init__(self, sources, *, unique, use_ibp, cache=None):
        self.sources = sources
        self.unique = unique
        self.reset()
        self.cache_maps = [None, None]
        self.cache_rows = [None, None]
        self.raw_staging = [PinnedTransferBuffer(), PinnedTransferBuffer()]
        self.encoded = None
        self.streams = [None, None]
        self.uploaded = [None, None]

        if cache is not None:
            state = np.random.get_state()
            try:
                node_hot, edge_hot = cache.get_hot_cts(cache.preRate)
            finally:
                np.random.set_state(state)
            node_order, node_scores = node_hot[0][0], node_hot[1][0]
            edge_order, edge_scores = edge_hot[0][0], edge_hot[1][0]
            capacity = int((len(node_order) + len(edge_order)) * cache.cache_ratio)
            edge_count, node_count = maxinumCacheHitRate(capacity, edge_scores, node_scores)
            for kind, selected in enumerate((node_order[:node_count], edge_order[:edge_count])):
                source = sources[kind]
                ids = selected.numpy()
                ids = ids[ids < source.shape[0]]
                mapping = np.full(source.shape[0], -1, dtype=np.int32)
                mapping[ids] = np.arange(len(ids), dtype=np.int32)
                rows = torch.empty((len(ids), source.shape[1]), device='cuda')
                for start in range(0, len(ids), ROW_CHUNK):
                    stop = start + ROW_CHUNK
                    rows[start:stop].copy_(host_rows(source, ids[start:stop]))
                self.cache_maps[kind] = mapping
                self.cache_rows[kind] = rows

        if use_ibp:
            encoded_table, self.staged_rows, self.pack_rows = ibp_backend()
            self.encoded = [
                encoded_table.from_rows(
                    source.shape, lambda ids, source=source: host_rows(source, ids), ROW_CHUNK
                )
                for source in sources
            ]
            for kind, source in enumerate(sources):
                sample = np.linspace(0, source.shape[0] - 1,
                                     min(source.shape[0], 257), dtype=np.int32)
                restored = self.upload_rows(kind, sample).cpu().view(torch.int32)
                expected = host_rows(source, sample).contiguous().view(torch.int32)
                if not torch.equal(restored, expected):
                    raise RuntimeError(f'IBP round-trip failed for feature source {kind}')
            self.reset()

    def reset(self):
        self.payload_bytes = 0
        self.metadata_bytes = 0

    def upload_index(self, array):
        tensor = torch.from_numpy(np.array(array, dtype=np.int32, copy=True))
        self.metadata_bytes += tensor_bytes(tensor)
        return tensor.cuda()

    def upload_rows(self, kind, ids):
        width = self.sources[kind].shape[1]
        if not len(ids):
            return torch.empty((0, width), device='cuda')
        if self.encoded is None:
            staging = self.raw_staging[kind]
            rows = staging.reserve((len(ids), width), torch.float32)
            rows.copy_(host_rows(self.sources[kind], ids))
            self.payload_bytes += tensor_bytes(rows)
            return staging.upload(rows, torch.device('cuda'))

        # Host staging can be reused once the previous H2D copy has finished.
        if self.uploaded[kind] is not None:
            self.uploaded[kind].synchronize()
        stream = self.streams[kind]
        if stream is None or stream.host_ends.numel() < len(ids):
            stream = self.staged_rows(self.encoded[kind], len(ids))
            self.streams[kind] = stream
            self.uploaded[kind] = torch.cuda.Event()
        request = torch.from_numpy(np.array(ids, dtype=np.int32, copy=True))
        payload, ends = stream.gather(self.pack_rows, request)
        self.payload_bytes += tensor_bytes(payload)
        self.metadata_bytes += tensor_bytes(ends)
        stream.upload(payload, ends)
        self.uploaded[kind].record()
        output = torch.empty((len(ids), width), device='cuda')
        stream.decode(output)
        return output

    def fetch(self, kind, ids, inverse=None):
        mapping = self.cache_maps[kind]
        if mapping is None:
            rows = self.upload_rows(kind, ids)
            return rows if inverse is None else rows.index_select(0, self.upload_index(inverse))

        locations = mapping[ids]
        misses = locations < 0
        hit_rows = self.cache_rows[kind].index_select(0, self.upload_index(locations[~misses]))
        miss_rows = self.upload_rows(kind, ids[misses])
        order = np.empty(len(ids), dtype=np.int32)
        hit_count = len(hit_rows)
        order[~misses] = np.arange(hit_count, dtype=np.int32)
        order[misses] = np.arange(hit_count, len(ids), dtype=np.int32)
        if inverse is not None:
            order = order[inverse]
        return torch.cat((hit_rows, miss_rows)).index_select(0, self.upload_index(order))

    def prepare(self, blocks, ret):
        node_ids = sampled_array(ret[-1], 'nodes')
        inverse = None
        if self.unique:
            node_ids, inverse = np.unique(node_ids, return_inverse=True)
        features = [self.fetch(0, node_ids, inverse)]
        for block in ret:
            if self.unique:
                ids = sampled_array(block, 'uniE')
                inverse = sampled_array(block, 'invE')
            else:
                ids = sampled_array(block, 'eid')
                inverse = None
            features.append(self.fetch(1, ids, inverse))
        return prepare_input_slim_cache(blocks, [features])
