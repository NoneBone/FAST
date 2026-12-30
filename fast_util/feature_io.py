"""Training feature uploads with optional sampling deduplication and IBP."""

import numpy as np
import torch

from fast_util.host_features import OnlineFeatures
from fast_util.helper import RowProgress
from fast_util.slimCache import PinnedTransferBuffer
from utils import prepare_input_slim_cache, sampled_array

ROW_CHUNK = 32768
CACHE_HEADROOM_BYTES = 2 * 1024**3


def host_rows(source, ids):
    if isinstance(source, OnlineFeatures):
        return source.host_rows(ids)
    return source.index_select(0, torch.from_numpy(ids.astype(np.int64, copy=False))).float()


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def greedy_node_count(capacity, node_scores, edge_scores):
    """Split a shared row budget across two descending score lists."""
    low = max(0, capacity - len(edge_scores))
    high = min(capacity, len(node_scores))
    while low < high:
        nodes = (low + high) // 2
        edges = capacity - nodes
        if node_scores[nodes] >= edge_scores[edges - 1]:
            low = nodes + 1
        else:
            high = nodes
    return low


class FeatureIO:
    def __init__(self, sources, *, unique, use_ibp, ibp_on_demand=False, cache=None):
        self.sources = sources
        self.unique = unique
        self.reset()
        self.cache_maps = [None, None]
        self.cache_rows = [None, None]
        self.raw_staging = [PinnedTransferBuffer(), PinnedTransferBuffer()]
        self.encoded = [None] * len(sources)
        self.use_ibp = [use_ibp and isinstance(source, OnlineFeatures) for source in sources]

        if use_ibp:
            from fast_util.grid_ibp import EncodedTable, decode_rows, pack_rows, packed_width

            self.decode_rows = decode_rows
            self.pack_rows = pack_rows
            self.packed_widths = [packed_width(source.shape[1]) for source in sources]
            if ibp_on_demand:
                print('Generating and packing IBP cache misses on demand in host memory.', flush=True)
            else:
                self.encoded = [
                    EncodedTable(source, ROW_CHUNK, label=f'IBP host pre-encoding ({kind})')
                    if encoded else None
                    for kind, source, encoded in zip(('node', 'edge'), sources, self.use_ibp)
                ]
            for kind, source in enumerate(sources):
                if not self.use_ibp[kind]:
                    print(f'Feature source {("node", "edge")[kind]} uses FP32 transfer and caching.', flush=True)
                    continue
                sample = np.linspace(0, source.shape[0] - 1,
                                     min(source.shape[0], 257), dtype=np.int32)
                payload = self.upload_rows(kind, sample)
                restored = decode_rows(payload, source.shape[1]).cpu().view(torch.int32)
                expected = host_rows(source, sample).contiguous().view(torch.int32)
                if not torch.equal(restored, expected):
                    raise RuntimeError(f'IBP round-trip failed for feature source {kind}')
            self.reset()

        if cache is not None:
            self.init_cache(cache)

    def storage_layout(self, kind):
        if self.use_ibp[kind]:
            return self.packed_widths[kind], torch.uint8
        return self.sources[kind].shape[1], torch.float32

    def gather_host_rows(self, kind, ids):
        if self.encoded[kind] is not None:
            return torch.from_numpy(self.encoded[kind].rows[ids])
        rows = host_rows(self.sources[kind], ids)
        if self.use_ibp[kind]:
            return torch.from_numpy(self.pack_rows(rows.numpy()))
        return rows

    def init_cache(self, cache):
        requested = cache.cache_ratio
        row_count = sum(source.shape[0] for source in self.sources)
        row_bytes = [width * (1 if dtype == torch.uint8 else 4)
                     for width, dtype in (self.storage_layout(kind) for kind in range(len(self.sources)))]
        requested_rows = int(row_count * requested)
        free_bytes, _ = torch.cuda.mem_get_info()
        capacity = min(requested_rows, self.cache_capacity(free_bytes, row_bytes))
        rank = None
        if capacity:
            state = np.random.get_state()
            try:
                rank = cache.get_hot_cts(cache.preRate, report_progress=True)
            except torch.cuda.OutOfMemoryError:
                print('Feature cache presampling ran out of GPU memory. Disabling the cache.', flush=True)
                capacity = 0
            finally:
                np.random.set_state(state)

        if rank is not None:
            # Keep presampling scores on the host during cache allocation.
            orders = [entry[0][0].numpy() for entry in rank]
            scores = [entry[1][0].cpu().numpy() for entry in rank]
            del rank
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info()
        capacity = min(requested_rows, self.cache_capacity(free_bytes, row_bytes)) if capacity else 0

        while capacity:
            print(f'Selecting up to {capacity:,} GPU cache rows...', flush=True)
            node_count = greedy_node_count(capacity, scores[0], scores[1])
            try:
                self.cache_maps, self.cache_rows = self.allocate_cache(
                    (orders[0][:node_count], orders[1][:capacity - node_count])
                )
            except torch.cuda.OutOfMemoryError:
                print(f'Feature cache allocation failed for {capacity:,} rows. Retrying with a lower budget.',
                      flush=True)
            else:
                break
            torch.cuda.empty_cache()
            capacity //= 2

        cached = sum(len(rows) for rows in self.cache_rows if rows is not None)
        cache.cache_ratio = cached / row_count
        formats = ['IBP' if enabled else 'FP32' for enabled in self.use_ibp]
        storage = formats[0] if formats[0] == formats[1] else '/'.join(formats)
        cached_bytes = sum(tensor_bytes(rows) for rows in self.cache_rows if rows is not None)
        widths = '/'.join(map(str, row_bytes)) if row_bytes[0] != row_bytes[1] else str(row_bytes[0])
        print(f'Feature cache ratio: requested {requested:.2%}, effective {cache.cache_ratio:.2%} '
              f'({cached:,}/{row_count:,} rows, {storage}, {widths} B/row, '
              f'{cached_bytes / 1024**3:.2f} GiB; '
              f'{CACHE_HEADROOM_BYTES / 1024**3:.2f} GiB reserved for training).', flush=True)

    def cache_capacity(self, free_bytes, row_bytes):
        # Budget for the widest rows first so any greedy selection fits.
        budget = max(0, free_bytes - CACHE_HEADROOM_BYTES)
        capacity = 0
        for kind in sorted(range(len(row_bytes)), key=row_bytes.__getitem__, reverse=True):
            rows = min(self.sources[kind].shape[0], budget // row_bytes[kind])
            capacity += rows
            budget -= rows * row_bytes[kind]
            if rows < self.sources[kind].shape[0]:
                break
        return capacity

    def allocate_cache(self, selections):
        maps, tables = [], []
        for kind, (source, selection) in enumerate(zip(self.sources, selections)):
            ids = selection[selection < source.shape[0]]
            mapping = np.full(source.shape[0], -1, dtype=np.int32)
            mapping[ids] = np.arange(len(ids), dtype=np.int32)
            width, dtype = self.storage_layout(kind)
            entity = ('node', 'edge')[kind]
            storage = 'IBP' if self.use_ibp[kind] else 'FP32'
            progress = RowProgress(f'{storage} GPU cache warmup ({entity})', len(ids))
            rows = torch.empty((len(ids), width), dtype=dtype, device='cuda')
            for start in range(0, len(ids), ROW_CHUNK):
                stop = start + ROW_CHUNK
                rows[start:stop].copy_(self.gather_host_rows(kind, ids[start:stop]))
                progress.update(stop)
            maps.append(mapping)
            tables.append(rows)
        return maps, tables

    def reset(self):
        self.payload_bytes = 0
        self.metadata_bytes = 0

    def upload_index(self, array):
        tensor = torch.from_numpy(np.array(array, dtype=np.int32, copy=True))
        self.metadata_bytes += tensor_bytes(tensor)
        return tensor.cuda()

    def upload_rows(self, kind, ids):
        width, dtype = self.storage_layout(kind)
        if not len(ids):
            return torch.empty((0, width), dtype=dtype, device='cuda')
        staging = self.raw_staging[kind]
        payload = staging.reserve((len(ids), width), dtype)
        payload.copy_(self.gather_host_rows(kind, ids))
        self.payload_bytes += tensor_bytes(payload)
        return staging.upload(payload, torch.device('cuda'))

    def fetch(self, kind, ids, inverse=None):
        mapping = self.cache_maps[kind]
        if mapping is None:
            rows = self.upload_rows(kind, ids)
        else:
            locations = mapping[ids]
            misses = locations < 0
            hit_rows = self.cache_rows[kind].index_select(0, self.upload_index(locations[~misses]))
            miss_rows = self.upload_rows(kind, ids[misses])
            rows = torch.cat((hit_rows, miss_rows))
            order = np.empty(len(ids), dtype=np.int32)
            hit_count = len(hit_rows)
            order[~misses] = np.arange(hit_count, dtype=np.int32)
            order[misses] = np.arange(hit_count, len(ids), dtype=np.int32)
            inverse = order if inverse is None else order[inverse]

        if self.use_ibp[kind]:
            rows = self.decode_rows(rows, self.sources[kind].shape[1])
        return rows if inverse is None else rows.index_select(0, self.upload_index(inverse))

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
