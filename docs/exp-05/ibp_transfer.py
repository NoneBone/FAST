"""Stage exact-length IBP row payloads for the upstream fixed-stride decoder."""

from time import perf_counter

import ibp
import numpy as np
import torch
import triton
import triton.language as tl

CALIBRATION_ROWS = 32768


@triton.jit
def unpack_rows(payload, ends, slots, flags, count, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    tail = tl.load(ends + row)
    head = tl.load(ends + row - 1, mask=row > 0, other=0)
    col = tl.arange(0, block)
    words = tl.load(payload + head + col, mask=col < tail - head, other=0)
    tl.store(slots + row * width + col, words, mask=col < width)

    if row % 32 == 0:
        bit = tl.arange(0, 32)
        index = row + bit
        stop = tl.load(ends + index, mask=index < count, other=0)
        start = tl.load(ends + index - 1, mask=(index > 0) & (index < count), other=0)
        compressed = (index < count) & (stop - start < width)
        mask = tl.sum(tl.where(compressed, 1 << bit, 0).to(tl.uint32), 0)
        tl.store(flags + row // 32, mask)


class EncodedTable:
    @classmethod
    def from_rows(cls, shape, read_rows, chunk_rows):
        """Fit once and encode bounded chunks from a CPU row source."""
        table = cls.__new__(cls)
        count, width = shape
        start = perf_counter()
        sample = np.linspace(0, count - 1, min(count, CALIBRATION_ROWS), dtype=np.int64)
        fit = read_rows(sample).contiguous().view(torch.int32).cuda()
        table.mask, table.bitval = ibp.preprocess(fit)
        torch.cuda.synchronize()
        table.fit_ms = (perf_counter() - start) * 1e3

        start = perf_counter()
        table.rows = np.empty(shape, dtype=np.int32)
        table.lengths = np.empty(count, dtype=np.int32)
        table.compressed_rows = 0
        for offset in range(0, count, chunk_rows):
            end = min(count, offset + chunk_rows)
            encoded = read_rows(np.arange(offset, end)).contiguous().view(torch.int32).cuda()
            sizes = ibp.get_compress_size(encoded, table.mask, table.bitval).cpu().numpy()
            bitmap = ibp.compress_inplace(encoded, table.mask, table.bitval).cpu().numpy()
            flags = np.unpackbits(bitmap.view(np.uint8), bitorder="little", count=end - offset)
            table.rows[offset:end] = encoded.cpu().numpy()
            table.lengths[offset:end] = np.where(flags, sizes // 4, width)
            table.compressed_rows += int(flags.sum())
        table.encode_ms = (perf_counter() - start) * 1e3
        return table

    def __init__(self, table, calibration):
        start = perf_counter()
        words = table.view(torch.int32)
        # Use the upstream threshold sweep on a subset of training requests.
        fit = words.index_select(0, calibration).cuda()
        self.mask, self.bitval = ibp.preprocess(fit)
        torch.cuda.synchronize()
        self.fit_ms = (perf_counter() - start) * 1e3

        start = perf_counter()
        encoded = words.cuda()
        sizes = ibp.get_compress_size(encoded, self.mask, self.bitval).cpu()
        bitmap = ibp.compress_inplace(encoded, self.mask, self.bitval).cpu().numpy()
        self.rows = encoded.cpu().numpy()
        flags = np.unpackbits(bitmap.view(np.uint8), bitorder="little", count=len(table))
        # Use the encoder bitmap as the authority on whether a row fell back to FP32.
        self.lengths = np.where(flags, sizes.numpy() // 4, table.shape[1]).astype(np.int32)
        self.compressed_rows = int(flags.sum())
        self.encode_ms = (perf_counter() - start) * 1e3

    def summary(self):
        return {
            "fit_ms": self.fit_ms,
            "encode_ms": self.encode_ms,
            "compressed_rows": self.compressed_rows,
            "rows": self.rows.shape[0],
            "full_table_payload_bytes": int(self.lengths.sum()) * 4,
            "codebook_gpu_bytes": (self.mask.numel() + self.bitval.numel()) * 4,
        }


class StagedRows:
    def __init__(self, table, capacity):
        self.table = table
        width = table.rows.shape[1]
        self.host_payload = torch.empty(capacity * width, dtype=torch.int32, pin_memory=True)
        self.host_ends = torch.empty(capacity, dtype=torch.int32, pin_memory=True)
        self.device_payload = torch.empty_like(self.host_payload, device="cuda")
        self.device_ends = torch.empty_like(self.host_ends, device="cuda")
        self.slots = torch.empty((capacity, width), dtype=torch.int32, device="cuda")
        self.flags = torch.empty(triton.cdiv(capacity, 32), dtype=torch.int32, device="cuda")

    def gather(self, pack_rows, request):
        ends = self.host_ends[:request.numel()]
        words = pack_rows(
            self.table.rows, self.table.lengths, request.numpy(), self.host_payload.numpy(), ends.numpy(),
        )
        return self.host_payload[:words], ends

    def upload(self, payload, ends):
        count = ends.numel()
        self.device_payload[:payload.numel()].copy_(payload, non_blocking=True)
        self.device_ends[:count].copy_(ends, non_blocking=True)

    def decode(self, output):
        count, width = output.shape
        if count == 0:
            return
        unpack_rows[(count,)](
            self.device_payload, self.device_ends, self.slots, self.flags,
            count, width, triton.next_power_of_2(width),
        )
        # The block decoder waits for shared mask copies before its block barrier.
        ibp.decompress_fetch(
            self.slots[:count], self.table.mask, self.table.bitval, self.flags,
            output.device, imp=1, output_tensor=output.view(torch.int32),
        )


class IBPTransfer:
    def __init__(self, pack_rows, tables, requests):
        self.pack_rows = pack_rows
        nodes, edges, _ = tables
        seen = np.zeros(len(edges), dtype=np.bool_)
        for _, layer1, layer2 in requests:
            seen[layer1.numpy()] = True
            seen[layer2.numpy()] = True
        edge_ids = np.flatnonzero(seen)
        if len(edge_ids) == 0:
            edge_ids = np.array([0])
        sample = edge_ids[np.linspace(0, len(edge_ids) - 1, min(len(edge_ids), CALIBRATION_ROWS), dtype=int)]
        node_sample = torch.linspace(
            0, len(nodes) - 1, min(len(nodes), CALIBRATION_ROWS), dtype=torch.int64,
        )
        self.nodes = EncodedTable(nodes, node_sample)
        self.edges = EncodedTable(edges, torch.from_numpy(sample))
        self.streams = [
            StagedRows(table, max(batch[i].numel() for batch in requests))
            for i, table in enumerate((self.nodes, self.edges, self.edges))
        ]

    def summary(self):
        return {"node": self.nodes.summary(), "edge": self.edges.summary()}
