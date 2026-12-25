"""Replay LASTFM feature requests and measure ID-only CUDA generation."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from id_features import DEFAULT_BITS, feature_tables, generate_features


EXP05 = Path(__file__).resolve().parents[1] / "exp-05"
sys.path.insert(0, str(EXP05))
from lossless_transfer import FAST_DIR, FeatureTransfer, load_extension, sample_requests


KINDS = ("node", "edge", "edge")
WIDTH = 128
SEED = 42


class GenerateOnDevice:
    def __init__(self, transfer, bits):
        self.bits = bits
        self.outputs = transfer.decoded
        self.ids_host = [torch.empty(len(out), dtype=torch.int32, pin_memory=True) for out in self.outputs]
        self.ids_gpu = [torch.empty_like(ids, device="cuda") for ids in self.ids_host]
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]

    def run_batch(self, ids):
        start = perf_counter()
        host = [buf[:request.numel()] for buf, request in zip(self.ids_host, ids)]
        device = [buf[:request.numel()] for buf, request in zip(self.ids_gpu, ids)]
        for dst, src in zip(host, ids):
            dst.copy_(src)
        stage_end = perf_counter()

        before_copy, after_copy, after_generate = self.events
        before_copy.record()
        for dst, src in zip(device, host):
            dst.copy_(src, non_blocking=True)
        after_copy.record()
        outputs = [buf[:request.numel()] for buf, request in zip(self.outputs, ids)]
        for gpu_ids, kind, out in zip(device, KINDS, outputs):
            generate_features(gpu_ids, WIDTH, kind=kind, seed=SEED, bits=self.bits, out=out)
        after_generate.record()
        after_generate.synchronize()
        total_ms = (perf_counter() - start) * 1e3
        timings = {
            "stage_ms": (stage_end - start) * 1e3,
            "h2d_ms": before_copy.elapsed_time(after_copy),
            "generate_ms": after_copy.elapsed_time(after_generate),
            "total_ms": total_ms,
        }
        return outputs, timings


def measure_generated(online, requests):
    measurements = [online.run_batch(batch)[1] for batch in requests]
    totals = {name: sum(m[name] for m in measurements) for name in measurements[0]}
    totals["h2d_bytes"] = sum(ids.numel() * 4 for batch in requests for ids in batch)
    return totals


def check_generator(bits):
    ids = torch.tensor([1, 7, 7, (1 << 32) + 7, 0], dtype=torch.int64, device="cuda")
    node = generate_features(ids, 129, kind="node", bits=bits)
    edge = generate_features(ids, 129, kind="edge", bits=bits)
    assert torch.equal(node[1], node[2])
    assert not torch.equal(node[1], node[3])
    assert not torch.equal(node[1], edge[1])
    assert not torch.equal(node[1], generate_features(ids, 129, kind="node", seed=43, bits=bits)[1])
    assert torch.equal(node[:, :31], generate_features(ids, 31, kind="node", bits=bits))
    assert torch.equal(node[:3], generate_features(ids[:3].int(), 129, kind="node", bits=bits))
    assert torch.equal(node.flip((0,)), generate_features(ids.flip((0,)), 129, kind="node", bits=bits))
    assert generate_features(ids[:0], 129, kind="node", bits=bits).shape == (0, 129)
    assert torch.all((node >= -1) & (node < 1))
    fixed_fraction_bits = min(23, 25 - bits)
    assert torch.all((node.view(torch.int32) & ((1 << fixed_fraction_bits) - 1)) == 0)


def ibp_sizes(tables):
    import ibp

    results = {}
    for kind, table in zip(("node", "edge"), tables):
        data = table[:65536].cuda().view(torch.int32)
        fit, probe = (data, data) if kind == "node" else data.chunk(2)
        mask, bitval = ibp.preprocess(fit.contiguous())
        size = ibp.get_compress_size(probe.contiguous(), mask, bitval).sum().item()
        raw = probe.numel() * probe.element_size()
        results[kind] = {
            "rows": len(probe), "raw_bytes": raw, "ibp_bytes": size,
            "saved_percent": 100 * (1 - size / raw),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--bits", type=int, default=DEFAULT_BITS, metavar="B")
    parser.add_argument("--ibp", action="store_true", help="measure upstream IBP encoded row sizes")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not 1 <= args.bits <= 25:
        parser.error("--bits must be between 1 and 25")
    torch.set_num_threads(8)
    check_generator(args.bits)

    data = FAST_DIR / "DATA" / "LASTFM"
    events = pd.read_csv(data / "edges.csv", usecols=["src", "dst", "time", "ext_roll"])
    with TemporaryDirectory(prefix="fast-id-replay-") as build:
        sampler = load_extension(
            build, "sampler_core", FAST_DIR / "getSamplerCore/sampler_core.cpp", "-fopenmp",
        ).ParallelSampler
        requests, nodes, edges = sample_requests(sampler, data, events, 2000, 8, SEED, None)

    node_table, edge_table = feature_tables(
        nodes, edges, WIDTH, WIDTH, mode="id", seed=SEED, bits=args.bits,
    )
    transfer = FeatureTransfer((node_table, edge_table, edge_table), requests)
    online = GenerateOnDevice(transfer, args.bits)
    methods = {
        "all": lambda: transfer.measure("all", requests),
        "etc": lambda: transfer.measure("etc", requests),
        "id": lambda: measure_generated(online, requests),
    }
    for batch in requests[:10]:
        transfer.run_batch("all", batch)
        transfer.run_batch("etc", batch)
        online.run_batch(batch)

    runs = {mode: [] for mode in methods}
    names = tuple(methods)
    for repeat in range(args.repeats):
        first = repeat % len(names)
        for mode in names[first:] + names[:first]:
            runs[mode].append(methods[mode]())
    for batch, ids in enumerate(requests, 1):
        expected, _, _, _ = transfer.run_batch("all", ids)
        generated, _ = online.run_batch(ids)
        for original, output in zip(expected, generated):
            if not torch.equal(original.view(torch.int32), output.view(torch.int32)):
                raise AssertionError(f"Generated features differ from the table in batch {batch}")

    fields = ("encode_ms", "gather_ms", "stage_ms", "h2d_ms", "decode_ms", "generate_ms",
              "total_ms", "h2d_bytes")
    results = {
        mode: {field: median(run[field] for run in samples) for field in fields if field in samples[0]}
        for mode, samples in runs.items()
    }
    report = {"batches": len(requests), "random_bits": args.bits, "median": results, "runs": runs}
    if args.ibp:
        uniform = feature_tables(nodes, min(edges, 65536), WIDTH, WIDTH, mode="uniform", seed=SEED)
        report["ibp_payload_sizes"] = {"uniform": ibp_sizes(uniform),
                                       "id": ibp_sizes((node_table, edge_table))}
    print(json.dumps(report))


if __name__ == "__main__":
    main()
