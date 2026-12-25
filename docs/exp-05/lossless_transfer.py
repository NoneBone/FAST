"""Benchmark all, ETC and optional IBP feature preparation on FAST TGAT requests."""

import argparse
from functools import partial
import importlib.util
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.cpp_extension import include_paths


FAST_DIR = Path(__file__).resolve().parents[2]
MODES = ("all", "etc")
RANDOM_EDGE_WIDTHS = {"LASTFM": 128, "WIKITALK": 172}
REAL_EDGE_DATASETS = ("REDDIT", "WIKIPEDIA")
TIMINGS = ("encode_ms", "gather_ms", "h2d_ms", "decode_ms", "total_ms")
STREAMS = ("node", "edge_layer1", "edge_layer2")


def load_extension(build_dir, name, source, *compiler_flags):
    # Use the active PyTorch installation's pybind11 headers.
    module_path = Path(build_dir) / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    includes = [sysconfig.get_path("include"), *include_paths()]
    subprocess.run(
        ["c++", "-O3", "-std=c++17", "-shared", "-fPIC", *compiler_flags,
         *(f"-I{path}" for path in includes),
         str(source), "-o", str(module_path)],
        check=True,
    )
    spec = importlib.util.spec_from_file_location(name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample_requests(sampler_type, data_dir, events, batch_size, threads, seed, max_batches):
    train = events.loc[events["ext_roll"] == 0]
    # FAST advances per-node timestamp cursors, so replay batches in temporal order.
    if not train["time"].is_monotonic_increasing:
        train = train.sort_values("time", kind="stable")
    src = train["src"].to_numpy(dtype=np.int32)
    dst = train["dst"].to_numpy(dtype=np.int32)
    timestamps = train["time"].to_numpy(dtype=np.float32)
    with np.load(data_dir / "ext_full.npz") as graph:
        node_count = len(graph["indptr"]) - 1
        edge_count = int(graph["eid"].max()) + 1
        sampler = sampler_type(
            graph["indptr"], graph["indices"], graph["eid"], graph["ts"].astype(np.float32),
            threads, 1, 2, [10, 10], True, False, 1, 0.0,
        )
    sampler.configOMP(threads, 2, [])
    rng = np.random.default_rng(seed)
    requests = []
    for start in range(0, len(train), batch_size):
        stop = start + batch_size
        ts = timestamps[start:stop]
        negatives = rng.integers(node_count, size=len(ts), dtype=np.int32)
        roots = np.concatenate((src[start:stop], dst[start:stop], negatives))
        sampler.sample(roots, np.tile(ts, 3), [0, 0, 0])
        layer1, layer2 = sampler.get_ret()
        # TGAT consumes the outermost block's node features and both blocks' edge features.
        requests.append(tuple(map(torch.from_numpy, (layer2.nodes(), layer1.eid(), layer2.eid()))))
        if len(requests) == max_batches:
            break
    return requests, node_count, edge_count


def node_features_from_edges(events, edges, node_count):
    # CSV row positions are the CSR edge IDs for these feature tables.
    ordered = events if events["time"].is_monotonic_increasing else events.sort_values("time", kind="stable")
    positions = np.arange(len(ordered), dtype=np.int64)
    first = np.full(node_count, len(ordered), dtype=np.int64)
    for endpoint in ("src", "dst"):
        np.minimum.at(first, ordered[endpoint].to_numpy(dtype=np.int64), positions)
    present = first < len(ordered)
    edge_ids = ordered.index.to_numpy(dtype=np.int64)[first[present]]
    nodes = edges.new_zeros((node_count, edges.shape[1]))
    nodes[present] = edges[edge_ids]
    return nodes


class FeatureTransfer:
    def __init__(self, tables, requests):
        self.tables = tables
        capacities = [max(batch[i].numel() for batch in requests) for i in range(len(tables))]
        shapes = [(count, table.shape[1]) for count, table in zip(capacities, tables)]
        # Reusable staging buffers, with identical H2D paths for all and ETC.
        self.host_rows = [torch.empty(shape, pin_memory=True) for shape in shapes]
        self.device_rows = [torch.empty_like(rows, device="cuda") for rows in self.host_rows]
        self.host_inverse = [
            torch.empty(count, dtype=torch.int64, pin_memory=True) for count in capacities
        ]
        self.device_inverse = [torch.empty_like(inv, device="cuda") for inv in self.host_inverse]
        self.decoded = [torch.empty_like(rows) for rows in self.device_rows]
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        self.ibp = None

    def run_batch(self, mode, ids):
        if mode == "ibp":
            return self.run_ibp(ids)
        start = perf_counter()
        if mode == "etc":
            unique = []
            for request, inv_buf in zip(ids, self.host_inverse):
                keys, inverse = torch.unique(request, return_inverse=True)
                unique.append(keys)
                inv_buf[:inverse.numel()].copy_(inverse)
        else:
            unique = ids
        encode_end = perf_counter()

        rows = [buf[:keys.numel()] for buf, keys in zip(self.host_rows, unique)]
        for table, keys, out in zip(self.tables, unique, rows):
            torch.index_select(table, 0, keys, out=out)
        gather_end = perf_counter()

        h2d_start, h2d_end, decode_end = self.events
        h2d_start.record()
        device_rows = [buf[:host.shape[0]] for buf, host in zip(self.device_rows, rows)]
        for device, host in zip(device_rows, rows):
            device.copy_(host, non_blocking=True)
        inverse_indices = []
        if mode == "etc":
            for request, device, host in zip(ids, self.device_inverse, self.host_inverse):
                count = request.numel()
                inverse_indices.append(device[:count].copy_(host[:count], non_blocking=True))
        h2d_end.record()

        output = device_rows
        if mode == "etc":
            output = [buf[:request.numel()] for buf, request in zip(self.decoded, ids)]
            for device, inverse, out in zip(device_rows, inverse_indices, output):
                torch.index_select(device, 0, inverse, out=out)
            decode_end.record()
        self.events[2 if mode == "etc" else 1].synchronize()
        total_ms = (perf_counter() - start) * 1e3
        timings = (
            (encode_end - start) * 1e3 if mode == "etc" else 0.0,
            (gather_end - encode_end) * 1e3,
            h2d_start.elapsed_time(h2d_end),
            h2d_end.elapsed_time(decode_end) if mode == "etc" else 0.0,
            total_ms,
        )
        payload = [row.numel() * row.element_size() for row in rows]
        metadata = sum(inv.numel() * inv.element_size() for inv in inverse_indices)
        return output, timings, payload, metadata

    def run_ibp(self, ids):
        start = perf_counter()
        packets = [
            stream.gather(self.ibp.pack_rows, request)
            for stream, request in zip(self.ibp.streams, ids)
        ]
        gather_end = perf_counter()
        h2d_start, h2d_end, decode_end = self.events
        h2d_start.record()
        for stream, (payload, row_ends) in zip(self.ibp.streams, packets):
            stream.upload(payload, row_ends)
        h2d_end.record()
        output = [buf[:request.numel()] for buf, request in zip(self.decoded, ids)]
        for stream, rows in zip(self.ibp.streams, output):
            stream.decode(rows)
        decode_end.record()
        decode_end.synchronize()
        total_ms = (perf_counter() - start) * 1e3
        timings = (
            0.0, (gather_end - start) * 1e3, h2d_start.elapsed_time(h2d_end),
            h2d_end.elapsed_time(decode_end), total_ms,
        )
        payload = [words.numel() * words.element_size() for words, _ in packets]
        metadata = sum(ends.numel() * ends.element_size() for _, ends in packets)
        return output, timings, payload, metadata

    def measure(self, mode, requests):
        timings, payload, metadata = [], [], 0
        for ids in requests:
            _, batch_times, batch_payload, batch_metadata = self.run_batch(mode, ids)
            timings.append(batch_times)
            payload.append(batch_payload)
            metadata += batch_metadata
        stats = dict(zip(TIMINGS, np.sum(timings, axis=0).tolist()))
        stats["feature_bytes"] = dict(zip(STREAMS, np.sum(payload, axis=0).tolist()))
        stats["inverse_bytes"] = metadata if mode == "etc" else 0
        stats["ibp_offset_bytes"] = metadata if mode == "ibp" else 0
        stats["h2d_bytes"] = sum(stats["feature_bytes"].values()) + metadata
        return stats

    def verify(self, requests, modes):
        for batch, ids in enumerate(requests):
            full, _, _, _ = self.run_batch("all", ids)
            expected = [rows.clone() for rows in full]
            for mode in modes[1:]:
                decoded, _, _, _ = self.run_batch(mode, ids)
                for stream, all_rows, decoded_rows in zip(STREAMS, expected, decoded):
                    if not torch.equal(all_rows.view(torch.int32), decoded_rows.view(torch.int32)):
                        raise AssertionError(f"{mode}, batch {batch + 1}, {stream}: feature bytes differ")


def benchmark(sampler_type, args, dataset, make_ibp):
    data_dir = args.data_root / dataset
    print(f"{dataset}: sampling training requests", file=sys.stderr, flush=True)
    events = pd.read_csv(data_dir / "edges.csv", usecols=["src", "dst", "time", "ext_roll"])
    requests, node_count, edge_count = sample_requests(
        sampler_type, data_dir, events, args.batch_size, args.threads, args.seed, args.max_batches,
    )
    if dataset in REAL_EDGE_DATASETS:
        edges = torch.load(data_dir / "edge_features.pt", map_location="cpu").float()
        nodes = node_features_from_edges(events, edges, node_count)
    else:
        rng = torch.Generator().manual_seed(args.seed)
        edges = torch.randn((edge_count, RANDOM_EDGE_WIDTHS[dataset]), generator=rng)
        nodes = torch.randn((node_count, edges.shape[1]), generator=rng)
    transfer = FeatureTransfer((nodes, edges, edges), requests)
    modes = MODES
    if make_ibp is not None:
        print(f"{dataset}: preparing IBP tables", file=sys.stderr, flush=True)
        transfer.ibp = make_ibp(transfer.tables, requests)
        modes = (*modes, "ibp")

    for ids in requests[:10]:
        for mode in modes:
            transfer.run_batch(mode, ids)

    runs = {mode: [] for mode in modes}
    for repeat in range(args.repeats):
        first = repeat % len(modes)
        for mode in modes[first:] + modes[:first]:
            print(f"{dataset}: {mode}, repeat {repeat + 1}/{args.repeats}", file=sys.stderr, flush=True)
            runs[mode].append(transfer.measure(mode, requests))
    print(f"{dataset}: verifying {len(requests)} batches", file=sys.stderr, flush=True)
    transfer.verify(requests, modes)

    summaries = {}
    for mode, measurements in runs.items():
        summaries[mode] = {key: median(run[key] for run in measurements) for key in TIMINGS}
        summaries[mode].update({key: value for key, value in measurements[0].items() if key not in TIMINGS})
        summaries[mode]["saved_percent"] = 100 * (
            1 - summaries[mode]["h2d_bytes"] / runs["all"][0]["h2d_bytes"]
        )
    return {
        "dataset": dataset, "batches": len(requests), "feature_dim": edges.shape[1],
        "batch_size": args.batch_size, "seed": args.seed, "threads": args.threads,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "verified_batches": len(requests), "median": summaries, "runs": runs,
        "ibp_setup": transfer.ibp.summary() if transfer.ibp is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", choices=(*RANDOM_EDGE_WIDTHS, *REAL_EDGE_DATASETS),
        nargs="+", default=["LASTFM", "REDDIT"],
    )
    parser.add_argument("--data-root", type=Path, default=FAST_DIR.parent / "00-COMMON" / "DATA")
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int, help="only replay the first N training batches")
    parser.add_argument("--ibp", action="store_true", help="include the upstream IBP codec")
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.repeats) < 1 or (
        args.max_batches is not None and args.max_batches < 1
    ):
        parser.error("batch size, threads, repeats and max batches must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the H2D benchmark")
    if args.ibp:
        try:
            from ibp_transfer import IBPTransfer
        except ImportError as error:
            parser.error(f"IBP requires the upstream ibp extension and Triton ({error})")
    torch.set_num_threads(args.threads)

    with TemporaryDirectory(prefix="fast-lossless-") as build_dir:
        sampler_type = load_extension(
            build_dir, "sampler_core", FAST_DIR / "getSamplerCore" / "sampler_core.cpp", "-fopenmp",
        ).ParallelSampler
        make_ibp = None
        if args.ibp:
            ibp_pack = load_extension(build_dir, "ibp_pack", Path(__file__).with_name("ibp_pack.cpp"))
            make_ibp = partial(IBPTransfer, ibp_pack.pack_rows)
        for dataset in args.data:
            print(json.dumps(benchmark(sampler_type, args, dataset, make_ibp)), flush=True)


if __name__ == "__main__":
    main()
