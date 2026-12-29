import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd


CHUNK_ROWS = 1_000_000
INDEX_MAX = np.iinfo(np.int32).max


def count_edges(csv_path, add_reverse):
    degrees = np.zeros(0, dtype=np.int64)
    num_nodes = 0
    num_edges = 0
    with pd.read_csv(
        csv_path, usecols=['src', 'dst'], dtype=np.int64, chunksize=CHUNK_ROWS
    ) as reader:
        for chunk in reader:
            if chunk.empty:
                continue
            src = chunk['src'].to_numpy()
            dst = chunk['dst'].to_numpy()
            if min(src.min(), dst.min()) < 0:
                raise ValueError('Node IDs must be nonnegative')
            num_nodes = max(num_nodes, int(max(src.max(), dst.max())) + 1)
            num_edges += len(chunk)
            if num_nodes - 1 > INDEX_MAX or num_edges * (1 + add_reverse) > INDEX_MAX:
                raise ValueError('Graph exceeds the int32 range of the NPZ format')
            if num_nodes > len(degrees):
                degrees.resize(max(num_nodes, 2 * len(degrees)), refcheck=False)
            np.add.at(degrees, src, 1)
            if add_reverse:
                np.add.at(degrees, dst, 1)

    indptr = np.empty(num_nodes + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(degrees[:num_nodes], dtype=np.int32, out=indptr[1:])
    return indptr


def fill_adjacency(csv_path, indptr, add_reverse):
    size = int(indptr[-1])
    indices = np.empty(size, dtype=np.int32)
    ts = np.empty(size, dtype=np.float32)
    eid = np.empty(size, dtype=np.int32)
    cursor = indptr[:-1].copy()
    edge_offset = 0

    with pd.read_csv(
        csv_path,
        usecols=['src', 'dst', 'time'],
        dtype={'src': np.int32, 'dst': np.int32, 'time': np.float64},
        chunksize=CHUNK_ROWS,
    ) as reader:
        for chunk in reader:
            if chunk.empty:
                continue
            src = chunk['src'].to_numpy()
            dst = chunk['dst'].to_numpy()
            times = chunk['time'].to_numpy().astype(np.float32)
            ids = np.arange(edge_offset, edge_offset + len(chunk), dtype=np.int32)
            edge_offset += len(chunk)

            if add_reverse:
                src, dst = np.column_stack((src, dst)).ravel(), np.column_stack((dst, src)).ravel()
                times = np.repeat(times, 2)
                ids = np.repeat(ids, 2)

            # Preserve CSV order within each node, including interleaved reverse edges.
            order = np.argsort(src, kind='stable')
            sorted_src = src[order]
            group_starts = np.r_[0, np.flatnonzero(sorted_src[1:] != sorted_src[:-1]) + 1]
            group_sizes = np.diff(group_starts, append=len(order))
            nodes = sorted_src[group_starts]
            positions = np.arange(len(order))
            positions += np.repeat(cursor[nodes] - group_starts, group_sizes)
            indices[positions] = dst[order]
            ts[positions] = times[order]
            eid[positions] = ids[order]
            cursor[nodes] += group_sizes

    return indices, ts, eid


def sort_adjacency(indptr, indices, ts, eid):
    for first_node in range(0, len(indptr) - 1, CHUNK_ROWS):
        pointers = indptr[first_node:first_node + CHUNK_ROWS + 1]
        for node in np.flatnonzero(np.diff(pointers) > 1):
            begin, end = pointers[node:node + 2]
            order = np.argsort(ts[begin:end])
            indices[begin:end] = indices[begin:end][order]
            ts[begin:end] = ts[begin:end][order]
            eid[begin:end] = eid[begin:end][order]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='LASTFM', help='dataset name')
    parser.add_argument('--add_reverse', action='store_true')
    args = parser.parse_args()
    start = time.perf_counter()
    directory = Path('DATA') / args.data
    csv_path = directory / 'edges.csv'

    print('Counting edges...', flush=True)
    indptr = count_edges(csv_path, args.add_reverse)
    print(f'num_nodes: {len(indptr) - 1}', flush=True)
    print('Building adjacency...', flush=True)
    indices, ts, eid = fill_adjacency(csv_path, indptr, args.add_reverse)
    print('Sorting by timestamp...', flush=True)
    sort_adjacency(indptr, indices, ts, eid)

    print('Saving...', flush=True)
    np.savez(directory / 'ext_full.npz', indptr=indptr, indices=indices, ts=ts, eid=eid)
    print(f'Cost Time {time.perf_counter() - start:.4f} s')


if __name__ == '__main__':
    main()
