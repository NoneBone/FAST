
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd


CHUNK_ROWS = 1_000_000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='BITCOIN', help='dataset name')
    parser.add_argument(
        '--txt',
        type=Path,
        default='DATA/BITCOIN/soc-bitcoin.edges',
        help='input file path (edges.csv is written beside it)',
    )
    args = parser.parse_args()
    start = time.perf_counter()

    print('read edges...', flush=True)
    columns = ['src', 'dst', 'time']
    with pd.read_csv(
        args.txt,
        sep=r'\s+',
        skiprows=1,
        header=None,
        names=columns,
        dtype=np.int64,
        chunksize=CHUNK_ROWS,
    ) as reader:
        edges = np.concatenate([chunk.to_numpy() for chunk in reader], axis=0)

    print('reindex...', flush=True)
    # Collect unique IDs in chunks to avoid sorting all endpoints at once.
    chunk_nodes = []
    for start_row in range(0, len(edges), CHUNK_ROWS):
        endpoints = edges[start_row:start_row + CHUNK_ROWS, :2]
        chunk_nodes.append(np.unique(endpoints))
    nodes = np.unique(np.concatenate(chunk_nodes)) if chunk_nodes else np.empty(0, dtype=np.int64)
    del chunk_nodes

    print('sort by time...', flush=True)
    timestamps = edges[:, 2]
    order = timestamps.argsort(kind='quicksort')
    time_min = timestamps[order[0]] if len(order) else 0
    validation_start = int(0.7 * len(order))
    test_start = int(0.85 * len(order))

    output_path = args.txt.with_name('edges.csv')
    print(f'save csv to {output_path}...', flush=True)
    with output_path.open('w', newline='') as output:
        output.write(',src,dst,time,ext_roll\n')
        for start_row in range(0, len(order), CHUNK_ROWS):
            batch = edges[order[start_row:start_row + CHUNK_ROWS]]
            ranks = np.arange(start_row, start_row + len(batch))
            frame = pd.DataFrame({
                'src': np.searchsorted(nodes, batch[:, 0]),
                'dst': np.searchsorted(nodes, batch[:, 1]),
                'time': batch[:, 2] - time_min,
                'ext_roll': (ranks >= validation_start).astype(np.int64) + (ranks >= test_start),
            }, index=ranks)
            frame.to_csv(output, header=False)

    print(f'Cost Time {time.perf_counter() - start:.4f} s')


if __name__ == '__main__':
    main()
