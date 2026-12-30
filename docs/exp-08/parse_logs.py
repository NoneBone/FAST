"""Print the selected feature-transfer groups as a Markdown table."""

import argparse
from pathlib import Path
import re


METHODS = ('原始', 'Unique', 'IBP', 'Unique + IBP')
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'


def read_metrics(path):
    if not path.exists():
        return ['—'] * 6 + ['未运行']
    text = path.read_text(errors='replace')
    exit_status = re.search(r'^Exit status: (\d+)\s*$', text, re.M)
    if exit_status is None or exit_status[1] != '0':
        return ['—'] * 6 + ['未完成']
    io = re.search(r'^Feature H2D train epoch 0: payload_bytes=(\d+) metadata_bytes=(\d+)', text, re.M)
    scores = re.search(fr'train loss:({NUMBER})\s+val ap:({NUMBER})\s+val auc:({NUMBER})', text)
    times = re.search(r'^=== AVG : ([^:]+): (.+)$', text, re.M)
    if not (io and scores and times):
        return ['—'] * 6 + ['指标缺失']
    timing = dict(zip(times[1].split(', '), times[2].split(', ')))
    if not {'t_tot', 't_prep'} <= timing.keys():
        return ['—'] * 6 + ['指标缺失']
    return [timing['t_tot'], timing['t_prep'], f'{(int(io[1]) + int(io[2])) / 1e9:.3f}',
            *scores.groups(), '完成']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('log_dir', type=Path)
    parser.add_argument('--groups', nargs='+', type=int, choices=range(1, 9), default=range(1, 9))
    args = parser.parse_args()
    print('| 组 | 特征传输 | GPU 缓存 | t_tot (s) | t_prep (s) | H2D (GB) | Train loss | Val AP | Val AUC | 状态 |')
    print('|---|---|---|---:|---:|---:|---:|---:|---:|---|')
    for group in args.groups:
        metrics = read_metrics(args.log_dir / f'group-{group}.log')
        cells = [str(group), METHODS[(group - 1) % 4], '20%' if group >= 5 else '0%', *metrics]
        print('| ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
