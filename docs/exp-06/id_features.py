"""Materialize feature tables for the ID feature experiments."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fast_util.id_features import DEFAULT_BITS, generate_features


def feature_tables(node_count, edge_count, node_width, edge_width, *, mode, seed=42,
                   bits=DEFAULT_BITS):
    """Materialize host feature tables for training and matched transfer tests."""
    if mode == "uniform":
        rng = torch.Generator(device="cpu").manual_seed(seed)
        return tuple(
            torch.rand((count, width), generator=rng).mul_(2).sub_(1)
            for count, width in ((node_count, node_width), (edge_count, edge_width))
        )
    if mode != "id":
        raise ValueError("mode must be 'uniform' or 'id'")
    return tuple(
        generate_features(torch.arange(count, dtype=torch.int32, device="cuda"), width,
                          kind=kind, seed=seed, bits=bits).cpu()
        for kind, count, width in (("node", node_count, node_width), ("edge", edge_count, edge_width))
    )
