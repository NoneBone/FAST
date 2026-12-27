"""Experimental fused CUDA attention for TGAT's CSR-ordered temporal edges."""

from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load

    return load(
        name='fused_tgat_attention_cuda',
        sources=[str(Path(__file__).with_suffix('.cu'))],
        extra_cuda_cflags=['-O3', '-std=c++17'],
        verbose=True,
    )


def preload_fused_tgat_attention():
    """Load or compile the CUDA extension before entering the batch loop."""
    _extension()


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, indptr, dropout):
        output, stats = _extension().forward(q, k, v, indptr, dropout)
        ctx.save_for_backward(q, k, v, indptr, dropout, output, stats)
        return output

    @staticmethod
    def symbolic(graph, q, k, v, indptr, dropout):
        return graph.op(
            'org.tgnn.fastagg::FusedTGATAttention', q, k, v, indptr, dropout
        ).setType(q.type())

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        q, k, v, indptr, dropout, output, stats = ctx.saved_tensors
        grads = _extension().backward(
            q, k, v, indptr, dropout, grad_output.contiguous(), output, stats
        )
        return *grads, None, None


def fused_tgat_attention(q, k, v, indptr, dropout=0.0):
    """Aggregate FP32 edge K/V into node rows with Q, using trusted sampler CSR.

    indptr is contiguous CUDA int32, starts at zero, is nondecreasing, and
    ends at the number of K/V edges. Heads must have between 1 and 64 features.
    K/V heads are packed within each edge, with an optional stride between edges.
    The dropout probability applies to normalized attention in training.
    """
    if not 0.0 <= dropout <= 1.0:
        raise ValueError('dropout must be in [0, 1]')
    dropout_scale = (
        F.dropout(k.new_ones(k.shape[:2]), p=dropout, training=True)
        if dropout else k.new_empty(0)
    )
    return _Attention.apply(q, k, v, indptr, dropout_scale)
