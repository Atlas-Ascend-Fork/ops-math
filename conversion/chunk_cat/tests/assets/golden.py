#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""chunk_cat golden：Kernel / GEIR / ACLNN / Torch 多通路参考实现。

公式（aclnnChunkCat）：
  每个非空 DYNAMIC tensor list 输入沿 dim0 切成 num_chunks 块，
  每块首维 = ceil(dim0/num_chunks)，不能整除时块内末尾补 0；
  第 c 块展平后与其它输入的同序号块按列表顺序拼接 -> y[c]；
  输出恒为 2 维 [num_chunks, sum(cols)]，dtype 可与输入不同。
"""

__spec__ = {
    "chunk_cat": "ChunkCatKernelSpec",
    "aclnnChunkCat": "AclnnChunkCatSpec",
    "torch._chunk_cat": "TorchChunkCatSpec",
}

import numpy as np

_TOLERANCE = {
    "float16": {"standard": "binary_equal"},
    "bfloat16": {"standard": "binary_equal"},
    "float32": {"standard": "binary_equal"},
}


def _to_torch(t):
    import torch

    if torch.is_tensor(t):
        return t
    a = np.asarray(t)
    if "bfloat16" in str(a.dtype):
        import ml_dtypes  # noqa: F401

        return (
            torch.from_numpy(np.ascontiguousarray(a).view(np.int16))
            .view(torch.bfloat16)
            .reshape(a.shape)
        )
    return torch.from_numpy(np.ascontiguousarray(a))


def _to_numpy(t):
    import torch

    if not torch.is_tensor(t):
        return np.asarray(t)
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        import ml_dtypes

        return t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.numpy()


def _torch_dtype(name):
    import torch

    n = str(name).replace("torch.", "")
    alias = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
    n = alias.get(n, n)
    if n == "bfloat16":
        return torch.bfloat16
    return getattr(torch, n)


def _chunk_cat_torch(tensors, dim, num_chunks, out_dtype=None):
    import torch

    if int(dim) != 0:
        raise ValueError(f"chunk_cat golden: only dim=0 supported, got {dim}")
    if int(num_chunks) <= 0:
        raise ValueError(f"chunk_cat golden: num_chunks must be > 0, got {num_chunks}")
    xs = [_to_torch(t) for t in tensors]
    blocks = [[] for _ in range(num_chunks)]
    for t in xs:
        if t.numel() == 0 or t.ndim == 0:
            continue
        rows = int(t.shape[0])
        chunk_rows = (rows + num_chunks - 1) // num_chunks
        for c in range(num_chunks):
            lo = c * chunk_rows
            hi = min(lo + chunk_rows, rows)
            if lo >= rows:
                block = t.new_zeros((chunk_rows,) + tuple(t.shape[1:]))
            else:
                block = t[lo:hi]
                if hi - lo < chunk_rows:
                    pad = t.new_zeros((chunk_rows - (hi - lo),) + tuple(t.shape[1:]))
                    block = torch.cat([block, pad], dim=0)
            blocks[c].append(block.reshape(-1))
    dtype = out_dtype
    if dtype is None:
        dtype = xs[0].dtype if xs else torch.float32
    cols = sum(b.shape[0] for b in blocks[0]) if blocks[0] else 0
    y = torch.zeros((num_chunks, cols), dtype=dtype)
    for c in range(num_chunks):
        if blocks[c]:
            y[c, :] = torch.cat(blocks[c]).to(dtype)
    return y


def _chunk_cat_third_party_call(xs, kwargs, out=None):
    import torch

    dim = int(kwargs.get("dim", 0) or 0)
    num_chunks = int(kwargs.get("numChunks", kwargs.get("num_chunks", 1)) or 1)
    tensors = [_to_torch(t) for t in xs]
    res = torch._chunk_cat(tensors, dim, num_chunks)
    output_dtypes = kwargs.get("output_dtypes")
    if output_dtypes:
        first = output_dtypes[0]
        if isinstance(first, (tuple, list)):
            first = first[0]
        res = res.to(_torch_dtype(first))
    if torch.is_tensor(out):
        res = res.to(out.dtype)
    return [res]


def _chunk_kernel_third_party(x, **kwargs):
    xs = list(x) if isinstance(x, (list, tuple)) else [x]
    return _chunk_cat_third_party_call(xs, kwargs)


def _chunk_aclnn_third_party(tensors, dim=0, numChunks=1, out=None, **kwargs):
    xs = list(tensors) if isinstance(tensors, (list, tuple)) else [tensors]
    fwd = dict(kwargs, dim=dim, numChunks=numChunks)
    return _chunk_cat_third_party_call(xs, fwd, out)


class ChunkCatKernelSpec:
    """Kernel / GEIR golden：numpy 输入列表 -> numpy 输出。"""

    @staticmethod
    def golden(x, *args, **kwargs):
        xs = list(x) if isinstance(x, (list, tuple)) else [x]
        dim = int(kwargs.get("dim", 0) or 0)
        num_chunks = int(kwargs.get("numChunks", kwargs.get("num_chunks", 1)) or 1)
        output_dtypes = kwargs.get("output_dtypes")
        out_dtype = None
        if output_dtypes:
            first = output_dtypes[0]
            if isinstance(first, (tuple, list)):
                first = first[0]
            out_dtype = _torch_dtype(first)
        y = _chunk_cat_torch([_to_torch(x) for x in xs], dim, num_chunks, out_dtype)
        return [_to_numpy(y)]

    third_party = {"torch": _chunk_kernel_third_party}
    tolerance = _TOLERANCE


class AclnnChunkCatSpec:
    """aclnnChunkCat golden：CPU torch tensor list 输入。"""

    @staticmethod
    def golden(tensors, dim=0, numChunks=1, out=None, **kwargs):
        import torch

        num_chunks = int(kwargs.get("num_chunks", numChunks))
        xs = list(tensors) if isinstance(tensors, (list, tuple)) else [tensors]
        out_dtype = out.dtype if torch.is_tensor(out) else None
        y = _chunk_cat_torch(xs, int(dim), num_chunks, out_dtype)
        if torch.is_tensor(out):
            return [y.to(out.dtype)]
        return [y]

    third_party = {"torch": _chunk_aclnn_third_party}
    tolerance = _TOLERANCE


class TorchChunkCatSpec:
    """torch._chunk_cat E2E golden。"""

    @staticmethod
    def golden(tensors, dim=0, num_chunks=1, **kwargs):
        xs = list(tensors) if isinstance(tensors, (list, tuple)) else [tensors]
        y = _chunk_cat_torch(xs, int(dim), int(num_chunks))
        return [y]

    third_party = {"torch": "torch._chunk_cat"}
    tolerance = _TOLERANCE
