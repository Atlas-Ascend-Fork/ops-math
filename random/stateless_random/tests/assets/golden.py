#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""stateless_random kernel golden。

CPU 本地 numpy 复刻 AscendC SIMT 内核（PhiloxSimtKernelDiscontinuous + split-block）的
随机流：counter 起点 = PhiloxAlgParsInit((realOffset + kernelOffset + 3) / 4)，
每元素 counter = (base + loopIdx, linearIndex)，li = linearIndex + loopIdx*T*U + T*iStep，
取值 = results[iStep] % range + from（U=4）或
      (results[2*iStep]<<32|results[2*iStep+1]) % range + from（U=2）。
split-block 分块/级联 offset 与 tiling CalcSplitBlocks/CalcExecutionPoliciesForBlocks 一致。

注：本设计 L0 超大 shape（2^32~2^37 元素）无法在 CPU 上物化输出数组，golden 仅供
可运行尺寸（≤2^31-1 单块，或 ≤64 块承载内）用例做精度比对；超限用例由 tiling 承载
上限拦截，不进入 golden 比对。
"""

import numpy as np

__golden__ = {"kernel": {"stateless_random": "stateless_random_golden"}}

__spec__ = {"stateless_random": "StatelessRandomSpec"}

# def.cpp outputTypes 顺序（dtype 属性 0~8）
_DTYPE_INDEX_TO_NAME = [
    "float32",
    "float16",
    "bfloat16",
    "int32",
    "int64",
    "int16",
    "int8",
    "uint8",
    "bool",
]

# ---- Philox4x32-10 常量 ----
_M4X32_A = np.uint64(0xD2511F53)
_M4X32_B = np.uint64(0xCD9E8D57)
_W32_A = np.uint64(0x9E3779B9)
_W32_B = np.uint64(0xBB67AE85)
_MASK32 = np.uint64(0xFFFFFFFF)

# ---- 与 tiling/kernel 对齐的调度常量 ----
SIMT_THREAD_GROUP_SIZE = 256
MAX_THREADS_PER_AIC = 2048
AIC_CLUSTER_COUNT = 78
MAX_PRNG_COUNTER_INCR = 4
INDEX_32BIT_LIMIT = 2**31 - 1
RAND_INT64_THRESHOLD = 2**28  # 268435456
VEC_4 = 4

_ELEM_SIZE = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "int64": 8,
    "int16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}

_NP_DT = {
    "float32": np.float32,
    "float16": np.float16,
    "bfloat16": np.float32,
    "int32": np.int32,
    "int64": np.int64,
    "int16": np.int16,
    "int8": np.int8,
    "uint8": np.uint8,
    "bool": np.bool_,
}

_BF16 = None


def _bf16_cast(arr):
    """bfloat16 cast：优先 ml_dtypes，缺省以 float32 承载（TTK 会再按输出 dtype 转换）。"""
    global _BF16
    if _BF16 is None:
        try:
            import ml_dtypes

            _BF16 = ml_dtypes.bfloat16
        except Exception:  # noqa: BLE001
            _BF16 = np.float32
    return arr.astype(_BF16)


def _dtype_min_max(out_dtype):
    """与 GetMinAndMaxByDtype 一致的默认取值域。"""
    return {
        "int8": (np.int8(-128), np.int8(127)),
        "uint8": (np.uint8(0), np.uint8(255)),
        "int16": (np.int16(-32768), np.int16(32767)),
        "int32": (np.int32(-(2**31)), np.int32(2**31 - 1)),
        "int64": (np.int64(-(2**63)), np.int64(2**63 - 1)),
        "float32": (-(1 << 24), 1 << 24),
        "float16": (-(1 << 11), 1 << 11),
        "bfloat16": (-(1 << 8), 1 << 8),
        "bool": (0, 1),
    }.get(out_dtype, (0, 0))


def _philox10(k0, k1, c0, c1, c2, c3):
    """Philox4x32-10（与 kernel PhiloxRandomSimt 同式，向量化）。"""
    for _ in range(10):
        p0 = c0 * _M4X32_A
        p1 = c2 * _M4X32_B
        n0 = ((p1 >> np.uint64(32)) & _MASK32) ^ c1 ^ k0
        n1 = p1 & _MASK32
        n2 = ((p0 >> np.uint64(32)) & _MASK32) ^ c3 ^ k1
        n3 = p0 & _MASK32
        c0, c1, c2, c3 = n0, n1, n2, n3
        k0 = (k0 + _W32_A) & _MASK32
        k1 = (k1 + _W32_B) & _MASK32
    return c0, c1, c2, c3


def _philox_words32(seed, counter_lo64, counter_hi64):
    """对一组 128-bit counter 执行 philox，返回 4 个 uint32 分量（结果数组）。"""
    k0 = np.uint64(seed & 0xFFFFFFFF)
    k1 = np.uint64((seed >> 32) & 0xFFFFFFFF)
    w = _philox10(
        k0,
        k1,
        counter_lo64 & _MASK32,
        (counter_lo64 >> np.uint64(32)) & _MASK32,
        counter_hi64 & _MASK32,
        (counter_hi64 >> np.uint64(32)) & _MASK32,
    )
    return [c.astype(np.uint32) for c in w]


def _trunc_div4(n):
    """C++ 截断除法 (n+3)/4（n 可为负，向零截断）。"""
    v = n + 3
    return v // 4 if v >= 0 else -((-v) // 4)


def _split_blocks(n, elem_size):
    """复刻 tiling CalcSplitBlocks（Is32bitIndexable + 对半切分，前半先处理）。
    返回线性有序的 [(lo, hi), ...]（不设 MAX_SPLIT_BLOCKS 上限，超限由 tiling 拦截）。"""
    limit = INDEX_32BIT_LIMIT

    def indexable(size):
        return size <= limit and 1 + (size - 1) * elem_size <= limit

    if indexable(n):
        return [(0, n)]
    blocks = []
    stack = [(0, n)]
    while stack:
        lo, hi = stack.pop()
        size = hi - lo
        if indexable(size):
            blocks.append((lo, hi))
            continue
        mid = lo + size // 2  # copy_size = shape/2（floor），前半先处理
        stack.append((mid, hi))
        stack.append((lo, mid))
    return blocks


def _grid_and_threads(numel):
    """复刻 tiling：grid = min(624, max(1, ceil(n/256)))，totalThreads = grid*256。"""
    grid = (numel + SIMT_THREAD_GROUP_SIZE - 1) // SIMT_THREAD_GROUP_SIZE
    grid = max(grid, 1)
    blocks_per_aic = MAX_THREADS_PER_AIC // SIMT_THREAD_GROUP_SIZE
    grid = min(AIC_CLUSTER_COUNT * blocks_per_aic, grid)
    return grid, grid * SIMT_THREAD_GROUP_SIZE


def _block_counter_offset(numel, unroll):
    """roundsNeeded * MAX_PRNG_COUNTER_INCR。"""
    _, total_threads = _grid_and_threads(numel)
    rounds = (numel + total_threads * unroll - 1) // (total_threads * unroll)
    return rounds * MAX_PRNG_COUNTER_INCR


def _block_offsets(blocks, real_offset, unroll):
    """复刻 CalcExecutionPoliciesForBlocks：外层先按总 numel 预扣，再逐块累加。
    返回与 blocks 等长的 kernelOffset（kernel 侧实际生效 = realOffset + kernelOffset）。"""
    acc = 0
    if len(blocks) > 1:
        acc += _block_counter_offset(blocks[-1][1], unroll)
    offsets = []
    for lo, hi in blocks:
        offsets.append(acc)
        acc += _block_counter_offset(hi - lo, unroll)
    return offsets


def _gen_block(seed, koff, numel, unroll, range_u, from_v, out_dtype):
    """生成单块输出（向量化）。返回按块内局部索引排列的目标 dtype 数组。"""
    grid, total_threads = _grid_and_threads(numel)
    li = np.arange(numel, dtype=np.uint64)
    loop_idx = li // np.uint64(total_threads * unroll)
    i_step = (li // np.uint64(total_threads)) % np.uint64(unroll)
    linear_index = li % np.uint64(total_threads)

    base64 = np.uint64(_trunc_div4(koff) & 0xFFFFFFFFFFFFFFFF)
    counter_lo = base64 + loop_idx
    counter_hi = linear_index

    w0, w1, w2, w3 = _philox_words32(seed, counter_lo, counter_hi)
    words = np.stack([w0, w1, w2, w3], axis=1)  # (numel, 4)
    idx = i_step.astype(np.intp)

    if unroll == 2:
        # RANGE_MODE_INT64：results[2*iStep]<<32 | results[2*iStep+1]
        hi = words[np.arange(numel), (2 * idx).clip(max=3)]
        lo = words[np.arange(numel), (2 * idx + 1).clip(max=3)]
        rand_u64 = (hi.astype(np.uint64) << np.uint64(32)) | lo.astype(np.uint64)
        mapped = (rand_u64 % np.uint64(range_u)).astype(np.int64) + from_v
    else:
        rand_u32 = words[np.arange(numel), idx]
        mapped = (rand_u32 % np.uint32(range_u)).astype(np.int64) + from_v

    if out_dtype == "bool":
        return (mapped != 0).astype(np.bool_)
    if out_dtype == "bfloat16":
        return _bf16_cast(mapped.astype(np.float32))
    return mapped.astype(_NP_DT[out_dtype])


def _compute_stream(seed_v, offset_v, from_v, range_u, unroll, numel, out_dtype):
    """整输出流：split-block 切分 + 级联 offset + 逐块生成。"""
    elem_size = _ELEM_SIZE.get(out_dtype, 4)
    blocks = _split_blocks(numel, elem_size)
    offsets = _block_offsets(blocks, offset_v, unroll)
    out = np.empty(numel, dtype=_NP_DT[out_dtype])
    for (lo, hi), koff in zip(blocks, offsets):
        out[lo:hi] = _gen_block(
            seed_v, offset_v + koff, hi - lo, unroll, range_u, from_v, out_dtype
        )
    return out


def stateless_random_golden(
    shape, seed, offset, from_=None, to=None, dtype=0, **kwargs
):
    """kernel 层 golden。参数与算子输入顺序一致（shape/seed/offset/from/to 按位传入，
    dtype 为算子属性）；输出 shape 由 shape 输入取值决定。"""
    shape_arr = np.asarray(shape).reshape(-1)
    output_shape = [int(s) for s in shape_arr]
    numel = 1
    for s in output_shape:
        numel *= s

    seed_v = int(np.asarray(seed).reshape(-1)[0]) if seed is not None else 0
    offset_v = int(np.asarray(offset).reshape(-1)[0]) if offset is not None else 0

    # 输出 dtype：优先框架元信息，回退到 dtype 属性（def.cpp outputTypes 顺序）
    out_dtype = (kwargs.get("output_dtypes") or [_DTYPE_INDEX_TO_NAME[int(dtype)]])[0]
    out_dtype = str(out_dtype).lower()
    if out_dtype == "float" or out_dtype == "fp32":
        out_dtype = "float32"
    elif out_dtype == "half" or out_dtype == "fp16":
        out_dtype = "float16"

    from_v = int(np.asarray(from_).reshape(-1)[0]) if from_ is not None else None
    to_v = int(np.asarray(to).reshape(-1)[0]) if to is not None else None

    dtype_min, dtype_max = _dtype_min_max(out_dtype)
    u64_from = np.uint64(from_v & 0xFFFFFFFFFFFFFFFF) if from_v is not None else None

    if from_v is None and to_v is None:
        from_v = 0
        range_u = int(np.uint64(dtype_max)) + 1
        unroll = 2 if out_dtype == "int64" else 4
    elif from_v is None:
        from_v = 0
        range_u = to_v
        unroll = 2 if to_v >= RAND_INT64_THRESHOLD else 4
    elif to_v is None:
        range_u = (int(np.uint64(dtype_max)) + 1 - int(u64_from)) & 0xFFFFFFFFFFFFFFFF
        unroll = 2 if range_u >= RAND_INT64_THRESHOLD else 4
    else:
        range_u = (int(np.uint64(to_v)) - int(u64_from)) & 0xFFFFFFFFFFFFFFFF
        unroll = 2 if range_u >= RAND_INT64_THRESHOLD else 4

    if numel == 0:
        return [np.empty(output_shape, dtype=_NP_DT[out_dtype])]

    out = _compute_stream(seed_v, offset_v, from_v, range_u, unroll, numel, out_dtype)
    return [out.reshape(output_shape)]


# dtype 属性为 ge::DataType 枚举值
_GE_TO_TORCH_DTYPE = {
    0: "float32",
    1: "float16",
    2: "int8",
    3: "int32",
    4: "uint8",
    6: "int16",
    9: "int64",
    12: "bool",
    27: "bfloat16",
}

# 与 _dtype_min_max 的默认取值域一致（from/to 缺省时的上界）
_DTYPE_DEFAULT_MAX = {
    "int8": 127,
    "uint8": 255,
    "int16": 32767,
    "int32": 2**31 - 1,
    "int64": 2**63 - 1,
    "float32": 1 << 24,
    "float16": 1 << 11,
    "bfloat16": 1 << 8,
    "bool": 1,
}


class _TorchStatelessRandom:
    """torch 侧没有原生 stateless_random，用 torch.randint 组合实现作为 third_party。

    远端按参数名绑定：shape/seed/offset 输入张量传给 __call__，dtype 属性传给
    __init__；`from`/`to` 是 Python 关键字，经 **kwargs（kwargs["from"]）送达。
    """

    def __init__(self, *, dtype=0, **kwargs):
        self.dtype = int(dtype)

    def __call__(self, shape, seed, offset, **kwargs):
        import torch

        def _scalar(t):
            if t is None:
                return None
            if isinstance(t, torch.Tensor):
                return int(t.detach().reshape(-1)[0].item())
            return int(np.asarray(t).reshape(-1)[0])

        out_name = _GE_TO_TORCH_DTYPE.get(self.dtype, "float32")
        default_max = _DTYPE_DEFAULT_MAX.get(out_name, 100)
        lo = _scalar(kwargs.get("from"))
        hi = _scalar(kwargs.get("to"))
        if lo is None and hi is None:
            lo, hi = 0, default_max + 1
        elif lo is None:
            lo = 0
        elif hi is None:
            hi = default_max + 1
        hi = min(hi, 2**63 - 1)

        size = [int(v) for v in torch.as_tensor(shape).reshape(-1).tolist()]
        dev = shape.device if isinstance(shape, torch.Tensor) else None
        gen_dtype = torch.int32 if (-(2**31) <= lo and hi <= 2**31 - 1) else torch.int64
        out = torch.randint(lo, hi, size, device=dev, dtype=gen_dtype)
        return [out.to(getattr(torch, out_name))]


class StatelessRandomSpec:
    golden = stateless_random_golden

    third_party = {
        "torch": _TorchStatelessRandom,
    }


if __name__ == "__main__":
    # 冒烟自检：小 shape 示例
    res = stateless_random_golden(
        np.array([16], dtype=np.int64),
        np.array([1], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([100], dtype=np.int64),
        0,
    )
    print(
        "smoke out dtype:",
        res[0].dtype,
        "shape:",
        res[0].shape,
        "unique:",
        np.unique(res[0])[:8],
    )
