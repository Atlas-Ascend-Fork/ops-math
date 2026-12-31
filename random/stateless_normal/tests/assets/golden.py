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
"""StatelessNormal 数值 golden（kernel 模式 TTK TestSpec / --plugin）。

移植自 tbetoolkits 参考实现（与 StatelessNormal V4 kernel, arch35 逐 bit 对齐）：
  tbetoolkits/user_defined_modules/op/golden_funcs/stateless_normal.py
  公式：y = BoxMuller(Philox4x32-10(seed, offset)) * stdev + mean

核心算法（与参考实现逐 bit 一致）：
  - SIMT 线程映射：li = loop*(totalThreads*4) + i_step*totalThreads + linear，
    Philox 计数器低 64 位 = ceil(offset/4) + loop，高 64 位 = linear
  - Box-Muller：i_step 0/1 取 (r0, r1)，2/3 取 (r2, r3)；偶数 i_step 取 sin，奇数取 cos

在参考实现基础上保留大 shape（>2^31 元素 / 偏移字节数超 32 位）时 kernel 的
SplitBlocks / exec-policy 分块建模（照抄 random_tiling_arch35.cpp）；单块路径
（≤2^31 元素，含全部常规用例）与参考实现完全一致。

用法（kernel 模式）：
  python3 -m ttk kernel -i <cases.csv> --plugin stateless_normal_golden.py -l <HBM_GB> --plat <SoC>

注意：
- 随机算子 golden 计算量大：会物化 output_size 的数组（及等量级临时数组），
  2^30 以上请确保主机内存充足。
- 浮点超越函数（log/sin/cos/sqrt）用 numpy float32 计算，与设备实现存在 ULP 级差异，
  用 mix_tolerance 验收即可；与参考实现（同为 numpy 计算）本身逐 bit 一致。
- bfloat16 输出经 ml_dtypes 表示（缺失时回落 tensorflow）。
"""

import numpy as np

__spec__ = {"stateless_normal": "StatelessNormalSpec"}

# ---------------- 常量（照抄参考 golden / kernel tiling） ----------------
PHILOX_W32_0 = 0x9E3779B9
PHILOX_W32_1 = 0xBB67AE85
PHILOX_M4X32_0 = 0xD2511F53
PHILOX_M4X32_1 = 0xCD9E8D57

RAND_2POW32_INV = np.float32(2.3283064e-10)
RAND_2POW32_INV_HALF = np.float32(RAND_2POW32_INV / np.float32(2.0))
TWO_PI = np.float32(np.float32(2.0) * np.float32(3.14159265358979323846))

SIMT_THREAD_GROUP_SIZE = 256
MAX_THREADS_PER_AIC = 2048
AIC_CLUSTER_COUNT = 78
UNROLL = 4
U64_MASK = np.uint64(0xFFFFFFFF)

# SplitBlocks（大 shape 分块，照抄 random_tiling_arch35.cpp）
INDEX_32BIT_LIMIT = 2147483647
MAX_SPLIT_BLOCKS = 64
MAX_PRNG_COUNTER_INCR = 4


def _ceil_div(a, b):
    return (a + b - 1) // b


def _offset_div4(off):
    return (
        ((int(off) & 0xFFFFFFFFFFFFFFFF) + UNROLL - 1) & 0xFFFFFFFFFFFFFFFF
    ) // UNROLL


def _bfloat16_dtype():
    try:
        from ml_dtypes import bfloat16
    except ImportError:
        import tensorflow as tf

        return tf.bfloat16.as_numpy_dtype
    return np.dtype(bfloat16)


# ---------------- Philox + Box-Muller（照抄参考 golden） ----------------
def _philox4x32_10_batch(c0, c1, c2, c3, key0, key1):
    c0 = c0.copy()
    c1 = c1.copy()
    c2 = c2.copy()
    c3 = c3.copy()
    k0 = int(key0)
    k1 = int(key1)

    for _ in range(9):
        prod0 = c0.astype(np.uint64) * np.uint64(PHILOX_M4X32_0)
        hi0 = (prod0 >> np.uint64(32)) & U64_MASK
        lo0 = prod0 & U64_MASK

        prod1 = c2.astype(np.uint64) * np.uint64(PHILOX_M4X32_1)
        hi1 = (prod1 >> np.uint64(32)) & U64_MASK
        lo1 = prod1 & U64_MASK

        new_c0 = (hi1 ^ c1.astype(np.uint64) ^ np.uint64(k0)) & U64_MASK
        new_c1 = lo1
        new_c2 = (hi0 ^ c3.astype(np.uint64) ^ np.uint64(k1)) & U64_MASK
        new_c3 = lo0

        c0 = new_c0.astype(np.uint32)
        c1 = new_c1.astype(np.uint32)
        c2 = new_c2.astype(np.uint32)
        c3 = new_c3.astype(np.uint32)

        k0 = (k0 + PHILOX_W32_0) & 0xFFFFFFFF
        k1 = (k1 + PHILOX_W32_1) & 0xFFFFFFFF

    prod0 = c0.astype(np.uint64) * np.uint64(PHILOX_M4X32_0)
    hi0 = (prod0 >> np.uint64(32)) & U64_MASK
    lo0 = prod0 & U64_MASK

    prod1 = c2.astype(np.uint64) * np.uint64(PHILOX_M4X32_1)
    hi1 = (prod1 >> np.uint64(32)) & U64_MASK
    lo1 = prod1 & U64_MASK

    r0 = ((hi1 ^ c1.astype(np.uint64) ^ np.uint64(k0)) & U64_MASK).astype(np.uint32)
    r1 = lo1.astype(np.uint32)
    r2 = ((hi0 ^ c3.astype(np.uint64) ^ np.uint64(k1)) & U64_MASK).astype(np.uint32)
    r3 = lo0.astype(np.uint32)

    return r0, r1, r2, r3


def _box_muller_batch(u1_uint, u2_uint, i_step):
    u1 = (u1_uint.astype(np.float32) * RAND_2POW32_INV + RAND_2POW32_INV_HALF).astype(
        np.float32
    )
    u2 = (u2_uint.astype(np.float32) * RAND_2POW32_INV + RAND_2POW32_INV_HALF).astype(
        np.float32
    )

    v = (TWO_PI * u2).astype(np.float32)
    log_u1 = np.log(u1).astype(np.float32)
    r_val = np.sqrt((np.float32(-2.0) * log_u1).astype(np.float32)).astype(np.float32)
    z0 = (r_val * np.sin(v).astype(np.float32)).astype(np.float32)
    z1 = (r_val * np.cos(v).astype(np.float32)).astype(np.float32)

    even_mask = i_step % 2 == 0
    z = np.where(even_mask, z0, z1).astype(np.float32)
    return z


# ---------------- SplitBlocks / exec-policy（大 shape，照抄 random_tiling_arch35.cpp） ----------------
class _SliceState:
    __slots__ = ("shape", "strides", "ndim", "numel", "elementSize", "gmOffset")

    def __init__(self):
        self.shape = [0] * 8
        self.strides = [0] * 8
        self.ndim = 0
        self.numel = 0
        self.elementSize = 0
        self.gmOffset = 0

    def max_offset_bytes(self):
        m = 1
        for d in range(self.ndim):
            m += (self.shape[d] - 1) * self.strides[d] * self.elementSize
        return m

    def indexable(self):
        return (
            self.numel <= INDEX_32BIT_LIMIT
            and self.max_offset_bytes() <= INDEX_32BIT_LIMIT
        )

    def dim_to_split(self):
        max_extent, dim = -1, -1
        for d in range(self.ndim - 1, -1, -1):
            if self.shape[d] == 0:
                continue
            extent = (self.shape[d] - 1) * abs(self.strides[d]) * self.elementSize
            if extent > max_extent:
                max_extent, dim = extent, d
        return dim

    def reduce_dim_extent(self, dim, start, size):
        self.gmOffset += start * self.strides[dim]
        self.shape[dim] = size
        self.numel = 1
        for d in range(self.ndim):
            self.numel *= self.shape[d]

    def partition_dim(self, dim):
        other = _SliceState()
        copy_size = self.shape[dim] // 2
        this_size = self.shape[dim] - copy_size
        for d in range(self.ndim):
            other.shape[d] = self.shape[d]
            other.strides[d] = self.strides[d]
        other.ndim = self.ndim
        other.elementSize = self.elementSize
        other.gmOffset = self.gmOffset
        other.reduce_dim_extent(dim, 0, copy_size)
        self.reduce_dim_extent(dim, copy_size, this_size)
        return other


def _init_state(shape_dims, output_size, element_size):
    s = _SliceState()
    s.numel = output_size
    s.gmOffset = 0
    s.elementSize = element_size
    raw_shape = [0] * 8
    raw_strides = [0] * 8
    raw_ndim = len(shape_dims)
    for d in range(min(raw_ndim, 8)):
        raw_shape[d] = shape_dims[d]
    if raw_ndim > 0:
        raw_strides[raw_ndim - 1] = 1
        for d in range(raw_ndim - 2, -1, -1):
            raw_strides[d] = raw_shape[d + 1] * raw_strides[d + 1]
    cshape, cstride, cn = [0] * 8, [0] * 8, 0
    for d in range(raw_ndim):
        if raw_shape[d] == 1:
            continue
        cshape[cn], cstride[cn] = raw_shape[d], raw_strides[d]
        cn += 1
    if cn == 0:
        cshape[0], cstride[0], cn = 1, 1, 1
    d = cn - 1
    while d > 0:
        if cshape[d] * cstride[d] == cstride[d - 1]:
            cshape[d - 1] *= cshape[d]
            cstride[d - 1] = cstride[d]
            for k in range(d, cn - 1):
                cshape[k], cstride[k] = cshape[k + 1], cstride[k + 1]
            cn -= 1
        else:
            d -= 1
    s.ndim = cn
    for d in range(cn):
        s.shape[d], s.strides[d] = cshape[d], cstride[d]
    return s


def _calc_split_blocks(state):
    state.gmOffset = 0
    blocks = []
    if state.indexable():
        blocks.append((state.numel, 0))
        return blocks
    stack = [state]
    while stack and len(blocks) < MAX_SPLIT_BLOCKS:
        cur = stack.pop()
        if cur.indexable():
            blocks.append((cur.numel, cur.gmOffset))
        else:
            dim = cur.dim_to_split()
            other = cur.partition_dim(dim)
            if MAX_SPLIT_BLOCKS - len(stack) < 2:
                return None
            stack.append(cur)
            stack.append(other)  # 后入先出：与 C++ 一致，先处理 other(低地址半区)
    return None if stack else blocks


def _calc_exec_policies(blocks, output_size):
    out, accumulated = [], 0  # tiling offset = 0 (getSeedAndOffset 返回 0)
    cap = AIC_CLUSTER_COUNT * (MAX_THREADS_PER_AIC // SIMT_THREAD_GROUP_SIZE)
    if len(blocks) > 1:
        grid = max(_ceil_div(output_size, SIMT_THREAD_GROUP_SIZE), 1)
        grid = min(grid, cap)
        tt = grid * SIMT_THREAD_GROUP_SIZE
        rounds = _ceil_div(output_size, tt * UNROLL)
        accumulated += rounds * MAX_PRNG_COUNTER_INCR
    for numel, gm in blocks:
        grid = max(_ceil_div(numel, SIMT_THREAD_GROUP_SIZE), 1)
        grid = min(grid, cap)
        tt = grid * SIMT_THREAD_GROUP_SIZE
        rounds = _ceil_div(numel, tt * UNROLL)
        out.append(
            {
                "numel": numel,
                "gmOffset": gm,
                "kernelOffset": accumulated,
                "totalThreads": tt,
            }
        )
        accumulated += rounds * MAX_PRNG_COUNTER_INCR
    return out


# ---------------- 逐 block 生成（线程映射照抄参考 golden 主流程） ----------------
def _gen_block(numel, total_threads, counter_base, key0, key1, mean_val, stdev_val):
    li = np.arange(numel, dtype=np.int64)
    loop_idx = li // (total_threads * UNROLL)
    remaining = li % (total_threads * UNROLL)
    i_step = remaining // total_threads
    linear_index = remaining % total_threads

    counter_lo64 = np.uint64(counter_base) + loop_idx.astype(np.uint64)
    counter_hi64 = linear_index.astype(np.uint64)

    c0 = (counter_lo64 & U64_MASK).astype(np.uint32)
    c1 = ((counter_lo64 >> np.uint64(32)) & U64_MASK).astype(np.uint32)
    c2 = (counter_hi64 & U64_MASK).astype(np.uint32)
    c3 = ((counter_hi64 >> np.uint64(32)) & U64_MASK).astype(np.uint32)

    r0, r1, r2, r3 = _philox4x32_10_batch(c0, c1, c2, c3, key0, key1)

    pair_base = (i_step // 2) * 2
    pb0_mask = pair_base == 0

    u1_uint = np.where(pb0_mask, r0, r2).astype(np.uint32)
    u2_uint = np.where(pb0_mask, r1, r3).astype(np.uint32)

    z = _box_muller_batch(u1_uint, u2_uint, i_step)
    return (z * stdev_val + mean_val).astype(np.float32)


def _compute(
    out_shape, seed_val, offset_val, mean_val, stdev_val, out_type, stream_dtype=None
):
    total_ele = 1
    for dim in out_shape:
        total_ele *= int(dim)
    if total_ele == 0:
        return np.zeros(out_shape, dtype=out_type)

    seed_u64 = seed_val & 0xFFFFFFFFFFFFFFFF
    key0 = seed_u64 & 0xFFFFFFFF
    key1 = (seed_u64 >> 32) & 0xFFFFFFFF

    elem_size = np.dtype(
        stream_dtype if stream_dtype is not None else out_type
    ).itemsize
    state = _init_state(out_shape, total_ele, elem_size)
    blocks = _calc_split_blocks(state)
    if blocks is None:
        raise RuntimeError("split blocks exceed limit / not feasible")
    policies = _calc_exec_policies(blocks, total_ele)

    result = np.empty(total_ele, dtype=np.float32)
    for pol in policies:
        base = _offset_div4(offset_val + int(pol["kernelOffset"]))
        seg = _gen_block(
            pol["numel"], pol["totalThreads"], base, key0, key1, mean_val, stdev_val
        )
        gm = pol["gmOffset"]
        result[gm : gm + pol["numel"]] = seg
    return result.reshape(out_shape).astype(out_type)


def _resolve_out_type(output_dtypes):
    out_type_str = str(output_dtypes[0]).lower() if output_dtypes else "float32"
    if out_type_str == "bfloat16":
        return _bfloat16_dtype()
    if out_type_str == "float16":
        return np.float16
    return np.float32


def _resolve_stream_dtype(dtype_attr, fallback):
    """RNG 流分块建模必须按算子真实输出 dtype（dtype 属性 GE 枚举）。

    Promote（mix_tolerance/cross_check）会把 output_dtypes 抬档（fp16→fp32），
    若用它推导 elem_size，2^30 fp16 这类临界 shape 会误判 indexable 走错分块路径，
    与 kernel 的真实 RNG 流错位；dtype 属性不受 Promote 影响，是唯一可靠来源。
    """
    if dtype_attr is None:
        return fallback
    attr = int(dtype_attr)
    mapping = {0: np.float32, 1: np.float16}
    if attr in mapping:
        return mapping[attr]
    if attr == 27:
        return _bfloat16_dtype()
    return fallback


class _TorchStatelessNormal:
    """torch 侧没有原生 stateless_normal，用 torch.normal 组合实现作为 third_party。

    Spec 类形式的 third_party 由远端按 `__init__`/`__call__` 绑定 Parameter Name：
    `shape`/`seed`/`offset`/`mean`/`stdev` 五个输入张量 + `dtype` 属性（C 头文件参数序）。
    """

    def __init__(self, *, dtype=0, **kwargs):
        self.dtype = int(dtype)

    def __call__(self, shape, seed, offset, mean, stdev, **kwargs):
        import torch

        def _scalar(t):
            if isinstance(t, torch.Tensor):
                return float(t.detach().reshape(-1)[0].item())
            return float(np.asarray(t).reshape(-1)[0])

        def _device(t):
            return t.device if isinstance(t, torch.Tensor) else None

        size = [int(v) for v in torch.as_tensor(shape).reshape(-1).tolist()]
        m = _scalar(mean)
        s = _scalar(stdev)
        out = torch.normal(m, s, size, device=_device(mean))
        if isinstance(mean, torch.Tensor):
            out = out.to(mean.dtype)
        return [out]


class StatelessNormalSpec:
    def golden(shape, seed, offset, mean, stdev, **kwargs):
        out_shape = [int(x) for x in np.asarray(shape).reshape(-1)]
        seed_val = int(np.asarray(seed).reshape(-1)[0])
        offset_val = int(np.asarray(offset).reshape(-1)[0])
        mean_val = np.float32(float(np.asarray(mean).reshape(-1)[0]))
        stdev_val = np.float32(float(np.asarray(stdev).reshape(-1)[0]))
        out_type = _resolve_out_type(kwargs.get("output_dtypes"))
        stream_dtype = _resolve_stream_dtype(kwargs.get("dtype"), out_type)
        y = _compute(
            out_shape, seed_val, offset_val, mean_val, stdev_val, out_type, stream_dtype
        )
        return [y]

    tolerance = {
        "float32": {"standard": "mix_tolerance"},
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
    }
    third_party = {
        "torch": _TorchStatelessNormal,
    }
