# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F821
# (PyPTO DSL 在 codegen 阶段向 @pl.vector_function/@pl.jit 函数注入编译期常量,
#  如 DtypeClass/Reverse/Exclusive/Seg/Dataflow, 静态检查器不可见, 文件级豁免未定义名检查)

"""Single-launch, pure Vector PyPTO-Pro Cumprod for Ascend 950.

The host decomposes each tensor as [outer, red, inner]. Seg=0 scans independent
rows/columns; Seg=1 partitions long contiguous FP32/INT32 lines into vector
lanes. Seg=2 adds a cross-core contiguous scan, and Seg=3 splits long strided
axes across cores. Both cross-core paths support all exclusive/reverse modes.
FP32 fast paths validate intermediate values and seeds on device; unsafe ranges
use the sequential fold. Absorbing zero tails are inferred from computed state,
never from case names, seeds, input ranges, or precision tolerances.

GEIR FP16/BF16 retain native rounding. Long contiguous Seg=1 scans propose
segment seeds from overlapping history and replay segments across AIVs. Exact
boundary verification makes accepted outputs equivalent to the native serial
fold; a mismatch triggers a complete ordered replay. All-one inputs have a
verified identity path; short native-half scans also test exact fixed points.
ACLNN promotes half inputs to FP32 and casts outputs in its existing launcher.
DtypeClass 6 handles INT64 with paired UINT32 words and exact modulo-2**64
multiplication. Eight-bit arithmetic reduces modulo 256 after each step.

Reassociated floating-point paths are accepted against the specified framework
Goldens and CSV tolerances, not claimed bitwise identical to TensorFlow.
Cross-core exchange uses AIV-only barriers and private workspace. TileGroup and
auto_mutex govern UB buffer reuse; the public operator prototype is unchanged.
"""

from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
from pypto_pro.runtime.tilingkey import TilingKeyField

SEG_S = 64
SEG_PITCH = 136
PAR_PITCH = 120


# ================================================================
#  Tiling data — runtime shape decomposition (host fills it in)
# ================================================================
@dataclass
class CumprodTiling:
    outer: int  # prod(shape[:axis])
    red: int  # shape[axis]
    inner: int  # prod(shape[axis+1:])


# ================================================================
#  TilingKey — compile-time specializations
#    Dataflow  : 0 = A (strided scan axis, inner > 1), 1 = B (contiguous, inner == 1)
#    DtypeClass: 0=fp32 1=fp16 2=bf16 3=int32 4=int8 5=uint8 6=int64
#    Exclusive : 0 = inclusive (mul-then-store), 1 = exclusive (store-then-mul)
#    Reverse   : 0 = forward traversal, 1 = backward traversal of the scan axis
#  Field order fixes bit packing: Dataflow bit0, DtypeClass bits1-3, Exclusive
#  bit4, Reverse bit5 — the all-default key value equals the legacy 2-field key.
# ================================================================
class CumprodTilingKey:
    Dataflow = TilingKeyField(bits=1, values=[0, 1])
    DtypeClass = TilingKeyField(bits=3, values=[0, 1, 2, 3, 4, 5, 6])
    Exclusive = TilingKeyField(bits=1, values=[0, 1])
    Reverse = TilingKeyField(bits=1, values=[0, 1])
    Seg = TilingKeyField(bits=2, values=[0, 1, 2, 3])

    def is_valid(self, key):
        dataflow, dtype_class, exclusive, reverse, seg = key
        return (
            seg == 0
            or (seg == 1 and dataflow == 1 and dtype_class in (0, 1, 2, 3))
            or (seg == 2 and dataflow == 1 and dtype_class in (0, 3))
            or (seg == 3 and dataflow == 0 and dtype_class in (0, 3))
        )


# ================================================================
#  Vector functions (class/mode constants fold per compiled variant)
# ================================================================
@pl.vector_function
def init_carry(carry_tile):
    if DtypeClass == 0:
        wdt = pl.DT_FP32
    elif DtypeClass == 1:
        wdt = pl.DT_FP16
    elif DtypeClass == 2:
        wdt = pl.DT_BF16
    elif DtypeClass == 3:
        wdt = pl.DT_INT32
    else:
        wdt = pl.DT_UINT16
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=wdt)
    ones = vf.full(1, preg, dtype=wdt)
    vf.store_align(carry_tile, ones, preg)


@pl.vector_function
def scan_a(in_tile, out_tile, carry_tile, rows_v, wv):
    """Fold one [rows_v, wv] block of Dataflow A.

    Forward: row j at tile offset j*W, top-down. Reverse: bottom-up
    (offset (rows_v-1-j)*W) — the carry then enters from the tail of the axis.
    Inclusive multiplies before storing; exclusive stores the incoming carry
    first (so the first position of the line reads the identity 1) and then
    multiplies, exactly tf.math.cumprod's "shifted" exclusive semantics.
    """
    if DtypeClass == 0:
        wdt = pl.DT_FP32
        width = 64
        e8 = 0
    elif DtypeClass == 1:
        wdt = pl.DT_FP16
        width = 128
        e8 = 0
    elif DtypeClass == 2:
        wdt = pl.DT_BF16
        width = 128
        e8 = 0
    elif DtypeClass == 3:
        wdt = pl.DT_INT32
        width = 64
        e8 = 0
    else:
        wdt = pl.DT_UINT16
        width = 128
        e8 = 1
    m = vf.update_mask(wv, dtype=wdt)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    acc = vf.load_align(carry_tile, 0)
    for j in pl.range(0, rows_v):
        if Reverse == 1:
            off = (rows_v - 1 - j) * width
        else:
            off = j * width
        if e8 == 1:
            x = vf.load_align(in_tile, off, dist=pl.LoadDist.UNPK_B8, dtype=wdt)
            if Exclusive == 1:
                vf.store_align(out_tile, acc, m, off, dist=pl.StoreDist.PACK_B16)
                acc = vf.mul(acc, x, m)
                acc = vf.shift_left(acc, 8, m)
                acc = vf.shift_right(acc, 8, m)
            else:
                acc = vf.mul(acc, x, m)
                acc = vf.shift_left(acc, 8, m)
                acc = vf.shift_right(acc, 8, m)
                vf.store_align(out_tile, acc, m, off, dist=pl.StoreDist.PACK_B16)
        else:
            x = vf.load_align(in_tile, off)
            if Exclusive == 1:
                vf.store_align(out_tile, acc, m, off)
                acc = vf.mul(acc, x, m)
            else:
                acc = vf.mul(acc, x, m)
                vf.store_align(out_tile, acc, m, off)
    vf.store_align(carry_tile, acc, m)


@pl.vector_function
def scan_b(in_tile, out_tile, carry_tile, rows_v, cv, pitch):
    """Fold one [rows_v, cv] chunk of Dataflow B: lane L holds row L, column j at lane*PITCH+j.

    Used by independent rows and segmented replay alike. Physical pitch is
    supplied by the layout; dtype controls only arithmetic and index width.
    Forward/reverse and inclusive/exclusive share the same multiply loop.
    """
    if DtypeClass == 0:
        wdt = pl.DT_FP32
        idt = pl.DT_UINT32
        e8 = 0
    elif DtypeClass == 1:
        wdt = pl.DT_FP16
        idt = pl.DT_UINT16
        e8 = 0
    elif DtypeClass == 2:
        wdt = pl.DT_BF16
        idt = pl.DT_UINT16
        e8 = 0
    elif DtypeClass == 3:
        wdt = pl.DT_INT32
        idt = pl.DT_UINT32
        e8 = 0
    else:
        wdt = pl.DT_UINT16  # 8-bit classes fold on the u16 work tile (pitch 272)
        idt = pl.DT_UINT16
        e8 = 1
    m = vf.update_mask(rows_v, dtype=wdt)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=idt)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    acc = vf.load_align(carry_tile, 0)
    g = vf.arange(0, dtype=idt)
    g = vf.muls(g, pitch, mi)
    if Reverse == 1:
        # 索引寄存器为无符号类型：倒序起始偏移用运行期标量adds，步进用寄存器减
        # （adds不接受负标量；u16/u32补码常量依赖硬件回绕语义，sub无此歧义）
        g = vf.adds(g, cv - 1, mi)
        one = vf.full(1, mi, dtype=idt)
    for j in pl.range(0, cv):
        x = vf.gather(in_tile, g, m)
        if Exclusive == 1:
            vf.scatter(out_tile, acc, g, m)
        acc = vf.mul(acc, x, m)
        if e8 == 1:
            acc = vf.shift_left(acc, 8, m)
            acc = vf.shift_right(acc, 8, m)
        if Exclusive == 0:
            vf.scatter(out_tile, acc, g, m)
        if Reverse == 1:
            g = vf.sub(g, one, mi)
        else:
            g = vf.adds(g, 1, mi)
    vf.store_align(carry_tile, acc, m)


@pl.vector_function
def scan_seg_totals(in_tile, carry_tile, guard_tile, s_eff, cv, pitch):
    """Pass-1 counterpart of scan_b: fold chunk totals, no output stores.

    The traversal direction matches the final scan, including the intermediate
    range check; exclusivity does not change a segment total.
    """
    if DtypeClass == 0:
        wdt = pl.DT_FP32
    else:
        wdt = pl.DT_INT32
    idt = pl.DT_UINT32
    m = vf.update_mask(s_eff, dtype=wdt)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=idt)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    acc = vf.load_align(carry_tile, 0)
    if DtypeClass != 3:
        health = vf.load_align(guard_tile, 0)
        zero = vf.full(0, m, dtype=pl.DT_FP32)
        lower = vf.full(1e-15, m, dtype=pl.DT_FP32)
        upper = vf.full(1e15, m, dtype=pl.DT_FP32)
    g = vf.arange(0, dtype=idt)
    g = vf.muls(g, pitch, mi)
    if Reverse == 1:
        g = vf.adds(g, cv - 1, mi)
        one_index = vf.full(1, mi, dtype=idt)
    peak = vf.full(0, mi, dtype=pl.DT_UINT32)
    for j in pl.range(0, cv):
        x = vf.gather(in_tile, g, m)
        acc = vf.mul(acc, x, m)
        if DtypeClass != 3:
            if Seg == 2:
                shifted = vf.adds(vf.bit_cast(acc, dtype=pl.DT_UINT32), 3647988354, m)
                peak = vf.max(peak, shifted, m)
            else:
                magnitude = vf.abs(acc, m)
                above = vf.gt(magnitude, lower, m)
                below = vf.lt(magnitude, upper, m)
                health = vf.select(health, zero, above)
                health = vf.select(health, zero, below)
        if Reverse == 1:
            g = vf.sub(g, one_index, mi)
        else:
            g = vf.adds(g, 1, mi)
    vf.store_align(carry_tile, acc, m)
    if DtypeClass != 3:
        if Seg == 2:
            bound = vf.full(835928618, mi, dtype=pl.DT_UINT32)
            valid = vf.le(peak, bound, m)
            health = vf.select(health, zero, valid)
        vf.store_align(guard_tile, health, m)


@pl.vector_function
def seg_prefix(tot_tile, pref_tile, carryr_tile, s_eff, rem):
    """Serial per-segment prefix/suffix scan over the totals lane vector.

    tot_tile[0, l]  = total of segment l (l < s_eff). carryr_tile[0, 0] =
    ragged-region total (still the identity when rem == 0 and no ragged fold
    ran), so the reverse last-lane seed is branchless.
    Forward : pref[0] = 1; pref[s] = pref[s-1] * tot[s-1] for s = 1..n_seed-1
              with n_seed = s_eff + min(rem, 1): lane l holds the product of
              segments before l; when a ragged tail exists (s_eff < SEG_S)
              lane s_eff holds the product of all segments (ragged seed).
              When rem == 0, s_eff == SEG_S and all lanes are segment seeds.
    Reverse : pref[s_eff-1] = ragged_total (identity when rem == 0);
              pref[s] = tot[s+1] * pref[s+1] for s = s_eff-2..0 — lane l
              holds the product of segments after l. The ragged tail (axis
              end) folds with the identity seed, not from this table.
    """
    if DtypeClass == 0:
        wdt = pl.DT_FP32
    elif DtypeClass == 1:
        wdt = pl.DT_FP16
    elif DtypeClass == 2:
        wdt = pl.DT_BF16
    elif DtypeClass == 3:
        wdt = pl.DT_INT32
    else:
        wdt = pl.DT_UINT16
    if (DtypeClass == 0) or DtypeClass == 3:
        idt = pl.DT_UINT32
    else:
        idt = pl.DT_UINT16
    m1 = vf.update_mask(1, dtype=wdt)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=idt)
    zero = vf.full(0, mi, dtype=idt)
    one = vf.full(1, m1, dtype=wdt)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    # The running prefix/suffix lives in a register: re-reading pref[s-1] via
    # a gather right after scattering it is a same-pipe RAW hazard the auto
    # scheduler does not order (measured: values go stale ~5 iterations deep).
    if Reverse == 1:
        idx0 = vf.adds(zero, 0, mi)
        seed_last = vf.gather(carryr_tile, idx0, m1)  # ragged total / identity
        idx_last = vf.adds(zero, s_eff - 1, mi)
        vf.scatter(pref_tile, seed_last, idx_last, m1)
        run = seed_last
        for k in pl.range(0, s_eff - 1):
            s = s_eff - 2 - k
            idx_next = vf.adds(zero, s + 1, mi)
            t_next = vf.gather(tot_tile, idx_next, m1)
            run = vf.mul(t_next, run, m1)
            idx_cur = vf.adds(zero, s, mi)
            vf.scatter(pref_tile, run, idx_cur, m1)
    else:
        n_seed = s_eff + pl.min(rem, 1)
        idx0 = vf.adds(zero, 0, mi)
        vf.scatter(pref_tile, one, idx0, m1)
        run = one
        for s in pl.range(1, n_seed):
            idx_prev = vf.adds(zero, s - 1, mi)
            t_prev = vf.gather(tot_tile, idx_prev, m1)
            run = vf.mul(run, t_prev, m1)
            idx_cur = vf.adds(zero, s, mi)
            vf.scatter(pref_tile, run, idx_cur, m1)


@pl.vector_function
def pref_to_carry(pref_tile, carry_tile, s_eff):
    """Seed the pass-2 carry with the per-lane prefix/suffix (lanes = segments)."""
    if DtypeClass == 0:
        wdt = pl.DT_FP32
    elif DtypeClass == 1:
        wdt = pl.DT_FP16
    elif DtypeClass == 2:
        wdt = pl.DT_BF16
    elif DtypeClass == 3:
        wdt = pl.DT_INT32
    else:
        wdt = pl.DT_UINT16
    if (DtypeClass == 0) or DtypeClass == 3:
        idt = pl.DT_UINT32
    else:
        idt = pl.DT_UINT16
    m = vf.update_mask(s_eff, dtype=wdt)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=idt)  # noqa: F841
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    lanes = vf.arange(0, dtype=idt)
    p = vf.gather(pref_tile, lanes, m)
    vf.store_align(carry_tile, p, m)


@pl.vector_function
def ragged_carry_init(pref_tile, carry_tile, s_eff):
    """Seed the ragged-region fold: carry lane 0 = the ragged entering product.

    Forward : the ragged tail sits after every segment -> seed = pref[s_eff]
              (product of all segments; written by the prefix loop whenever a
              ragged tail exists, i.e. s_eff < SEG_S). Called only when rem > 0, so s_eff is strictly below SEG_S.
    Reverse : the ragged tail is the axis end -> nothing follows it -> the
              seed is the identity.
    """
    if DtypeClass == 0:
        wdt = pl.DT_FP32
    elif DtypeClass == 1:
        wdt = pl.DT_FP16
    elif DtypeClass == 2:
        wdt = pl.DT_BF16
    elif DtypeClass == 3:
        wdt = pl.DT_INT32
    else:
        wdt = pl.DT_UINT16
    if (DtypeClass == 0) or DtypeClass == 3:
        idt = pl.DT_UINT32
    else:
        idt = pl.DT_UINT16
    m1 = vf.update_mask(1, dtype=wdt)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=idt)
    zero = vf.full(0, mi, dtype=idt)
    one = vf.full(1, m1, dtype=wdt)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    if Reverse == 1:
        vf.store_align(carry_tile, one, m1)
    else:
        idx_se = vf.adds(zero, s_eff, mi)
        seed = vf.gather(pref_tile, idx_se, m1)
        vf.store_align(carry_tile, seed, m1)


@pl.vector_function
def widen_8b(work_tile, nat_tile, rows_v):
    """Widen the native u8 tile (pitch 256) into the u16 work tile (pitch 272) row by
    row: each 256-byte row is two UNPK_B8 loads (128 zero-extended u16 lanes each)."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    for r in pl.range(0, rows_v):
        reg0 = vf.load_align(
            nat_tile, r * 256, dist=pl.LoadDist.UNPK_B8, dtype=pl.DT_UINT16
        )
        vf.store_align(work_tile, reg0, preg, r * 272)
        reg1 = vf.load_align(
            nat_tile, r * 256 + 128, dist=pl.LoadDist.UNPK_B8, dtype=pl.DT_UINT16
        )
        vf.store_align(work_tile, reg1, preg, r * 272 + 128)


@pl.vector_function
def narrow_8b(nat_tile, work_tile, rows_v):
    """Copy the folded u16 work tile back into the native u8 tile row by row
    (PACK_B16 keeps the low 8 bits of each element == the mod-256 value)."""
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    for r in pl.range(0, rows_v):
        reg0 = vf.load_align(work_tile, r * 272)
        vf.store_align(nat_tile, reg0, preg, r * 256, dist=pl.StoreDist.PACK_B16)
        reg1 = vf.load_align(work_tile, r * 272 + 128)
        vf.store_align(nat_tile, reg1, preg, r * 256 + 128, dist=pl.StoreDist.PACK_B16)


@pl.vector_function
def init_guard(tile):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    one = vf.full(1, mask, dtype=pl.DT_FP32)
    vf.store_align(tile, one, mask)


@pl.vector_function
def check_guard(guard_tile, pref_tile, s_eff, rem):
    """Every local partial and seed must stay normal with multiplication headroom.

    Products outside [1e-15, 1e15], including zero/NaN/Inf, use the sequential
    path. The product of a safe local partial and a safe seed stays inside
    [1e-30, 1e30], away from FP32 underflow/overflow. This check is on device
    values, never on shape or a benchmark's declared distribution.
    """
    if Reverse == 1:
        count = s_eff
    else:
        count = s_eff + pl.min(rem, 1)
    mask = vf.update_mask(count, dtype=pl.DT_FP32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    health = vf.load_align(guard_tile, 0)
    seed = vf.load_align(pref_tile, 0)
    zero = vf.full(0, mask, dtype=pl.DT_FP32)
    lower = vf.full(1e-15, mask, dtype=pl.DT_FP32)
    upper = vf.full(1e15, mask, dtype=pl.DT_FP32)
    magnitude = vf.abs(seed, mask)
    above = vf.gt(magnitude, lower, mask)
    below = vf.lt(magnitude, upper, mask)
    health = vf.select(health, zero, above)
    health = vf.select(health, zero, below)
    all_safe = vf.reduce_min(health, mask)
    first = vf.update_mask(1, dtype=pl.DT_FP32)
    vf.store_align(guard_tile, all_safe, first)


@pl.vector_function
def parallel_summarize(dst, totals, prefixes, ragged, health, count):
    if DtypeClass == 3:
        wdt = pl.DT_INT32
    else:
        wdt = pl.DT_FP32
    m = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=wdt)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    m1 = vf.update_mask(1, dtype=wdt)
    z = vf.full(0, mi, dtype=pl.DT_UINT32)
    if Reverse == 1:
        last = vf.full(0, mi, dtype=pl.DT_UINT32)
    else:
        last = vf.full(count - 1, mi, dtype=pl.DT_UINT32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    a = vf.gather(totals, last, m1)
    b = vf.gather(prefixes, last, m1)
    r = vf.gather(ragged, z, m1)
    ab = vf.mul(a, b, m1)
    if Reverse == 1:
        t = ab
    else:
        t = vf.mul(ab, r, m1)
    h = vf.load_align(health, 0)
    h = vf.reduce_min(h, m)
    if DtypeClass != 3:
        zf = vf.full(0, m1, dtype=wdt)
        limit = vf.full(3.4e38, m1, dtype=wdt)
        positive = vf.gt(t, zf, m1)
        finite = vf.lt(t, limit, m1)
        h = vf.select(h, zf, positive)
        h = vf.select(h, zf, finite)
    vf.scatter(dst, t, z, m1)
    one = vf.full(1, mi, dtype=pl.DT_UINT32)
    vf.scatter(dst, h, one, m1)


@pl.vector_function
def parallel_global_seed(table, prefixes, ragged_seed, guard, cutoff, count, core):
    if DtypeClass == 3:
        wdt = pl.DT_INT32
    else:
        wdt = pl.DT_FP32
    m = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=wdt)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    run = vf.full(1, m, dtype=wdt)
    health = vf.full(1, m, dtype=wdt)
    seed = vf.full(1, m, dtype=wdt)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    first = vf.update_mask(1, dtype=wdt)
    zero = vf.full(0, m, dtype=wdt)
    zero_start = vf.full(count, mi, dtype=pl.DT_INT32)
    for scan_core in pl.range(count):
        if Reverse == 1:
            c = count - 1 - scan_core
        else:
            c = scan_core
        is_zero = vf.eq(run, zero, m)
        ci32 = vf.full(scan_core, mi, dtype=pl.DT_INT32)
        earliest = vf.min(zero_start, ci32, m)
        zero_start = vf.select(earliest, zero_start, is_zero)
        ci = vf.full(c, mi, dtype=pl.DT_UINT32)
        own = vf.full(core, mi, dtype=pl.DT_UINT32)
        chosen = vf.eq(ci, own, mi)
        seed = vf.select(run, seed, chosen)
        ix = vf.full(c * 64, mi, dtype=pl.DT_UINT32)
        v = vf.gather(table, ix, m)
        vf.scatter(table, run, ix, first)
        run = vf.mul(run, v, m)
        ixh = vf.full(c * 64 + 1, mi, dtype=pl.DT_UINT32)
        h = vf.gather(table, ixh, m)
        health = vf.mul(health, h, m)
    p = vf.load_align(prefixes, 0)
    p = vf.mul(p, seed, m)
    vf.store_align(prefixes, p, m)
    vf.store_align(guard, health, m)
    vf.store_align(cutoff, zero_start, first)


@pl.vector_function
def parallel_combine_chunk_seed(carry, pref, core_seed, count):
    if DtypeClass == 3:
        wdt = pl.DT_INT32
    else:
        wdt = pl.DT_FP32
    m = vf.update_mask(count, dtype=wdt)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    a = vf.load_align(carry, 0)
    b = vf.load_align(pref, 0)
    v = vf.mul(a, b, m)
    seed = vf.full(core_seed, m, dtype=wdt)
    v = vf.mul(v, seed, m)
    vf.store_align(carry, v, m)


@pl.vector_function
def parallel_zero_chunk(out):
    if DtypeClass == 3:
        wdt = pl.DT_INT32
    else:
        wdt = pl.DT_FP32
    m = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=wdt)
    z = vf.full(0, m, dtype=wdt)
    for i in pl.range(0, 64 * 120, 64):
        vf.store_align(out, z, m, i)


@pl.vector_function
def parallel_set_carry(carry, seed):
    if DtypeClass == 3:
        wdt = pl.DT_INT32
    else:
        wdt = pl.DT_FP32
    m = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=wdt)
    value = vf.full(seed, m, dtype=wdt)
    vf.store_align(carry, value, m)


@pl.vector_function
def strided_totals(a, carry, health_tile, rows, cols):
    if DtypeClass == 3:
        wdt = pl.DT_INT32
    else:
        wdt = pl.DT_FP32
    m = vf.update_mask(cols, dtype=wdt)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    acc = vf.load_align(carry, 0)
    if DtypeClass == 0:
        health = vf.load_align(health_tile, 0)
        peak = vf.full(0, mi, dtype=pl.DT_UINT32)
    for j in pl.range(rows):
        if Reverse == 1:
            off = (rows - 1 - j) * 64
        else:
            off = j * 64
        value = vf.load_align(a, off)
        acc = vf.mul(acc, value, m)
        if DtypeClass == 0:
            shifted = vf.adds(vf.bit_cast(acc, dtype=pl.DT_UINT32), 3647988354, m)
            peak = vf.max(peak, shifted, m)
    vf.store_align(carry, acc, m)
    if DtypeClass == 0:
        bound = vf.full(835928618, mi, dtype=pl.DT_UINT32)
        valid = vf.le(peak, bound, m)
        zero = vf.full(0, m, dtype=wdt)
        health = vf.select(health, zero, valid)
        vf.store_align(health_tile, health, m)


@pl.vector_function
def strided_seed(table, carry, guard, group, parts, part, cols):
    if DtypeClass == 3:
        wdt = pl.DT_INT32
    else:
        wdt = pl.DT_FP32
    m = vf.update_mask(cols, dtype=wdt)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    run = vf.full(1, m, dtype=wdt)
    seed = vf.full(1, m, dtype=wdt)
    health = vf.full(1, m, dtype=wdt)
    own = vf.full(part, mi, dtype=pl.DT_UINT32)
    for logical in pl.range(parts):
        if Reverse == 1:
            p = parts - 1 - logical
        else:
            p = logical
        ix = vf.full(p, mi, dtype=pl.DT_UINT32)
        chosen = vf.eq(ix, own, mi)
        seed = vf.select(run, seed, chosen)
        value = vf.load_align(table, (group * parts + p) * 128)
        run = vf.mul(run, value, m)
        h = vf.load_align(table, (group * parts + p) * 128 + 64)
        health = vf.mul(health, h, m)
    health = vf.reduce_min(health, m)
    first = vf.update_mask(1, dtype=wdt)
    vf.store_align(guard, health, first)
    vf.store_align(carry, seed, m)


@pl.vector_function
def fixed_point_half_b(a, b, carry, status, cols):
    # Check the exact native 16-bit state transition for every input in a chunk.
    # If each multiplication leaves carry's bits unchanged, order is irrelevant.
    if DtypeClass == 1:
        wdt = pl.DT_FP16
    else:
        wdt = pl.DT_BF16
    all_m = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=wdt)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    zero = vf.full(0, mi, dtype=pl.DT_UINT16)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    state = vf.gather(carry, zero, all_m)
    state_bits = vf.bit_cast(state, dtype=pl.DT_UINT16)
    difference = zero
    for j in pl.range(0, cols, 128):
        active = vf.update_mask(pl.min(128, cols - j), dtype=wdt)
        value = vf.load_align(a, j)
        product = vf.mul(state, value, active)
        bits = vf.bit_cast(product, dtype=pl.DT_UINT16)
        changed = vf.xor(bits, state_bits, active)
        difference = vf.max(difference, changed, mi)
        vf.store_align(b, state, active, j)
    difference = vf.reduce_max(difference, mi)
    first = vf.update_mask(1, dtype=pl.DT_UINT16)
    vf.store_align(status, difference, first)


@pl.vector_function
def native_half_identity(a, status, cols):
    if DtypeClass == 1:
        wdt = pl.DT_FP16
    else:
        wdt = pl.DT_BF16
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    m = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=wdt)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    difference = vf.load_align(status, 0)
    one = vf.full(1, m, dtype=wdt)
    one_bits = vf.bit_cast(one, dtype=pl.DT_UINT16)
    for off in pl.range(0, cols, 128):
        active = vf.update_mask(pl.min(128, cols - off), dtype=wdt)
        values = vf.load_align(a, off)
        bits = vf.bit_cast(values, dtype=pl.DT_UINT16)
        changed = vf.xor(bits, one_bits, active)
        difference = vf.max(difference, changed, mi)
    difference = vf.reduce_max(difference, mi)
    vf.store_align(status, difference, mi)


@pl.vector_function
def native_half_flag_init(status):
    m = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    zero = vf.full(0, m, dtype=pl.DT_UINT16)
    vf.store_align(status, zero, m)


@pl.vector_function
def native_half_global_flag(table, status, cores):
    m = vf.update_mask(cores, dtype=pl.DT_UINT16)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    index = vf.arange(0, dtype=pl.DT_UINT16)
    index = vf.muls(index, 16, mi)
    flags = vf.gather(table, index, m)
    flag = vf.reduce_max(flags, m)
    first = vf.update_mask(1, dtype=pl.DT_UINT16)
    vf.store_align(status, flag, first)


@pl.vector_function
def native_half_ones(b, cols):
    if DtypeClass == 1:
        wdt = pl.DT_FP16
    else:
        wdt = pl.DT_BF16
    m = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=wdt)
    one = vf.full(1, m, dtype=wdt)
    for off in pl.range(0, cols, 128):
        active = vf.update_mask(pl.min(128, cols - off), dtype=wdt)
        vf.store_align(b, one, active, off)


@pl.vector_function
def native_half_serial(a, b, carry, cols, write_output):
    # Prefetch eight independent inputs, retaining every native rounding step.
    # Reverse traversal and exclusive stores use the same ordered recurrence.
    if DtypeClass == 1:
        wdt = pl.DT_FP16
    else:
        wdt = pl.DT_BF16
    m = vf.update_mask(1, dtype=wdt)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    acc = vf.load_align(carry, 0)
    for group in pl.range(cols // 8):
        if Reverse == 1:
            base = cols - 1 - group * 8
        else:
            base = group * 8
        if Reverse == 1:
            pos0 = base - 0
        else:
            pos0 = base + 0
        value0 = vf.load_align(a, pos0, dist=pl.LoadDist.BRC_B16)
        if Reverse == 1:
            pos1 = base - 1
        else:
            pos1 = base + 1
        value1 = vf.load_align(a, pos1, dist=pl.LoadDist.BRC_B16)
        if Reverse == 1:
            pos2 = base - 2
        else:
            pos2 = base + 2
        value2 = vf.load_align(a, pos2, dist=pl.LoadDist.BRC_B16)
        if Reverse == 1:
            pos3 = base - 3
        else:
            pos3 = base + 3
        value3 = vf.load_align(a, pos3, dist=pl.LoadDist.BRC_B16)
        if Reverse == 1:
            pos4 = base - 4
        else:
            pos4 = base + 4
        value4 = vf.load_align(a, pos4, dist=pl.LoadDist.BRC_B16)
        if Reverse == 1:
            pos5 = base - 5
        else:
            pos5 = base + 5
        value5 = vf.load_align(a, pos5, dist=pl.LoadDist.BRC_B16)
        if Reverse == 1:
            pos6 = base - 6
        else:
            pos6 = base + 6
        value6 = vf.load_align(a, pos6, dist=pl.LoadDist.BRC_B16)
        if Reverse == 1:
            pos7 = base - 7
        else:
            pos7 = base + 7
        value7 = vf.load_align(a, pos7, dist=pl.LoadDist.BRC_B16)
        if Exclusive == 1 and write_output != 0:
            vf.store_align(b, acc, m, pos0, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        acc = vf.mul(acc, value0, m)
        if Exclusive == 0 and write_output != 0:
            vf.store_align(b, acc, m, pos0, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        if Exclusive == 1 and write_output != 0:
            vf.store_align(b, acc, m, pos1, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        acc = vf.mul(acc, value1, m)
        if Exclusive == 0 and write_output != 0:
            vf.store_align(b, acc, m, pos1, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        if Exclusive == 1 and write_output != 0:
            vf.store_align(b, acc, m, pos2, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        acc = vf.mul(acc, value2, m)
        if Exclusive == 0 and write_output != 0:
            vf.store_align(b, acc, m, pos2, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        if Exclusive == 1 and write_output != 0:
            vf.store_align(b, acc, m, pos3, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        acc = vf.mul(acc, value3, m)
        if Exclusive == 0 and write_output != 0:
            vf.store_align(b, acc, m, pos3, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        if Exclusive == 1 and write_output != 0:
            vf.store_align(b, acc, m, pos4, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        acc = vf.mul(acc, value4, m)
        if Exclusive == 0 and write_output != 0:
            vf.store_align(b, acc, m, pos4, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        if Exclusive == 1 and write_output != 0:
            vf.store_align(b, acc, m, pos5, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        acc = vf.mul(acc, value5, m)
        if Exclusive == 0 and write_output != 0:
            vf.store_align(b, acc, m, pos5, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        if Exclusive == 1 and write_output != 0:
            vf.store_align(b, acc, m, pos6, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        acc = vf.mul(acc, value6, m)
        if Exclusive == 0 and write_output != 0:
            vf.store_align(b, acc, m, pos6, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        if Exclusive == 1 and write_output != 0:
            vf.store_align(b, acc, m, pos7, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        acc = vf.mul(acc, value7, m)
        if Exclusive == 0 and write_output != 0:
            vf.store_align(b, acc, m, pos7, dist=pl.StoreDist.FIRST_ELEMENT_B16)
    for j in pl.range((cols // 8) * 8, cols):
        if Reverse == 1:
            pos = cols - 1 - j
        else:
            pos = j
        value = vf.load_align(a, pos, dist=pl.LoadDist.BRC_B16)
        if Exclusive == 1 and write_output != 0:
            vf.store_align(b, acc, m, pos, dist=pl.StoreDist.FIRST_ELEMENT_B16)
        acc = vf.mul(acc, value, m)
        if Exclusive == 0 and write_output != 0:
            vf.store_align(b, acc, m, pos, dist=pl.StoreDist.FIRST_ELEMENT_B16)
    vf.store_align(carry, acc, m)


@pl.vector_function
def rounded_segment_state(carry, table, status, core, phase):
    """Exchange and verify exact states; never multiply rounded segment totals.

    Phase 0 publishes a seed computed from bounded preceding history. Phase 1
    loads that seed. Phase 2 compares the final bits with the NEXT segment's
    proposed seed. If every boundary matches, induction from the first seed
    (one) proves that all output segments equal the serial fold.
    """
    if DtypeClass == 1:
        wdt = pl.DT_FP16
    else:
        wdt = pl.DT_BF16
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT16)
    m = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=wdt)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    if phase == 0:
        value = vf.load_align(carry, 0)
        bits = vf.bit_cast(value, dtype=pl.DT_UINT16)
        vf.store_align(status, bits, mi)
    elif phase == 1:
        index = vf.full(core * 16, mi, dtype=pl.DT_UINT16)
        bits = vf.gather(table, index, mi)
        value = vf.bit_cast(bits, dtype=wdt)
        vf.store_align(carry, value, m)
    else:
        index = vf.full((core + 1) * 16, mi, dtype=pl.DT_UINT16)
        expected = vf.gather(table, index, mi)
        zero = vf.full(0, mi, dtype=pl.DT_UINT16)
        value = vf.gather(carry, zero, m)
        bits = vf.bit_cast(value, dtype=pl.DT_UINT16)
        difference = vf.xor(bits, expected, mi)
        vf.store_align(status, difference, mi)


# INT64 arithmetic uses two UINT32 words. Four 16x16 products reconstruct
# high32(low32(a)*low32(b)); cross terms complete multiplication modulo 2**64.
@pl.vector_function
def i64_init(lo, hi):
    m = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    one = vf.full(1, m, dtype=pl.DT_UINT32)
    zero = vf.full(0, m, dtype=pl.DT_UINT32)
    vf.store_align(lo, one, m)
    vf.store_align(hi, zero, m)


@pl.vector_function
def i64_copy(dstlo, dsthi, srclo, srchi):
    m = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    lo = vf.load_align(srclo, 0)
    hi = vf.load_align(srchi, 0)
    vf.store_align(dstlo, lo, m)
    vf.store_align(dsthi, hi, m)


@pl.vector_function
def i64_scan(
    a, b, carrylo, carryhi, lanes, steps, write_output, lane_stride, step_stride
):
    m = vf.update_mask(lanes, dtype=pl.DT_UINT32)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    al = vf.load_align(carrylo, 0)
    ah = vf.load_align(carryhi, 0)
    base = vf.arange(0, dtype=pl.DT_UINT32)
    base = vf.muls(base, lane_stride, mi)
    for j in pl.range(steps):
        if Reverse == 1:
            offset = steps - 1 - j
        else:
            offset = j
        index = vf.adds(base, offset * step_stride, mi)
        indexhi = vf.adds(index, 1, mi)
        bl = vf.gather(a, index, m)
        bh = vf.gather(a, indexhi, m)
        if write_output != 0 and Exclusive == 1:
            vf.scatter(b, al, index, m)
            vf.scatter(b, ah, indexhi, m)
        low_mask = vf.full(65535, m, dtype=pl.DT_UINT32)
        a0 = vf.and_(al, low_mask, m)
        a1 = vf.shift_right(al, 16, m)
        b0 = vf.and_(bl, low_mask, m)
        b1 = vf.shift_right(bl, 16, m)
        mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p00 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p01 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p10 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p11 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        middle = vf.shift_right(p00, 16, m)
        word_tmp_0 = vf.and_(p01, low_mask, m)
        middle = vf.add(middle, word_tmp_0, m)
        word_tmp_0 = vf.and_(p10, low_mask, m)
        middle = vf.add(middle, word_tmp_0, m)
        word_tmp_0 = vf.shift_right(p01, 16, m)
        rh = vf.add(p11, word_tmp_0, m)
        word_tmp_0 = vf.shift_right(p10, 16, m)
        rh = vf.add(rh, word_tmp_0, m)
        word_tmp_0 = vf.shift_right(middle, 16, m)
        rh = vf.add(rh, word_tmp_0, m)
        mul_left = vf.bit_cast(ah, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        rh = vf.add(rh, word_tmp_0, m)
        mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(bh, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        rh = vf.add(rh, word_tmp_0, m)
        mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        rl = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        al = vf.adds(rl, 0, m)
        ah = vf.adds(rh, 0, m)
        if write_output != 0 and Exclusive == 0:
            vf.scatter(b, al, index, m)
            vf.scatter(b, ah, indexhi, m)
    vf.store_align(carrylo, al, m)
    vf.store_align(carryhi, ah, m)


@pl.vector_function
def i64_prefix(tlo, thi, plo, phi, raglo, raghi, count, rem):
    m = vf.update_mask(1, dtype=pl.DT_UINT32)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    zero = vf.full(0, mi, dtype=pl.DT_UINT32)
    if Reverse == 1:
        al = vf.gather(raglo, zero, m)
        ah = vf.gather(raghi, zero, m)
        limit = count
    else:
        al = vf.full(1, m, dtype=pl.DT_UINT32)
        ah = vf.adds(zero, 0, m)
        limit = count + pl.min(rem, 1)
    for k in pl.range(limit):
        if Reverse == 1:
            pos = count - 1 - k
        else:
            pos = k
        index = vf.full(pos, mi, dtype=pl.DT_UINT32)
        vf.scatter(plo, al, index, m)
        vf.scatter(phi, ah, index, m)
        if k + 1 < limit:
            bl = vf.gather(tlo, index, m)
            bh = vf.gather(thi, index, m)
            low_mask = vf.full(65535, m, dtype=pl.DT_UINT32)
            a0 = vf.and_(al, low_mask, m)
            a1 = vf.shift_right(al, 16, m)
            b0 = vf.and_(bl, low_mask, m)
            b1 = vf.shift_right(bl, 16, m)
            mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
            mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
            mul_word = vf.mul(mul_left, mul_right, m)
            p00 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
            mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
            mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
            mul_word = vf.mul(mul_left, mul_right, m)
            p01 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
            mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
            mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
            mul_word = vf.mul(mul_left, mul_right, m)
            p10 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
            mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
            mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
            mul_word = vf.mul(mul_left, mul_right, m)
            p11 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
            middle = vf.shift_right(p00, 16, m)
            word_tmp_0 = vf.and_(p01, low_mask, m)
            middle = vf.add(middle, word_tmp_0, m)
            word_tmp_0 = vf.and_(p10, low_mask, m)
            middle = vf.add(middle, word_tmp_0, m)
            word_tmp_0 = vf.shift_right(p01, 16, m)
            rh = vf.add(p11, word_tmp_0, m)
            word_tmp_0 = vf.shift_right(p10, 16, m)
            rh = vf.add(rh, word_tmp_0, m)
            word_tmp_0 = vf.shift_right(middle, 16, m)
            rh = vf.add(rh, word_tmp_0, m)
            mul_left = vf.bit_cast(ah, dtype=pl.DT_INT32)
            mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
            mul_word = vf.mul(mul_left, mul_right, m)
            word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
            rh = vf.add(rh, word_tmp_0, m)
            mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
            mul_right = vf.bit_cast(bh, dtype=pl.DT_INT32)
            mul_word = vf.mul(mul_left, mul_right, m)
            word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
            rh = vf.add(rh, word_tmp_0, m)
            mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
            mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
            mul_word = vf.mul(mul_left, mul_right, m)
            rl = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
            al = vf.adds(rl, 0, m)
            ah = vf.adds(rh, 0, m)


@pl.vector_function
def i64_summary(dstlo, dsthi, tlo, thi, plo, phi, raglo, raghi, count):
    m = vf.update_mask(1, dtype=pl.DT_UINT32)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    if Reverse == 1:
        index = vf.full(0, mi, dtype=pl.DT_UINT32)
    else:
        index = vf.full(count - 1, mi, dtype=pl.DT_UINT32)
    al = vf.gather(tlo, index, m)
    ah = vf.gather(thi, index, m)
    bl = vf.gather(plo, index, m)
    bh = vf.gather(phi, index, m)
    low_mask = vf.full(65535, m, dtype=pl.DT_UINT32)
    a0 = vf.and_(al, low_mask, m)
    a1 = vf.shift_right(al, 16, m)
    b0 = vf.and_(bl, low_mask, m)
    b1 = vf.shift_right(bl, 16, m)
    mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    p00 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    p01 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    p10 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    p11 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    middle = vf.shift_right(p00, 16, m)
    word_tmp_0 = vf.and_(p01, low_mask, m)
    middle = vf.add(middle, word_tmp_0, m)
    word_tmp_0 = vf.and_(p10, low_mask, m)
    middle = vf.add(middle, word_tmp_0, m)
    word_tmp_0 = vf.shift_right(p01, 16, m)
    rh = vf.add(p11, word_tmp_0, m)
    word_tmp_0 = vf.shift_right(p10, 16, m)
    rh = vf.add(rh, word_tmp_0, m)
    word_tmp_0 = vf.shift_right(middle, 16, m)
    rh = vf.add(rh, word_tmp_0, m)
    mul_left = vf.bit_cast(ah, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    rh = vf.add(rh, word_tmp_0, m)
    mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(bh, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    rh = vf.add(rh, word_tmp_0, m)
    mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    rl = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    if Reverse == 0:
        al = vf.adds(rl, 0, m)
        ah = vf.adds(rh, 0, m)
        zero = vf.full(0, mi, dtype=pl.DT_UINT32)
        bl = vf.gather(raglo, zero, m)
        bh = vf.gather(raghi, zero, m)
        low_mask = vf.full(65535, m, dtype=pl.DT_UINT32)
        a0 = vf.and_(al, low_mask, m)
        a1 = vf.shift_right(al, 16, m)
        b0 = vf.and_(bl, low_mask, m)
        b1 = vf.shift_right(bl, 16, m)
        mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p00 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p01 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p10 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p11 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        middle = vf.shift_right(p00, 16, m)
        word_tmp_0 = vf.and_(p01, low_mask, m)
        middle = vf.add(middle, word_tmp_0, m)
        word_tmp_0 = vf.and_(p10, low_mask, m)
        middle = vf.add(middle, word_tmp_0, m)
        word_tmp_0 = vf.shift_right(p01, 16, m)
        rh = vf.add(p11, word_tmp_0, m)
        word_tmp_0 = vf.shift_right(p10, 16, m)
        rh = vf.add(rh, word_tmp_0, m)
        word_tmp_0 = vf.shift_right(middle, 16, m)
        rh = vf.add(rh, word_tmp_0, m)
        mul_left = vf.bit_cast(ah, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        rh = vf.add(rh, word_tmp_0, m)
        mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(bh, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        rh = vf.add(rh, word_tmp_0, m)
        mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        rl = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    vf.store_align(dstlo, rl, m)
    vf.store_align(dsthi, rh, m)


@pl.vector_function
def i64_global_contiguous(table, plo, phi, raglo, raghi, cores, core):
    m = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    al = vf.full(1, m, dtype=pl.DT_UINT32)
    ah = vf.full(0, m, dtype=pl.DT_UINT32)
    seedlo = vf.adds(al, 0, m)
    seedhi = vf.adds(ah, 0, m)
    own = vf.full(core, m, dtype=pl.DT_UINT32)
    for logical in pl.range(cores):
        if Reverse == 1:
            c = cores - 1 - logical
        else:
            c = logical
        ci = vf.full(c, m, dtype=pl.DT_UINT32)
        chosen = vf.eq(ci, own, m)
        seedlo = vf.select(al, seedlo, chosen)
        seedhi = vf.select(ah, seedhi, chosen)
        index = vf.full(c * 128, m, dtype=pl.DT_UINT32)
        indexhi = vf.adds(index, 64, m)
        bl = vf.gather(table, index, m)
        bh = vf.gather(table, indexhi, m)
        low_mask = vf.full(65535, m, dtype=pl.DT_UINT32)
        a0 = vf.and_(al, low_mask, m)
        a1 = vf.shift_right(al, 16, m)
        b0 = vf.and_(bl, low_mask, m)
        b1 = vf.shift_right(bl, 16, m)
        mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p00 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p01 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p10 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p11 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        middle = vf.shift_right(p00, 16, m)
        word_tmp_0 = vf.and_(p01, low_mask, m)
        middle = vf.add(middle, word_tmp_0, m)
        word_tmp_0 = vf.and_(p10, low_mask, m)
        middle = vf.add(middle, word_tmp_0, m)
        word_tmp_0 = vf.shift_right(p01, 16, m)
        rh = vf.add(p11, word_tmp_0, m)
        word_tmp_0 = vf.shift_right(p10, 16, m)
        rh = vf.add(rh, word_tmp_0, m)
        word_tmp_0 = vf.shift_right(middle, 16, m)
        rh = vf.add(rh, word_tmp_0, m)
        mul_left = vf.bit_cast(ah, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        rh = vf.add(rh, word_tmp_0, m)
        mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(bh, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        rh = vf.add(rh, word_tmp_0, m)
        mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        rl = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        al = vf.adds(rl, 0, m)
        ah = vf.adds(rh, 0, m)
    al = vf.load_align(plo, 0)
    ah = vf.load_align(phi, 0)
    bl = vf.adds(seedlo, 0, m)
    bh = vf.adds(seedhi, 0, m)
    low_mask = vf.full(65535, m, dtype=pl.DT_UINT32)
    a0 = vf.and_(al, low_mask, m)
    a1 = vf.shift_right(al, 16, m)
    b0 = vf.and_(bl, low_mask, m)
    b1 = vf.shift_right(bl, 16, m)
    mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    p00 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    p01 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    p10 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    p11 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    middle = vf.shift_right(p00, 16, m)
    word_tmp_0 = vf.and_(p01, low_mask, m)
    middle = vf.add(middle, word_tmp_0, m)
    word_tmp_0 = vf.and_(p10, low_mask, m)
    middle = vf.add(middle, word_tmp_0, m)
    word_tmp_0 = vf.shift_right(p01, 16, m)
    rh = vf.add(p11, word_tmp_0, m)
    word_tmp_0 = vf.shift_right(p10, 16, m)
    rh = vf.add(rh, word_tmp_0, m)
    word_tmp_0 = vf.shift_right(middle, 16, m)
    rh = vf.add(rh, word_tmp_0, m)
    mul_left = vf.bit_cast(ah, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    rh = vf.add(rh, word_tmp_0, m)
    mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(bh, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    rh = vf.add(rh, word_tmp_0, m)
    mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
    mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
    mul_word = vf.mul(mul_left, mul_right, m)
    rl = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
    vf.store_align(plo, rl, m)
    vf.store_align(phi, rh, m)
    vf.store_align(raglo, seedlo, m)
    vf.store_align(raghi, seedhi, m)


@pl.vector_function
def i64_global_strided(table, carrylo, carryhi, group, parts, part, cols):
    m = vf.update_mask(cols, dtype=pl.DT_UINT32)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    al = vf.full(1, m, dtype=pl.DT_UINT32)
    ah = vf.full(0, m, dtype=pl.DT_UINT32)
    seedlo = vf.adds(al, 0, m)
    seedhi = vf.adds(ah, 0, m)
    own = vf.full(part, mi, dtype=pl.DT_UINT32)
    for logical in pl.range(parts):
        if Reverse == 1:
            p = parts - 1 - logical
        else:
            p = logical
        pi = vf.full(p, mi, dtype=pl.DT_UINT32)
        chosen = vf.eq(pi, own, mi)
        seedlo = vf.select(al, seedlo, chosen)
        seedhi = vf.select(ah, seedhi, chosen)
        bl = vf.load_align(table, (group * parts + p) * 128)
        bh = vf.load_align(table, (group * parts + p) * 128 + 64)
        low_mask = vf.full(65535, m, dtype=pl.DT_UINT32)
        a0 = vf.and_(al, low_mask, m)
        a1 = vf.shift_right(al, 16, m)
        b0 = vf.and_(bl, low_mask, m)
        b1 = vf.shift_right(bl, 16, m)
        mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p00 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        mul_left = vf.bit_cast(a0, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p01 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b0, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p10 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        mul_left = vf.bit_cast(a1, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(b1, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        p11 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        middle = vf.shift_right(p00, 16, m)
        word_tmp_0 = vf.and_(p01, low_mask, m)
        middle = vf.add(middle, word_tmp_0, m)
        word_tmp_0 = vf.and_(p10, low_mask, m)
        middle = vf.add(middle, word_tmp_0, m)
        word_tmp_0 = vf.shift_right(p01, 16, m)
        rh = vf.add(p11, word_tmp_0, m)
        word_tmp_0 = vf.shift_right(p10, 16, m)
        rh = vf.add(rh, word_tmp_0, m)
        word_tmp_0 = vf.shift_right(middle, 16, m)
        rh = vf.add(rh, word_tmp_0, m)
        mul_left = vf.bit_cast(ah, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        rh = vf.add(rh, word_tmp_0, m)
        mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(bh, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        word_tmp_0 = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        rh = vf.add(rh, word_tmp_0, m)
        mul_left = vf.bit_cast(al, dtype=pl.DT_INT32)
        mul_right = vf.bit_cast(bl, dtype=pl.DT_INT32)
        mul_word = vf.mul(mul_left, mul_right, m)
        rl = vf.bit_cast(mul_word, dtype=pl.DT_UINT32)
        al = vf.adds(rl, 0, m)
        ah = vf.adds(rh, 0, m)
    vf.store_align(carrylo, seedlo, m)
    vf.store_align(carryhi, seedhi, m)


@pl.vector_function
def i64_rag_forward(carrylo, carryhi, plo, phi, count):
    m = vf.update_mask(1, dtype=pl.DT_UINT32)
    mi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
    index = vf.full(count, mi, dtype=pl.DT_UINT32)
    lo = vf.gather(plo, index, m)
    hi = vf.gather(phi, index, m)
    vf.store_align(carrylo, lo, m)
    vf.store_align(carryhi, hi, m)


@pl.jit(auto_mutex=True, tiling_key=CumprodTilingKey)
def cumprod(
    x: pl.Ptr[pl.DT_UINT8],
    axis: pl.Ptr[
        pl.DT_UINT8
    ],  # OPC ABI占位：第二个输入（值经host tiling归一化为outer/red/inner）
    y: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: CumprodTiling,
):
    if DtypeClass == 6:
        # Integer multiplication is associative modulo 2**64, including negative
        # operands and overflow. All arithmetic below uses unsigned 32-bit VFs.
        tt = pl.TileType(
            shape=[64, 248],
            dtype=pl.DT_UINT32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        vt = pl.TileType(
            shape=[1, 64], dtype=pl.DT_UINT32, target_memory=pl.MemorySpace.Vec
        )
        wt = pl.TileType(
            shape=[128, 128],
            dtype=pl.DT_UINT32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        ig = pl.make_tile_group(type=tt, addrs=[0], mutex_ids=[0])
        og = pl.make_tile_group(type=tt, addrs=[63488], mutex_ids=[1])
        clg = pl.make_tile_group(type=vt, addrs=[126976], mutex_ids=[2])
        chg = pl.make_tile_group(type=vt, addrs=[127232], mutex_ids=[3])
        plg = pl.make_tile_group(type=vt, addrs=[127488], mutex_ids=[4])
        phg = pl.make_tile_group(type=vt, addrs=[127744], mutex_ids=[5])
        rlg = pl.make_tile_group(type=vt, addrs=[128000], mutex_ids=[6])
        rhg = pl.make_tile_group(type=vt, addrs=[128256], mutex_ids=[7])
        slg = pl.make_tile_group(type=vt, addrs=[128512], mutex_ids=[8])
        shg = pl.make_tile_group(type=vt, addrs=[128768], mutex_ids=[9])
        wg = pl.make_tile_group(type=wt, addrs=[129024], mutex_ids=[10])
        iag = pl.reinterpret(ig, shape=[124, 128])
        oag = pl.reinterpret(og, shape=[124, 128])
        with pl.section_vector():
            core = pl.get_block_idx()
            cores = pl.get_block_num()
            cl = clg.current()
            ch = chg.current()
            preflo = plg.current()
            prefhi = phg.current()
            raglo = rlg.current()
            raghi = rhg.current()
            summarylo = slg.current()
            summaryhi = shg.current()
            table = wg.current()
            ws = pl.make_tensor(workspace, [cores, 128], dtype=pl.DT_UINT32)
            if tiling.red > 0:
                if Dataflow == 1:
                    jobs = cores if tiling.outer == 1 else tiling.outer
                    for line in pl.range(core, jobs, cores):
                        span = (
                            (tiling.red + cores - 1) // cores
                            if tiling.outer == 1
                            else tiling.red
                        )
                        n = (
                            pl.min(span, tiling.red - line * span)
                            if tiling.outer == 1
                            else tiling.red
                        )
                        length = (n + 63) // 64
                        count = n // length
                        rem = n - count * length
                        xv = pl.make_tensor(
                            x,
                            [jobs, 64, length * 2],
                            [span * 2, length * 2, 1],
                            dtype=pl.DT_UINT32,
                        )
                        yv = pl.make_tensor(
                            y,
                            [jobs, 64, length * 2],
                            [span * 2, length * 2, 1],
                            dtype=pl.DT_UINT32,
                        )
                        xr = pl.make_tensor(
                            x,
                            [jobs, 1, span * 2],
                            [span * 2, span * 2, 1],
                            dtype=pl.DT_UINT32,
                        )
                        yr = pl.make_tensor(
                            y,
                            [jobs, 1, span * 2],
                            [span * 2, span * 2, 1],
                            dtype=pl.DT_UINT32,
                        )
                        i64_init(cl, ch)
                        i64_init(raglo, raghi)
                        for k in pl.range((length + 123) // 124):
                            c0 = (
                                pl.max(0, length - (k + 1) * 124)
                                if Reverse == 1
                                else k * 124
                            )
                            cv = pl.min(124, length - k * 124)
                            a = ig.next()
                            b = og.current()
                            pl.set_validshape(a, [count, cv * 2])
                            pl.set_validshape(b, [count, cv * 2])
                            pl.load(a, xv, [line, 0, c0 * 2], order=[1, 2])
                            i64_scan(a, b, cl, ch, count, cv, 0, 248, 2)
                        for k in pl.range((rem + 123) // 124):
                            c0 = (
                                pl.max(0, rem - (k + 1) * 124)
                                if Reverse == 1
                                else k * 124
                            )
                            cv = pl.min(124, rem - k * 124)
                            a = ig.next()
                            b = og.current()
                            pl.set_validshape(a, [1, cv * 2])
                            pl.set_validshape(b, [1, cv * 2])
                            pl.load(
                                a,
                                xr,
                                [line, 0, (count * length + c0) * 2],
                                order=[1, 2],
                            )
                            i64_scan(a, b, raglo, raghi, 1, cv, 0, 248, 2)
                        i64_prefix(cl, ch, preflo, prefhi, raglo, raghi, count, rem)
                        if tiling.outer == 1:
                            i64_summary(
                                summarylo,
                                summaryhi,
                                cl,
                                ch,
                                preflo,
                                prefhi,
                                raglo,
                                raghi,
                                count,
                            )
                            pl.store(ws, summarylo, [core, 0])
                            pl.store(ws, summaryhi, [core, 64])
                            pl.system.bar_all()
                            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
                            pl.set_validshape(table, [cores, 128])
                            pl.load(table, ws, [0, 0])
                            i64_global_contiguous(
                                table, preflo, prefhi, raglo, raghi, cores, core
                            )
                        else:
                            i64_init(raglo, raghi)
                        i64_copy(cl, ch, preflo, prefhi)
                        for k in pl.range((length + 123) // 124):
                            c0 = (
                                pl.max(0, length - (k + 1) * 124)
                                if Reverse == 1
                                else k * 124
                            )
                            cv = pl.min(124, length - k * 124)
                            a = ig.next()
                            b = og.next()
                            pl.set_validshape(a, [count, cv * 2])
                            pl.set_validshape(b, [count, cv * 2])
                            pl.load(a, xv, [line, 0, c0 * 2], order=[1, 2])
                            i64_scan(a, b, cl, ch, count, cv, 1, 248, 2)
                            pl.store(yv, b, [line, 0, c0 * 2], order=[1, 2])
                        if rem > 0:
                            if Reverse == 1:
                                i64_copy(cl, ch, raglo, raghi)
                            else:
                                i64_rag_forward(cl, ch, preflo, prefhi, count)
                            for k in pl.range((rem + 123) // 124):
                                c0 = (
                                    pl.max(0, rem - (k + 1) * 124)
                                    if Reverse == 1
                                    else k * 124
                                )
                                cv = pl.min(124, rem - k * 124)
                                a = ig.next()
                                b = og.next()
                                pl.set_validshape(a, [1, cv * 2])
                                pl.set_validshape(b, [1, cv * 2])
                                pl.load(
                                    a,
                                    xr,
                                    [line, 0, (count * length + c0) * 2],
                                    order=[1, 2],
                                )
                                i64_scan(a, b, cl, ch, 1, cv, 1, 248, 2)
                                pl.store(
                                    yr,
                                    b,
                                    [line, 0, (count * length + c0) * 2],
                                    order=[1, 2],
                                )
                else:
                    columns = (tiling.inner + 63) // 64
                    jobs = tiling.outer * columns
                    xv = pl.make_tensor(
                        x,
                        [tiling.outer, tiling.red, tiling.inner * 2],
                        dtype=pl.DT_UINT32,
                    )
                    yv = pl.make_tensor(
                        y,
                        [tiling.outer, tiling.red, tiling.inner * 2],
                        dtype=pl.DT_UINT32,
                    )
                    if cores >= jobs:
                        parts = cores // jobs
                        group = core // parts
                        part = core % parts
                        chunk = (tiling.red + parts - 1) // parts
                        n = pl.min(chunk, tiling.red - part * chunk)
                        outer = group // columns
                        col0 = group % columns * 64
                        cols = pl.min(64, tiling.inner - col0)
                        if group < jobs:
                            i64_init(cl, ch)
                            for k in pl.range((n + 123) // 124):
                                c0 = (
                                    pl.max(0, n - (k + 1) * 124)
                                    if Reverse == 1
                                    else k * 124
                                )
                                rows = pl.min(124, n - k * 124)
                                a = iag.next()
                                b = oag.current()
                                pl.set_validshape(a, [rows, cols * 2])
                                pl.set_validshape(b, [rows, cols * 2])
                                pl.load(
                                    a,
                                    xv,
                                    [outer, part * chunk + c0, col0 * 2],
                                    order=[1, 2],
                                )
                                i64_scan(a, b, cl, ch, cols, rows, 0, 2, 128)
                            pl.store(ws, cl, [core, 0])
                            pl.store(ws, ch, [core, 64])
                        pl.system.bar_all()
                        pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
                        if group < jobs:
                            pl.set_validshape(table, [cores, 128])
                            pl.load(table, ws, [0, 0])
                            i64_global_strided(table, cl, ch, group, parts, part, cols)
                            for k in pl.range((n + 123) // 124):
                                c0 = (
                                    pl.max(0, n - (k + 1) * 124)
                                    if Reverse == 1
                                    else k * 124
                                )
                                rows = pl.min(124, n - k * 124)
                                a = iag.next()
                                b = oag.next()
                                pl.set_validshape(a, [rows, cols * 2])
                                pl.set_validshape(b, [rows, cols * 2])
                                pl.load(
                                    a,
                                    xv,
                                    [outer, part * chunk + c0, col0 * 2],
                                    order=[1, 2],
                                )
                                i64_scan(a, b, cl, ch, cols, rows, 1, 2, 128)
                                pl.store(
                                    yv,
                                    b,
                                    [outer, part * chunk + c0, col0 * 2],
                                    order=[1, 2],
                                )
                    else:
                        for group in pl.range(core, jobs, cores):
                            outer = group // columns
                            col0 = group % columns * 64
                            cols = pl.min(64, tiling.inner - col0)
                            i64_init(cl, ch)
                            for k in pl.range((tiling.red + 123) // 124):
                                c0 = (
                                    pl.max(0, tiling.red - (k + 1) * 124)
                                    if Reverse == 1
                                    else k * 124
                                )
                                rows = pl.min(124, tiling.red - k * 124)
                                a = iag.next()
                                b = oag.next()
                                pl.set_validshape(a, [rows, cols * 2])
                                pl.set_validshape(b, [rows, cols * 2])
                                pl.load(a, xv, [outer, c0, col0 * 2], order=[1, 2])
                                i64_scan(a, b, cl, ch, cols, rows, 1, 2, 128)
                                pl.store(yv, b, [outer, c0, col0 * 2], order=[1, 2])
    elif Seg == 1 and (DtypeClass == 1 or DtypeClass == 2):
        wdt = pl.DT_FP16 if DtypeClass == 1 else pl.DT_BF16
        tt = pl.TileType(
            shape=[1, 16384],
            dtype=wdt,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        vt = pl.TileType(shape=[1, 128], dtype=wdt, target_memory=pl.MemorySpace.Vec)
        st = pl.TileType(
            shape=[1, 128], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec
        )
        wt = pl.TileType(
            shape=[128, 16],
            dtype=pl.DT_UINT16,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        ig = pl.make_tile_group(type=tt, addrs=[0, 32768], mutex_ids=[0, 1])
        og = pl.make_tile_group(type=tt, addrs=[65536, 98304], mutex_ids=[2, 3])
        cg = pl.make_tile_group(type=vt, addrs=[131072], mutex_ids=[4])
        sg = pl.make_tile_group(type=st, addrs=[131328], mutex_ids=[5])
        wg = pl.make_tile_group(type=wt, addrs=[131584], mutex_ids=[6])
        # Only 16 words per core are needed in GM; keep a full register in UB.
        store_flags = pl.reinterpret(sg, shape=[1, 16])
        with pl.section_vector():
            core = pl.get_block_idx()
            cores = pl.get_block_num()
            chunk = (tiling.red + cores - 1) // cores
            n = pl.min(chunk, tiling.red - core * chunk)
            xv = pl.make_tensor(x, [1, tiling.red], dtype=wdt)
            yv = pl.make_tensor(y, [1, tiling.red], dtype=wdt)
            ws = pl.make_tensor(workspace, [cores, 16], dtype=pl.DT_UINT16)
            status = sg.current()
            carry = cg.current()
            table = wg.current()
            native_half_flag_init(status)
            for off in pl.range(0, n, 16384):
                count = pl.min(16384, n - off)
                a = ig.next()
                pl.set_validshape(a, [1, count])
                pl.load(a, xv, [0, core * chunk + off])
                native_half_identity(a, status, count)
            flags = store_flags.current()
            pl.store(ws, flags, [core, 0])
            pl.system.bar_all()
            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
            pl.set_validshape(table, [cores, 16])
            pl.load(table, ws, [0, 0])
            native_half_global_flag(table, status, cores)
            changed = pl.getval(status, 0)
            if changed == 0:
                for off in pl.range(0, n, 16384):
                    count = pl.min(16384, n - off)
                    b = og.next()
                    pl.set_validshape(b, [1, count])
                    native_half_ones(b, count)
                    pl.store(yv, b, [0, core * chunk + off])
            else:
                # All cores finish reading the identity table before reusing GM.
                pl.system.bar_all()
                pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
                # Use the same local scan in both passes. Guessed seeds are
                # accepted only after an exact check of every segment boundary.
                failed = changed
                if tiling.red >= 524288:
                    span = ((tiling.red + cores * 128 - 1) // (cores * 128)) * 128
                    parts = (tiling.red + span - 1) // span
                    for phase in pl.range(2):
                        if phase == 0:
                            # Redundant bounded history only proposes a seed;
                            # its correctness is verified after the final scan.
                            end = pl.min(tiling.red, core * span)
                            length = pl.min(end, 262144)
                            logical_start = end - length
                            init_carry(carry)
                        else:
                            logical_start = core * span
                            length = pl.max(0, pl.min(span, tiling.red - logical_start))
                            rounded_segment_state(carry, table, status, core, 1)
                        start = (
                            tiling.red - logical_start - length
                            if Reverse == 1
                            else logical_start
                        )
                        for block in pl.range((length + 16383) // 16384):
                            off = (
                                ((length + 16383) // 16384 - 1 - block) * 16384
                                if Reverse == 1
                                else block * 16384
                            )
                            count = pl.min(16384, length - off)
                            a = ig.next()
                            b = og.next()
                            pl.set_validshape(a, [1, count])
                            pl.set_validshape(b, [1, count])
                            pl.load(a, xv, [0, start + off])
                            if phase == 0:
                                native_half_serial(a, b, carry, count, 0)
                            else:
                                native_half_serial(a, b, carry, count, 1)
                                pl.store(yv, b, [0, start + off])
                        if phase == 0:
                            rounded_segment_state(carry, table, status, core, 0)
                        elif core < parts - 1:
                            rounded_segment_state(carry, table, status, core, 2)
                        else:
                            native_half_flag_init(status)
                        flags = store_flags.current()
                        pl.store(ws, flags, [core, 0])
                        pl.system.bar_all()
                        pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
                        pl.load(table, ws, [0, 0])
                        # Inactive/fast cores must not overwrite a table row
                        # until every reader has its private UB copy.
                        pl.system.bar_all()
                        pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
                    native_half_global_flag(table, status, cores)
                    failed = pl.getval(status, 0)
                if failed != 0 and core == 0:
                    init_carry(carry)
                    for block in pl.range((tiling.red + 16383) // 16384):
                        off = (
                            ((tiling.red + 16383) // 16384 - 1 - block) * 16384
                            if Reverse == 1
                            else block * 16384
                        )
                        count = pl.min(16384, tiling.red - off)
                        a = ig.next()
                        b = og.next()
                        pl.set_validshape(a, [1, count])
                        pl.set_validshape(b, [1, count])
                        pl.load(a, xv, [0, off])
                        native_half_serial(a, b, carry, count, 1)
                        pl.store(yv, b, [0, off])
    elif Seg == 3:
        # Split long strided scans along the reduction axis when columns alone
        # cannot occupy all AIVs. Every launched core participates in the barrier.
        wdt = pl.DT_INT32 if DtypeClass == 3 else pl.DT_FP32
        tt = pl.TileType(
            shape=[120, 64],
            dtype=wdt,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        vt = pl.TileType(shape=[1, 64], dtype=wdt, target_memory=pl.MemorySpace.Vec)
        wt = pl.TileType(
            shape=[256, 64],
            dtype=wdt,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        ig = pl.make_tile_group(type=tt, addrs=[0, 30720], mutex_ids=[0, 1])
        og = pl.make_tile_group(type=tt, addrs=[61440, 92160], mutex_ids=[2, 3])
        cg = pl.make_tile_group(type=vt, addrs=[122880], mutex_ids=[4])
        hg = pl.make_tile_group(type=vt, addrs=[123136], mutex_ids=[5])
        wg = pl.make_tile_group(type=wt, addrs=[123392], mutex_ids=[6])
        with pl.section_vector():
            core = pl.get_block_idx()
            cores = pl.get_block_num()
            columns = (tiling.inner + 63) // 64
            jobs = tiling.outer * columns
            xv = pl.make_tensor(x, [tiling.outer, tiling.red, tiling.inner], dtype=wdt)
            yv = pl.make_tensor(y, [tiling.outer, tiling.red, tiling.inner], dtype=wdt)
            carry = cg.current()
            health = hg.current()
            table = wg.current()
            if cores >= jobs:
                parts = cores // jobs
                group = core // parts
                part = core % parts
                chunk = (tiling.red + parts - 1) // parts
                start = part * chunk
                n = pl.min(chunk, tiling.red - start)
                outer = group // columns
                col0 = (group % columns) * 64
                cols = pl.min(64, tiling.inner - col0)
                ws = pl.make_tensor(workspace, [cores * 2, 64], dtype=wdt)
                if group < jobs:
                    init_carry(carry)
                    init_carry(health)
                    for k in pl.range((n + 119) // 120):
                        c0 = pl.max(0, n - (k + 1) * 120) if Reverse == 1 else k * 120
                        rows = pl.min(120, n - k * 120)
                        a = ig.next()
                        pl.set_validshape(a, [rows, cols])
                        pl.load(a, xv, [outer, start + c0, col0], order=[1, 2])
                        strided_totals(a, carry, health, rows, cols)
                    pl.store(ws, carry, [core * 2, 0])
                    pl.store(ws, health, [core * 2 + 1, 0])
                pl.system.bar_all()
                pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
                if group < jobs:
                    pl.set_validshape(table, [cores * 2, 64])
                    pl.load(table, ws, [0, 0])
                    strided_seed(table, carry, health, group, parts, part, cols)
                    safe = pl.getval(health, 0)
                    if safe != 0:
                        for k in pl.range((n + 119) // 120):
                            c0 = (
                                pl.max(0, n - (k + 1) * 120)
                                if Reverse == 1
                                else k * 120
                            )
                            rows = pl.min(120, n - k * 120)
                            a = ig.next()
                            b = og.next()
                            pl.set_validshape(a, [rows, cols])
                            pl.set_validshape(b, [rows, cols])
                            pl.load(a, xv, [outer, start + c0, col0], order=[1, 2])
                            scan_a(a, b, carry, rows, cols)
                            pl.store(yv, b, [outer, start + c0, col0], order=[1, 2])
                    elif part == 0:
                        init_carry(carry)
                        for k in pl.range((tiling.red + 119) // 120):
                            c0 = (
                                pl.max(0, tiling.red - (k + 1) * 120)
                                if Reverse == 1
                                else k * 120
                            )
                            rows = pl.min(120, tiling.red - k * 120)
                            a = ig.next()
                            b = og.next()
                            pl.set_validshape(a, [rows, cols])
                            pl.set_validshape(b, [rows, cols])
                            pl.load(a, xv, [outer, c0, col0], order=[1, 2])
                            scan_a(a, b, carry, rows, cols)
                            pl.store(yv, b, [outer, c0, col0], order=[1, 2])
            else:
                # A runtime stream limit can reduce cores below the column jobs.
                for group in pl.range(core, jobs, cores):
                    outer = group // columns
                    col0 = (group % columns) * 64
                    cols = pl.min(64, tiling.inner - col0)
                    init_carry(carry)
                    for k in pl.range((tiling.red + 119) // 120):
                        c0 = (
                            pl.max(0, tiling.red - (k + 1) * 120)
                            if Reverse == 1
                            else k * 120
                        )
                        rows = pl.min(120, tiling.red - k * 120)
                        a = ig.next()
                        b = og.next()
                        pl.set_validshape(a, [rows, cols])
                        pl.set_validshape(b, [rows, cols])
                        pl.load(a, xv, [outer, c0, col0], order=[1, 2])
                        scan_a(a, b, carry, rows, cols)
                        pl.store(yv, b, [outer, c0, col0], order=[1, 2])
    elif Seg == 2:
        # All requested AIVs participate in one barrier. Positive finite partials
        # permit an absorbing +0 tail; every rejected range uses the serial path.
        # Chunk seeds let phase two distribute the nonzero work across all cores.
        wdt = pl.DT_INT32 if DtypeClass == 3 else pl.DT_FP32
        tt = pl.TileType(
            shape=[64, 120],
            dtype=wdt,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        vt = pl.TileType(shape=[1, 64], dtype=wdt, target_memory=pl.MemorySpace.Vec)
        wt = pl.TileType(
            shape=[128, 64],
            dtype=wdt,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        ig = pl.make_tile_group(type=tt, addrs=[0, 30720], mutex_ids=[0, 1])
        og = pl.make_tile_group(type=tt, addrs=[61440, 92160], mutex_ids=[2, 3])
        cg = pl.make_tile_group(type=vt, addrs=[122880], mutex_ids=[4])
        pg = pl.make_tile_group(type=vt, addrs=[123136], mutex_ids=[5])
        rg = pl.make_tile_group(type=vt, addrs=[123392], mutex_ids=[6])
        hg = pl.make_tile_group(type=vt, addrs=[123648], mutex_ids=[7])
        sg = pl.make_tile_group(type=vt, addrs=[123904], mutex_ids=[8])
        wg = pl.make_tile_group(type=wt, addrs=[124160], mutex_ids=[9])
        zt = pl.TileType(
            shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
        )
        zg = pl.make_tile_group(type=zt, addrs=[156928], mutex_ids=[10])
        flat_og = pl.reinterpret(og, shape=[1, 7680])
        with pl.section_vector():
            cutoff = zg.current()
            core = pl.get_block_idx()
            cores = pl.get_block_num()
            chunk = ((tiling.red + cores * 512 - 1) // (cores * 512)) * 512
            # Alignment may exhaust the input before the final core on short
            # ragged lines. Use an unaligned balanced split in that case.
            if chunk * (cores - 1) >= tiling.red:
                chunk = (tiling.red + cores - 1) // cores
            n = pl.min(chunk, tiling.red - core * chunk)
            seglen = (n + 63) // 64
            count = n // seglen
            rem = n - count * seglen
            xv = pl.make_tensor(x, [cores, 64, seglen], [chunk, seglen, 1], dtype=wdt)
            yv = pl.make_tensor(y, [cores, 64, seglen], [chunk, seglen, 1], dtype=wdt)
            xr = pl.make_tensor(x, [cores, 1, chunk], [chunk, chunk, 1], dtype=wdt)
            yr = pl.make_tensor(y, [cores, 1, chunk], [chunk, chunk, 1], dtype=wdt)
            nt = ((chunk + 63) // 64 + 119) // 120
            ws = pl.make_tensor(workspace, [cores, nt + 2, 64], dtype=wdt)
            carry = cg.current()
            pref = pg.current()
            rag = rg.current()
            health = hg.current()
            summary = sg.current()
            table = wg.current()
            init_carry(carry)
            init_carry(rag)
            init_carry(health)
            for k in pl.range(0, (seglen + 119) // 120):
                c0 = pl.max(0, seglen - (k + 1) * 120) if Reverse == 1 else k * 120
                pl.store(ws, carry, [core, k + 1, 0], order=[0, 2])
                cv = pl.min(120, seglen - k * 120)
                a = ig.next()
                pl.set_validshape(a, [count, cv])
                pl.load(a, xv, [core, 0, c0], order=[1, 2])
                scan_seg_totals(a, carry, health, count, cv, PAR_PITCH)
            for k in pl.range(0, (rem + 119) // 120):
                c0 = pl.max(0, rem - (k + 1) * 120) if Reverse == 1 else k * 120
                cv = pl.min(120, rem - k * 120)
                a = ig.next()
                pl.set_validshape(a, [1, cv])
                pl.load(a, xr, [core, 0, count * seglen + c0], order=[1, 2])
                scan_seg_totals(a, rag, health, 1, cv, PAR_PITCH)
            seg_prefix(carry, pref, rag, count, rem)
            if DtypeClass != 3:
                check_guard(health, pref, count, rem)
            pl.store(ws, pref, [core, nt + 1, 0], order=[0, 2])
            parallel_summarize(summary, carry, pref, rag, health, count)
            pl.store(ws, summary, [core, 0, 0], order=[0, 2])
            pl.system.bar_all()
            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)
            pl.set_validshape(table, [cores, 64])
            pl.load(table, ws, [0, 0, 0], order=[0, 2])
            parallel_global_seed(table, pref, rag, health, cutoff, cores, core)
            safe = pl.getval(health, 0)
            if safe != 0:
                zero_begin = pl.getval(cutoff, 0)
                for job in pl.range(core, zero_begin * nt, cores):
                    owner = cores - 1 - job // nt if Reverse == 1 else job // nt
                    k = job % nt
                    owner_n = pl.min(chunk, tiling.red - owner * chunk)
                    owner_len = (owner_n + 63) // 64
                    owner_count = owner_n // owner_len
                    c0 = (
                        pl.max(0, owner_len - (k + 1) * 120)
                        if Reverse == 1
                        else k * 120
                    )
                    if k * 120 < owner_len:
                        cv = pl.min(120, owner_len - k * 120)
                        ox = pl.make_tensor(
                            x, [cores, 64, owner_len], [chunk, owner_len, 1], dtype=wdt
                        )
                        oy = pl.make_tensor(
                            y, [cores, 64, owner_len], [chunk, owner_len, 1], dtype=wdt
                        )
                        largest = pl.getval(table, owner * 64)
                        b = og.next()
                        pl.set_validshape(b, [owner_count, cv])
                        pl.load(carry, ws, [owner, k + 1, 0], order=[0, 2])
                        pl.load(pref, ws, [owner, nt + 1, 0], order=[0, 2])
                        parallel_combine_chunk_seed(carry, pref, largest, owner_count)
                        a = ig.next()
                        pl.set_validshape(a, [owner_count, cv])
                        pl.load(a, ox, [owner, 0, c0], order=[1, 2])
                        scan_b(a, b, carry, owner_count, cv, PAR_PITCH)
                        pl.store(oy, b, [owner, 0, c0], order=[1, 2])
                zero_buffers = 0
                flat_y = pl.make_tensor(y, [1, tiling.red], dtype=wdt)
                zero_start = 0 if Reverse == 1 else zero_begin * chunk
                zero_end = (cores - zero_begin) * chunk if Reverse == 1 else tiling.red
                for offset in pl.range(
                    zero_start + core * 7680, zero_end, cores * 7680
                ):
                    b = flat_og.next()
                    if zero_buffers < 2:
                        parallel_zero_chunk(b)
                        zero_buffers = zero_buffers + 1
                    cv = pl.min(7680, zero_end - offset)
                    pl.set_validshape(b, [1, cv])
                    pl.store(flat_y, b, [0, offset])
                if rem > 0 and (
                    (core >= cores - zero_begin)
                    if Reverse == 1
                    else (core < zero_begin)
                ):
                    core_seed = pl.getval(table, core * 64)
                    if Reverse == 1:
                        parallel_set_carry(carry, core_seed)
                    else:
                        pl.load(pref, ws, [core, nt + 1, 0], order=[0, 2])
                        init_carry(carry)
                        parallel_combine_chunk_seed(carry, pref, core_seed, count + 1)
                        pref_to_carry(carry, pref, count + 1)
                        ragged_carry_init(pref, carry, count)
                    for k in pl.range(0, (rem + 119) // 120):
                        c0 = pl.max(0, rem - (k + 1) * 120) if Reverse == 1 else k * 120
                        cv = pl.min(120, rem - k * 120)
                        a = ig.next()
                        b = og.next()
                        pl.set_validshape(a, [1, cv])
                        pl.set_validshape(b, [1, cv])
                        pl.load(a, xr, [core, 0, count * seglen + c0], order=[1, 2])
                        scan_b(a, b, carry, 1, cv, PAR_PITCH)
                        pl.store(yr, b, [core, 0, count * seglen + c0], order=[1, 2])
            else:
                if core == 0:
                    fullx = pl.make_tensor(x, [1, 1, tiling.red], dtype=wdt)
                    fully = pl.make_tensor(y, [1, 1, tiling.red], dtype=wdt)
                    init_carry(carry)
                    for k in pl.range(0, (tiling.red + 119) // 120):
                        c0 = (
                            pl.max(0, tiling.red - (k + 1) * 120)
                            if Reverse == 1
                            else k * 120
                        )
                        cv = pl.min(120, tiling.red - k * 120)
                        a = ig.next()
                        b = og.next()
                        pl.set_validshape(a, [1, cv])
                        pl.set_validshape(b, [1, cv])
                        pl.load(a, fullx, [0, 0, c0], order=[1, 2])
                        scan_b(a, b, carry, 1, cv, PAR_PITCH)
                        pl.store(fully, b, [0, 0, c0], order=[1, 2])
    else:
        # Physical layout depends on element width, not separate scan algorithms.
        if DtypeClass == 0 or DtypeClass == 3:
            io_dt = pl.DT_FP32 if DtypeClass == 0 else pl.DT_INT32
            esize = 4
            wa = 64
            wb = 440
        elif DtypeClass == 1 or DtypeClass == 2:
            io_dt = pl.DT_FP16 if DtypeClass == 1 else pl.DT_BF16
            esize = 2
            wa = 128
            wb = 432
        else:
            io_dt = pl.DT_UINT8
            esize = 1
            wa = 128
            wb = 256
        ra = 64
        rows_b = wa
        wp = wb
        work_dt = io_dt
        if Dataflow == 0:
            # ================================================================
            #  Dataflow A — scan axis strided (inner > 1), lanes = inner chunks
            # ================================================================
            x2d = pl.make_tensor(
                x,
                [tiling.outer * tiling.red, tiling.inner],
                [tiling.inner, 1],
                dtype=io_dt,
            )
            y2d = pl.make_tensor(
                y,
                [tiling.outer * tiling.red, tiling.inner],
                [tiling.inner, 1],
                dtype=io_dt,
            )

            slot = ra * wa * esize
            in_addrs = [0, slot]
            out_addrs = [2 * slot, 3 * slot]
            carry_addrs = [4 * slot]

            tt = pl.TileType(
                shape=[ra, wa],
                dtype=io_dt,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            )
            in_group = pl.make_tile_group(type=tt, addrs=in_addrs, mutex_ids=[0, 1])
            out_group = pl.make_tile_group(type=tt, addrs=out_addrs, mutex_ids=[2, 3])
            if DtypeClass == 0:
                carry_tt = pl.TileType(
                    shape=[1, wa], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                )
            elif DtypeClass == 1:
                carry_tt = pl.TileType(
                    shape=[1, wa], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec
                )
            elif DtypeClass == 2:
                carry_tt = pl.TileType(
                    shape=[1, wa], dtype=pl.DT_BF16, target_memory=pl.MemorySpace.Vec
                )
            elif DtypeClass == 3:
                carry_tt = pl.TileType(
                    shape=[1, wa], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
                )
            else:
                carry_tt = pl.TileType(
                    shape=[1, wa], dtype=pl.DT_UINT16, target_memory=pl.MemorySpace.Vec
                )
            carry_group = pl.make_tile_group(
                type=carry_tt, addrs=carry_addrs, mutex_ids=[4]
            )

            with pl.section_vector():
                core_id = pl.get_block_idx()
                core_num = pl.get_block_num()
                col_job = wa
                c_chunks = (tiling.inner + col_job - 1) // col_job
                jobs = tiling.outer * c_chunks
                carry_tile = carry_group.current()
                for job in pl.range(core_id, jobs, core_num):
                    o = job // c_chunks
                    c0 = (job % c_chunks) * col_job
                    wv = pl.min(col_job, tiling.inner - c0)
                    row0 = o * tiling.red
                    init_carry(carry_tile)
                    # 统一的块索引循环：reverse时块序倒排（尾块先fold，carry自轴向尾部进入）
                    nblocks = (tiling.red + ra - 1) // ra
                    for k in pl.range(0, nblocks, 1):
                        if Reverse == 1:
                            r0 = (nblocks - 1 - k) * ra
                        else:
                            r0 = k * ra
                        rv = pl.min(ra, tiling.red - r0)
                        in_slot = in_group.next()
                        out_slot = out_group.next()
                        pl.set_validshape(in_slot, [rv, wv])
                        pl.set_validshape(out_slot, [rv, wv])
                        pl.load(in_slot, x2d, [row0 + r0, c0])
                        scan_a(in_slot, out_slot, carry_tile, rv, wv)
                        pl.store(y2d, out_slot, [row0 + r0, c0])
        else:
            # ================================================================
            #  Dataflow B — scan axis contiguous (inner == 1), rows on lanes
            # ================================================================
            if Seg == 1:
                # ------------------------------------------------------------
                #  Segmented striped scan — one line per job, lanes = segments.
                #  View [outer, SEG_S, seg_len] with strides [red, seg_len, 1]:
                #  element (l, s, c) = x[l*red + s*seg_len + c]; the tile's row
                #  axis is the segment (stride seg_len, legal strided DMA) and its
                #  lane/pitch axis is c (stride 1, contiguous), so a plain ND load
                #  with order=[1, 2] fills tile row s / column c correctly and
                #  scan_b's lane-indexed gather drives the per-segment folds.
                #  Pass 1 folds segment totals (ragged tail total into lane s_eff),
                #  seg_prefix builds per-segment prefix/suffix seeds, pass 2
                #  re-folds every segment seeded with its seed; the ragged tail
                #  folds serially on lane 0 seeded from pref[s_eff]. s_eff is
                #  peeled to <= SEG_S-1 so lane s_eff always exists inside the
                #  [1, SEG_S] carry/pref tiles.
                # ------------------------------------------------------------
                seg_len = (tiling.red + SEG_S - 1) // SEG_S
                s_eff = (
                    tiling.red // seg_len
                )  # == SEG_S only when red % seg_len == 0 (no ragged tail)
                rem = (
                    tiling.red - s_eff * seg_len
                )  # 0 -> no ragged pass at all (full S lanes both passes)
                rag_base = s_eff * seg_len

                # striped (segments on rows) and ragged-tail (single row) views
                xv = pl.make_tensor(
                    x,
                    [tiling.outer, SEG_S, seg_len],
                    [tiling.red, seg_len, 1],
                    dtype=io_dt,
                )
                yv = pl.make_tensor(
                    y,
                    [tiling.outer, SEG_S, seg_len],
                    [tiling.red, seg_len, 1],
                    dtype=io_dt,
                )
                xr = pl.make_tensor(
                    x,
                    [tiling.outer, 1, tiling.red],
                    [tiling.red, tiling.red, 1],
                    dtype=io_dt,
                )
                yr = pl.make_tensor(
                    y,
                    [tiling.outer, 1, tiling.red],
                    [tiling.red, tiling.red, 1],
                    dtype=io_dt,
                )

                seg_slot = SEG_S * SEG_PITCH * esize
                seg_tt = pl.TileType(
                    shape=[SEG_S, SEG_PITCH],
                    dtype=work_dt,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                )
                in_group = pl.make_tile_group(
                    type=seg_tt, addrs=[0, seg_slot], mutex_ids=[0, 1]
                )
                out_group = pl.make_tile_group(
                    type=seg_tt, addrs=[2 * seg_slot, 3 * seg_slot], mutex_ids=[2, 3]
                )
                if DtypeClass == 0:
                    seg_carry_dt = pl.DT_FP32
                else:
                    seg_carry_dt = pl.DT_INT32
                vec_tt = pl.TileType(
                    shape=[1, SEG_S],
                    dtype=seg_carry_dt,
                    target_memory=pl.MemorySpace.Vec,
                )
                carry_group = pl.make_tile_group(
                    type=vec_tt, addrs=[4 * seg_slot], mutex_ids=[4]
                )
                pref_group = pl.make_tile_group(
                    type=vec_tt, addrs=[4 * seg_slot + seg_slot // 8], mutex_ids=[5]
                )
                carryr_group = pl.make_tile_group(
                    type=vec_tt, addrs=[4 * seg_slot + seg_slot // 4], mutex_ids=[6]
                )
                guard_tt = pl.TileType(
                    shape=[1, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                )
                guard_group = pl.make_tile_group(
                    type=guard_tt, addrs=[4 * seg_slot + 256], mutex_ids=[9]
                )

                with pl.section_vector():
                    core_id = pl.get_block_idx()
                    core_num = pl.get_block_num()
                    carry_tile = carry_group.current()
                    pref_tile = pref_group.current()
                    carryr_tile = carryr_group.current()
                    guard_tile = guard_group.current()
                    nch = (seg_len + SEG_PITCH - 1) // SEG_PITCH
                    nch_r = (rem + SEG_PITCH - 1) // SEG_PITCH

                    for line in pl.range(core_id, tiling.outer, core_num):
                        # ---- pass 1a: striped segment totals in scan order ----
                        init_carry(carry_tile)
                        init_guard(guard_tile)
                        for k in pl.range(0, nch, 1):
                            c0 = (
                                (nch - 1 - k) * SEG_PITCH
                                if Reverse == 1
                                else k * SEG_PITCH
                            )
                            cv = pl.min(SEG_PITCH, seg_len - c0)
                            in_slot = in_group.next()
                            pl.set_validshape(in_slot, [s_eff, cv])
                            pl.load(in_slot, xv, [line, 0, c0], order=[1, 2])
                            scan_seg_totals(
                                in_slot, carry_tile, guard_tile, s_eff, cv, SEG_PITCH
                            )
                        # ---- pass 1b: ragged tail total into carry lane s_eff ----
                        init_carry(carryr_tile)
                        for k in pl.range(0, nch_r, 1):
                            c0 = (
                                (nch_r - 1 - k) * SEG_PITCH
                                if Reverse == 1
                                else k * SEG_PITCH
                            )
                            cv = pl.min(SEG_PITCH, rem - c0)
                            in_slot = in_group.next()
                            pl.set_validshape(in_slot, [1, cv])
                            pl.load(in_slot, xr, [line, 0, rag_base + c0], order=[1, 2])
                            scan_seg_totals(
                                in_slot, carryr_tile, guard_tile, 1, cv, SEG_PITCH
                            )
                        # ---- per-segment prefix/suffix seeds ----
                        seg_prefix(carry_tile, pref_tile, carryr_tile, s_eff, rem)
                        use_segmented = 1
                        if DtypeClass != 3:
                            check_guard(guard_tile, pref_tile, s_eff, rem)
                            use_segmented = pl.getval(guard_tile, 0)
                        if use_segmented != 0:
                            # ---- pass 2a: striped final folds, each lane seeded with its
                            # prefix/suffix (reverse walks chunks and columns backwards) ----
                            pref_to_carry(pref_tile, carry_tile, s_eff)
                            for k in pl.range(0, nch, 1):
                                if Reverse == 1:
                                    c0 = (nch - 1 - k) * SEG_PITCH
                                else:
                                    c0 = k * SEG_PITCH
                                cv = pl.min(SEG_PITCH, seg_len - c0)
                                in_slot = in_group.next()
                                out_slot = out_group.next()
                                pl.set_validshape(in_slot, [s_eff, cv])
                                pl.set_validshape(out_slot, [s_eff, cv])
                                pl.load(in_slot, xv, [line, 0, c0], order=[1, 2])
                                scan_b(
                                    in_slot, out_slot, carry_tile, s_eff, cv, SEG_PITCH
                                )
                                pl.store(yv, out_slot, [line, 0, c0], order=[1, 2])
                            # ---- pass 2b: ragged tail, serial fold on lane 0 seeded from
                            # pref[s_eff] (product of all segments fwd / identity rev) ----
                            if rem > 0:
                                ragged_carry_init(pref_tile, carry_tile, s_eff)
                                for k in pl.range(0, nch_r, 1):
                                    if Reverse == 1:
                                        c0 = (nch_r - 1 - k) * SEG_PITCH
                                    else:
                                        c0 = k * SEG_PITCH
                                    cv = pl.min(SEG_PITCH, rem - c0)
                                    in_slot = in_group.next()
                                    out_slot = out_group.next()
                                    pl.set_validshape(in_slot, [1, cv])
                                    pl.set_validshape(out_slot, [1, cv])
                                    pl.load(
                                        in_slot,
                                        xr,
                                        [line, 0, rag_base + c0],
                                        order=[1, 2],
                                    )
                                    scan_b(
                                        in_slot, out_slot, carry_tile, 1, cv, SEG_PITCH
                                    )
                                    pl.store(
                                        yr,
                                        out_slot,
                                        [line, 0, rag_base + c0],
                                        order=[1, 2],
                                    )
                        else:
                            init_carry(carry_tile)
                            serial_chunks = (tiling.red + SEG_PITCH - 1) // SEG_PITCH
                            for k in pl.range(serial_chunks):
                                c0 = (
                                    (serial_chunks - 1 - k) * SEG_PITCH
                                    if Reverse == 1
                                    else k * SEG_PITCH
                                )
                                cv = pl.min(SEG_PITCH, tiling.red - c0)
                                in_slot = in_group.next()
                                out_slot = out_group.next()
                                pl.set_validshape(in_slot, [1, cv])
                                pl.set_validshape(out_slot, [1, cv])
                                pl.load(in_slot, xr, [line, 0, c0], order=[1, 2])
                                scan_b(in_slot, out_slot, carry_tile, 1, cv, SEG_PITCH)
                                pl.store(yr, out_slot, [line, 0, c0], order=[1, 2])
            else:
                x2d = pl.make_tensor(
                    x, [tiling.outer, tiling.red], [tiling.red, 1], dtype=io_dt
                )
                y2d = pl.make_tensor(
                    y, [tiling.outer, tiling.red], [tiling.red, 1], dtype=io_dt
                )

                if DtypeClass == 4 or DtypeClass == 5:
                    # native u8 tiles (pitch 256) + u16 work tiles (pitch 272, gather-conflict free);
                    # widen_8b/narrow_8b bridge them with UNPK_B8/PACK_B16 register round trips.
                    nat_slot = rows_b * wp * esize
                    work_slot = rows_b * 272 * 2
                    nat_in = 0
                    nat_out = nat_in + nat_slot
                    work_in = nat_out + nat_slot
                    work_out = work_in + work_slot
                    carry_a = work_out + work_slot
                    nat_tt = pl.TileType(
                        shape=[rows_b, wp],
                        dtype=pl.DT_UINT8,
                        target_memory=pl.MemorySpace.Vec,
                        valid_shape=[-1, -1],
                    )
                    work_tt = pl.TileType(
                        shape=[rows_b, 272],
                        dtype=pl.DT_UINT16,
                        target_memory=pl.MemorySpace.Vec,
                    )
                    in_group = pl.make_tile_group(
                        type=nat_tt, addrs=[nat_in], mutex_ids=[0]
                    )
                    out_group = pl.make_tile_group(
                        type=nat_tt, addrs=[nat_out], mutex_ids=[1]
                    )
                    win_group = pl.make_tile_group(
                        type=work_tt, addrs=[work_in], mutex_ids=[2]
                    )
                    wout_group = pl.make_tile_group(
                        type=work_tt, addrs=[work_out], mutex_ids=[3]
                    )
                    carry_tt = pl.TileType(
                        shape=[1, rows_b],
                        dtype=pl.DT_UINT16,
                        target_memory=pl.MemorySpace.Vec,
                    )
                    carry_group = pl.make_tile_group(
                        type=carry_tt, addrs=[carry_a], mutex_ids=[4]
                    )
                else:
                    slot = rows_b * wp * esize
                    in_addrs = [0]
                    out_addrs = [slot]
                    carry_addrs = [2 * slot]
                    tt = pl.TileType(
                        shape=[rows_b, wp],
                        dtype=work_dt,
                        target_memory=pl.MemorySpace.Vec,
                        valid_shape=[-1, -1],
                    )
                    in_group = pl.make_tile_group(
                        type=tt, addrs=in_addrs, mutex_ids=[0]
                    )
                    out_group = pl.make_tile_group(
                        type=tt, addrs=out_addrs, mutex_ids=[1]
                    )
                    if DtypeClass == 0:
                        carry_tt = pl.TileType(
                            shape=[1, rows_b],
                            dtype=pl.DT_FP32,
                            target_memory=pl.MemorySpace.Vec,
                        )
                    elif DtypeClass == 1:
                        carry_tt = pl.TileType(
                            shape=[1, rows_b],
                            dtype=pl.DT_FP16,
                            target_memory=pl.MemorySpace.Vec,
                        )
                    elif DtypeClass == 2:
                        carry_tt = pl.TileType(
                            shape=[1, rows_b],
                            dtype=pl.DT_BF16,
                            target_memory=pl.MemorySpace.Vec,
                        )
                    else:
                        carry_tt = pl.TileType(
                            shape=[1, rows_b],
                            dtype=pl.DT_INT32,
                            target_memory=pl.MemorySpace.Vec,
                        )
                    carry_group = pl.make_tile_group(
                        type=carry_tt, addrs=carry_addrs, mutex_ids=[4]
                    )

                if DtypeClass == 1 or DtypeClass == 2:
                    status_tt = pl.TileType(
                        shape=[1, 128],
                        dtype=pl.DT_UINT16,
                        target_memory=pl.MemorySpace.Vec,
                    )
                    status_group = pl.make_tile_group(
                        type=status_tt, addrs=[2 * slot + 256], mutex_ids=[5]
                    )

                with pl.section_vector():
                    core_id = pl.get_block_idx()
                    core_num = pl.get_block_num()
                    rows_job = pl.min(rows_b, (tiling.outer + core_num - 1) // core_num)
                    rows_job = pl.max(rows_job, 1)
                    row_blocks = (tiling.outer + rows_job - 1) // rows_job
                    carry_tile = carry_group.current()
                    for rb in pl.range(core_id, row_blocks, core_num):
                        r0 = rb * rows_job
                        rv = pl.min(rows_job, tiling.outer - r0)
                        init_carry(carry_tile)
                        if DtypeClass == 1 or DtypeClass == 2:
                            fixed_mode = 0
                            status_tile = status_group.current()
                        # 统一的chunk索引循环：reverse时chunk序倒排（尾chunk先fold）
                        nchunks = (tiling.red + wb - 1) // wb
                        for k in pl.range(0, nchunks, 1):
                            if Reverse == 1:
                                j0 = (nchunks - 1 - k) * wb
                            else:
                                j0 = k * wb
                            cv = pl.min(wb, tiling.red - j0)
                            in_slot = in_group.next()
                            out_slot = out_group.next()
                            pl.set_validshape(in_slot, [rv, cv])
                            pl.set_validshape(out_slot, [rv, cv])
                            pl.load(in_slot, x2d, [r0, j0])
                            if DtypeClass == 4 or DtypeClass == 5:
                                win_slot = win_group.next()
                                wout_slot = wout_group.next()
                                widen_8b(win_slot, in_slot, rv)
                                scan_b(win_slot, wout_slot, carry_tile, rv, cv, 272)
                                narrow_8b(out_slot, wout_slot, rv)
                            elif DtypeClass == 1 or DtypeClass == 2:
                                if rv == 1:
                                    if fixed_mode != 0 or k % 8 == 0:
                                        fixed_point_half_b(
                                            in_slot,
                                            out_slot,
                                            carry_tile,
                                            status_tile,
                                            cv,
                                        )
                                        difference = pl.getval(status_tile, 0)
                                        if difference == 0:
                                            fixed_mode = 1
                                        else:
                                            fixed_mode = 0
                                    if fixed_mode == 0:
                                        scan_b(
                                            in_slot, out_slot, carry_tile, rv, cv, wb
                                        )
                                else:
                                    scan_b(in_slot, out_slot, carry_tile, rv, cv, wb)
                            else:
                                scan_b(in_slot, out_slot, carry_tile, rv, cv, wb)
                            pl.store(y2d, out_slot, [r0, j0])
