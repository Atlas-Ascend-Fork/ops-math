# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""AddLora -- grouped LoRA update for Ascend 950 (dav-3510).

Pipeline:
  P0  Host  : validate / normalize / select_config / workspace allocation.
  P1  AIV: one SIMT block turns indices into the meta task table (counts,
           prefix sums, stable rank, invalid rows, per-(group, M_TILE) tasks).
  P1.5 AIV  : zero x_grouped, pack each group's layer slice (weightA
              zero-padded to in_features_pad), and permute
              x_grouped[p] = x[rowOfPos[p]].
  P2  AIC   : contiguous xG gather -> GEMM1 -> GEMM2 -> Fixpipe z2.
  P3  AIV   : per-row assembly out = y (+ scale * Z2 on [yOffset, yOffset+H2)).

``run`` is the fixed-runner entry and accepts the spec / case-CSV argument
names; ``add_lora`` is the public entry.  The pack/zero kernels avoid host
torch fill/copy/pad operators, and the launch grid is queried from the device
platform instead of being compile-time fixed.
"""

import atexit
import dataclasses
import numbers
import threading
from collections import OrderedDict

import torch

import cannbotdsl
from cannbotdsl import (
    Dim,
    MemLoc,
    TensorSpec,
    dtypes,
    make_layout,
)
from cannbotdsl.aot import export
from cannbotdsl.aot.cache import compile_cache
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang import vf
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    full_mask,
    mask_and,
    update_mask,
    vadd,
    varange,
    vdups,
    vges,
    vload,
    vload_unalign,
    vload_unalign_init,
    vlts,
    vmuls,
    vselect,
    vstore,
)
from cannbotdsl.ops.simt import shfl, shfl_up, syncthreads, thread_dim, thread_idx
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import make_tiler, tile_slice


# ============================================================================
# Metadata contract (single source of truth for producer and consumers)
# ============================================================================

# P1 metadata layout (int32 words): fixed fields, then group prefix sums,
# then the row permutation table and three parallel task tables.
META_GROUP_COUNT = 0
META_VALID_TOTAL = 1
META_INVALID_TOTAL = 2
META_TASK_COUNT = 3
META_GROUP_OFFSETS = 8
META_TASK_FIELDS = 3

FP16 = dtypes.float16
FP32 = dtypes.float32

ALIGN = 16
VL = 128
ZERO_CHUNK = 8192
PACK_WB_ROWS = 16
PACK_WA_COLS = 8192
MAX_W = 32
MAX_L = 32
MAX_DIM = 131072
MAX_DYNAMIC = (1 << 31) - 1
FP16_BYTES = 2
FP32_BYTES = 4
PROGRAM_CACHE_LIMIT = 8

# Metadata kernel launch threads and the single-core UB scratch layout
# (MAX_W-strided regions): per-thread group counts / local ranks / rank
# bases, invalid local / count / base, per-segment warp totals and invalid
# totals, group totals, group prefixes, valid total.
META_LANES = 128
_COUNTS_OFF = 0
_LOCAL_RANK_OFF = _COUNTS_OFF + META_LANES * MAX_W
_RANK_BASE_OFF = _LOCAL_RANK_OFF + META_LANES * MAX_W
_INVALID_LOCAL_OFF = _RANK_BASE_OFF + META_LANES * MAX_W
_INVALID_BASE_OFF = _INVALID_LOCAL_OFF + META_LANES
_SEG_TOTALS_OFF = _INVALID_BASE_OFF + META_LANES
_INVALID_SEG_TOTALS_OFF = _SEG_TOTALS_OFF + (META_LANES // 32) * MAX_W
_GROUP_TOTALS_OFF = _INVALID_SEG_TOTALS_OFF + META_LANES // 32
_GROUP_PREFIX_OFF = _GROUP_TOTALS_OFF + MAX_W
_VALID_TOTAL_OFF = _GROUP_PREFIX_OFF + MAX_W
META_SCRATCH = _VALID_TOTAL_OFF + 1

BASE_K_MAX = 128
L1_CAPACITY = 524288
L0AB_CAPACITY = 65536
L0C_CAPACITY = 262144
L1_DEPTH = 2
L0_DEPTH = 2


# AOT export variants, one program per ``(rank, has_weight_a)``.  rank sizes the on-chip
# buffers and stays compile-time; H1 / H2 / H3, W / L / B and every run-time
# scalar are dynamic, so one compiled program serves every legal shape of its rank.
# With weightA, rank is capped at BASE_K_MAX like on the ASC kernel.  Without it, rank
# extends to 2 * BASE_K_MAX, the largest rank the smallest tier holds.
_EXPORT_VARIANTS = tuple(
    (rank, has_weight_a)
    for has_weight_a, max_rank in ((True, BASE_K_MAX), (False, 2 * BASE_K_MAX))
    for rank in range(ALIGN, max_rank + 1, ALIGN)
)


# ============================================================================
# Host-side errors (category-labelled for the runtime adapter / ERROR_MATCHER)
# ============================================================================


def _fail(exc_type, code, message):
    exc = exc_type(f"[{code}] add_lora: {message}")
    exc.code = code
    exc.error_code = code
    raise exc


def _require(condition, message, code="shape_mismatch", exc_type=ValueError):
    if not condition:
        _fail(exc_type, code, message)


# ============================================================================
# Host preparation chain: validate / normalize / configure
# ============================================================================


def _validate(y, x, weight_b, indices, weight_a, layer_idx, y_offset, y_slice_size):
    """Interface section 合法性、所有权与边界 -- all metadata assertions.

    文档维度记号与代码命名的对应：B=batch、H1=in_features、H2=lora_features、
    H3=out_features、R=rank、W=group_count、L=layer_count；报错文案沿用文档记号。
    """
    for name, tensor in (
        ("y", y),
        ("x", x),
        ("weightB", weight_b),
        ("indices", indices),
    ):
        if tensor is None:
            _fail(TypeError, "null_input", f"required input '{name}' is None")
        if not isinstance(tensor, torch.Tensor):
            _fail(
                TypeError,
                "null_input",
                f"required input '{name}' must be a torch Tensor",
            )
    if weight_a is not None and not isinstance(weight_a, torch.Tensor):
        _fail(TypeError, "null_input", "weightA must be a torch Tensor")

    for name, tensor, expected_dtype in (
        ("y", y, torch.float16),
        ("x", x, torch.float16),
        ("weightB", weight_b, torch.float16),
        ("weightA", weight_a, torch.float16),
        ("indices", indices, torch.int32),
    ):
        if tensor is not None and tensor.dtype != expected_dtype:
            _fail(
                ValueError,
                "dtype_not_supported",
                f"{name} dtype {tensor.dtype} is not {expected_dtype}",
            )

    for name, tensor, expected_rank in (
        ("y", y, 2),
        ("x", x, 2),
        ("indices", indices, 1),
        ("weightB", weight_b, 4),
    ):
        _require(tensor.dim() == expected_rank, f"{name} rank must be {expected_rank}")

    batch, out_features = int(y.shape[0]), int(y.shape[1])
    in_features = int(x.shape[1])
    group_count, layer_count, lora_features, rank = (int(v) for v in weight_b.shape)

    _require(
        int(x.shape[0]) == batch and int(indices.shape[0]) == batch,
        "y/x/indices first dimension must match",
    )

    if weight_a is not None:
        _require(weight_a.dim() == 4, "weightA rank must be 4")
        _require(
            tuple(int(v) for v in weight_a.shape)
            == (group_count, layer_count, rank, in_features),
            "weightA shape must be [W, L, R, H1]",
        )
    else:
        _require(in_features >= rank, "weightA absent requires H1 >= R")

    _require(lora_features <= out_features, "H2 must be <= H3")
    for value, name in (
        (in_features, "H1"),
        (lora_features, "H2"),
        (out_features, "H3"),
        (rank, "R"),
    ):
        _require(value % ALIGN == 0, f"{name} must be a multiple of {ALIGN}")
    _require(1 <= group_count <= MAX_W, f"W must be in [1, {MAX_W}]")
    _require(1 <= layer_count <= MAX_L, f"L must be in [1, {MAX_L}]")
    _require(
        weight_a is None or rank <= BASE_K_MAX,
        f"R must be <= {BASE_K_MAX} when weightA is passed",
    )
    _require(
        in_features <= MAX_DIM and lora_features <= MAX_DIM and out_features <= MAX_DIM,
        f"H1/H2/H3 must be <= {MAX_DIM}",
    )
    _require(
        batch >= 1
        and in_features >= ALIGN
        and lora_features >= ALIGN
        and out_features >= ALIGN
        and rank >= ALIGN,
        "empty tensor is not supported",
    )

    for name, value in (
        ("layerIdx", layer_idx),
        ("yOffset", y_offset),
        ("ySliceSize", y_slice_size),
    ):
        if not isinstance(value, numbers.Integral):
            _fail(
                TypeError,
                "attribute_type_invalid",
                f"{name} must be an integer, got {type(value).__name__}",
            )

    _require(
        0 <= layer_idx < layer_count,
        "layerIdx must be in [0, L)",
        code="attribute_value_out_of_range",
    )
    _require(
        0 <= y_offset < out_features,
        "yOffset must be in [0, H3)",
        code="attribute_value_out_of_range",
    )
    _require(
        y_offset + lora_features <= out_features,
        "yOffset + H2 must be <= H3",
        code="attribute_value_out_of_range",
    )
    _require(
        y_slice_size == -1 or (0 <= y_slice_size <= lora_features),
        "ySliceSize must be -1 or in [0, H2]",
        code="attribute_value_out_of_range",
    )

    inputs = [("y", y), ("x", x), ("weightB", weight_b), ("indices", indices)]
    if weight_a is not None:
        inputs.append(("weightA", weight_a))
    for name, tensor in inputs:
        if tensor.device.type not in ("npu", "privateuseone"):
            _fail(
                TypeError,
                "not_npu_tensor",
                f"{name} must be an NPU tensor, got device={tensor.device}",
            )
    devices = {tensor.device for _, tensor in inputs}
    if len(devices) != 1:
        _fail(ValueError, "device_mismatch", "all inputs must be on the same device")

    return (
        batch,
        in_features,
        lora_features,
        out_features,
        rank,
        group_count,
        layer_count,
    )


def _normalize_layouts(y, x, weight_b, indices, weight_a):
    """Interface shapes/layout -- zero-copy row-stride views, else contiguous."""

    def _normalize_row(tensor):
        if tensor.stride(-1) != 1:
            return tensor.contiguous()
        if tensor.stride(0) < tensor.shape[-1]:
            return tensor.contiguous()
        return tensor

    def _normalize_dense(tensor):
        return tensor if tensor.is_contiguous() else tensor.contiguous()

    return (
        _normalize_row(y),
        _normalize_row(x),
        _normalize_dense(weight_b),
        _normalize_dense(indices),
        None if weight_a is None else _normalize_dense(weight_a),
    )


@dataclasses.dataclass(frozen=True)
class TileConfig:
    m_tile: int
    base_k: int
    k_l1: int
    n_chunk: int
    l1_depth: int = L1_DEPTH
    l0_depth: int = L0_DEPTH


@dataclasses.dataclass(frozen=True)
class ResourcePlan:
    l1_bytes: int
    l0a_bytes: int
    l0b_bytes: int
    l0c_bytes: int
    meta_words: int
    workspace_rows: int
    max_task_count: int


def _ceil_div(a, b):
    return 0 if b <= 0 else (a + b - 1) // b


def _align_up(value, align):
    return (value + align - 1) // align * align


def _device_core_budget(ref):
    """Return (AIC, AIV) cores available on ``ref``'s stream, failing loudly."""
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        raise RuntimeError("add_lora: NPU runtime is unavailable")
    device = ref.device.index
    if device is None:
        device = npu.current_device()
    info = cannbotdsl.get_platform_info(stream=npu.current_stream(device))
    try:
        cube = int(info.cube_core_num)
        vector = int(info.vector_core_num)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"add_lora: NPU {device} does not expose valid core counts"
        ) from exc
    if not info.available or cube <= 0 or vector <= 0:
        raise RuntimeError(
            f"add_lora: NPU {device} reports invalid core counts "
            f"(AIC={cube}, AIV={vector})"
        )
    return cube, vector


def estimate_resources(cfg, batch, group_count, rank, has_weight_a):
    """Physical-resource byte estimate for one tile configuration.

    L0A/L0B own the GEMM2 (M,rank)/(N_CHUNK,rank) slots plus the GEMM1 K slots.
    The formulas model the exact ring-buffer slots; ``fits`` checks each bank
    independently against the L0 capacity.
    """
    l1 = cfg.m_tile * cfg.k_l1 * FP16_BYTES * cfg.l1_depth
    if has_weight_a:
        l1 += rank * cfg.k_l1 * FP16_BYTES * cfg.l1_depth
        l1 += cfg.m_tile * rank * FP16_BYTES * cfg.l1_depth
    l1 += cfg.n_chunk * rank * FP16_BYTES * cfg.l1_depth
    l0a = (cfg.m_tile * cfg.base_k + cfg.m_tile * rank) * FP16_BYTES * cfg.l0_depth
    l0b = (rank * cfg.base_k + cfg.n_chunk * rank) * FP16_BYTES * cfg.l0_depth
    l0c = cfg.m_tile * rank * FP32_BYTES if has_weight_a else 0
    l0c += cfg.m_tile * cfg.n_chunk * FP32_BYTES * cfg.l0_depth
    max_task_count = _ceil_div(batch, cfg.m_tile) + group_count
    meta_words = (
        META_GROUP_OFFSETS
        + (group_count + 1)
        + batch
        + META_TASK_FIELDS * max_task_count
    )
    return ResourcePlan(
        l1_bytes=l1,
        l0a_bytes=l0a,
        l0b_bytes=l0b,
        l0c_bytes=l0c,
        meta_words=meta_words,
        workspace_rows=max_task_count * cfg.m_tile,
        max_task_count=max_task_count,
    )


def fits(plan):
    return (
        plan.l1_bytes <= L1_CAPACITY
        and plan.l0a_bytes <= L0AB_CAPACITY
        and plan.l0b_bytes <= L0AB_CAPACITY
        and plan.l0c_bytes <= L0C_CAPACITY
    )


def select_tier(batch, group_count, rank, has_weight_a):
    """
    Preferred tier then downshift.

    Shared by ``select_config`` and the ACLNN adapter.  The resource terms
    are inlined per tier for the opkit host front-end and mirror
    ``estimate_resources`` at the default ``TileConfig`` depths.  Returns
    ``(m_tile, base_k, k_l1, n_chunk, max_task_count, meta_words)``, zeros if none fits.
    """
    l1 = 128 * 256 * FP16_BYTES * L1_DEPTH
    if has_weight_a:
        l1 = (
            l1 + rank * 256 * FP16_BYTES * L1_DEPTH + 128 * rank * FP16_BYTES * L1_DEPTH
        )
    l1 = l1 + 128 * rank * FP16_BYTES * L1_DEPTH
    l0a = (128 * 128 + 128 * rank) * FP16_BYTES * L0_DEPTH
    l0b = (rank * 128 + 128 * rank) * FP16_BYTES * L0_DEPTH
    l0c = 128 * 128 * FP32_BYTES * L0_DEPTH
    if has_weight_a:
        l0c = l0c + 128 * rank * FP32_BYTES
    if (
        l1 <= L1_CAPACITY
        and l0a <= L0AB_CAPACITY
        and l0b <= L0AB_CAPACITY
        and l0c <= L0C_CAPACITY
    ):
        max_task_count = (batch + 127) // 128 + group_count
        return (
            128,
            128,
            256,
            128,
            max_task_count,
            META_GROUP_OFFSETS
            + (group_count + 1)
            + batch
            + META_TASK_FIELDS * max_task_count,
        )
    l1 = 128 * 128 * FP16_BYTES * L1_DEPTH
    if has_weight_a:
        l1 = (
            l1 + rank * 128 * FP16_BYTES * L1_DEPTH + 128 * rank * FP16_BYTES * L1_DEPTH
        )
    l1 = l1 + 128 * rank * FP16_BYTES * L1_DEPTH
    l0a = (128 * 128 + 128 * rank) * FP16_BYTES * L0_DEPTH
    l0b = (rank * 128 + 128 * rank) * FP16_BYTES * L0_DEPTH
    l0c = 128 * 128 * FP32_BYTES * L0_DEPTH
    if has_weight_a:
        l0c = l0c + 128 * rank * FP32_BYTES
    if (
        l1 <= L1_CAPACITY
        and l0a <= L0AB_CAPACITY
        and l0b <= L0AB_CAPACITY
        and l0c <= L0C_CAPACITY
    ):
        max_task_count = (batch + 127) // 128 + group_count
        return (
            128,
            128,
            128,
            128,
            max_task_count,
            META_GROUP_OFFSETS
            + (group_count + 1)
            + batch
            + META_TASK_FIELDS * max_task_count,
        )
    l1 = 64 * 64 * FP16_BYTES * L1_DEPTH
    if has_weight_a:
        l1 = l1 + rank * 64 * FP16_BYTES * L1_DEPTH + 64 * rank * FP16_BYTES * L1_DEPTH
    l1 = l1 + 64 * rank * FP16_BYTES * L1_DEPTH
    l0a = (64 * 64 + 64 * rank) * FP16_BYTES * L0_DEPTH
    l0b = (rank * 64 + 64 * rank) * FP16_BYTES * L0_DEPTH
    l0c = 64 * 64 * FP32_BYTES * L0_DEPTH
    if has_weight_a:
        l0c = l0c + 64 * rank * FP32_BYTES
    if (
        l1 <= L1_CAPACITY
        and l0a <= L0AB_CAPACITY
        and l0b <= L0AB_CAPACITY
        and l0c <= L0C_CAPACITY
    ):
        max_task_count = (batch + 63) // 64 + group_count
        return (
            64,
            64,
            64,
            64,
            max_task_count,
            META_GROUP_OFFSETS
            + (group_count + 1)
            + batch
            + META_TASK_FIELDS * max_task_count,
        )
    l1 = 32 * 32 * FP16_BYTES * L1_DEPTH
    if has_weight_a:
        l1 = l1 + rank * 32 * FP16_BYTES * L1_DEPTH + 32 * rank * FP16_BYTES * L1_DEPTH
    l1 = l1 + 32 * rank * FP16_BYTES * L1_DEPTH
    l0a = (32 * 32 + 32 * rank) * FP16_BYTES * L0_DEPTH
    l0b = (rank * 32 + 32 * rank) * FP16_BYTES * L0_DEPTH
    l0c = 32 * 32 * FP32_BYTES * L0_DEPTH
    if has_weight_a:
        l0c = l0c + 32 * rank * FP32_BYTES
    if (
        l1 <= L1_CAPACITY
        and l0a <= L0AB_CAPACITY
        and l0b <= L0AB_CAPACITY
        and l0c <= L0C_CAPACITY
    ):
        max_task_count = (batch + 31) // 32 + group_count
        return (
            32,
            32,
            32,
            32,
            max_task_count,
            META_GROUP_OFFSETS
            + (group_count + 1)
            + batch
            + META_TASK_FIELDS * max_task_count,
        )
    return 0, 0, 0, 0, 0, 0


def select_config(batch, group_count, rank, has_weight_a):
    """TemplatePartition preferred tier then downshift sequence.

    base_k 取 k_l1 的 2 的幂因子（保证 base_k 整除 k_l1，且 K 循环无 rem
    尾块——rem 次幂的 matmul 累加在 dav-3510 上数值不保证）；H1 侧以
    in_features_pad = align(in_features, k_l1) 补零消除 K 尾块。"""
    m_tile, base_k, k_l1, n_chunk, _, _ = select_tier(
        batch, group_count, rank, has_weight_a
    )
    if m_tile == 0:
        _fail(
            ValueError,
            "shape_mismatch",
            "no feasible tile configuration in the legal domain",
        )
    cfg = TileConfig(m_tile=m_tile, base_k=base_k, k_l1=k_l1, n_chunk=n_chunk)
    plan = estimate_resources(cfg, batch, group_count, rank, has_weight_a)
    return cfg, plan


# ============================================================================
# P1 -- metadata kernel (one SIMT block on the vector core)
# ============================================================================


class AddLoraMetaKernel:
    """Build the task tables straight from the index values on one AIV block.

    Every thread owns a contiguous row slice; one scan counts its task_row_count per
    group with runtime-indexed accumulators; a warp-shuffle scan turns the
    counts into group prefix sums and per-thread rank bases; a second scan
    scatters the stable permutation and the invalid table the same way;
    thread 0 finishes with the per-(group, M_TILE) task table.  Rows keep
    their order inside every group, so the pipeline stays deterministic.
    """

    SEG = 32

    @jit
    def _seg_scan(self, value, lane):
        """Inclusive prefix inside the 32-lane shuffle segment.

        Every shuffle runs on all lanes (a source lane that stayed out of a
        divergent branch reads as garbage); the lane guard only skips the
        accumulate, since shfl_up returns the caller's own value below the
        segment start.
        """
        acc = value
        step = shfl_up(acc, 1, 32)
        if lane >= 1:
            acc = acc + step
        step = shfl_up(acc, 2, 32)
        if lane >= 2:
            acc = acc + step
        step = shfl_up(acc, 4, 32)
        if lane >= 4:
            acc = acc + step
        step = shfl_up(acc, 8, 32)
        if lane >= 8:
            acc = acc + step
        step = shfl_up(acc, 16, 32)
        if lane >= 16:
            acc = acc + step
        return acc

    @kernel
    def meta(self, gm_indices, gm_meta, batch, group_count, m_tile):
        scratch = Buffer(MemLoc.UB, dtypes.int32, make_layout((META_SCRATCH,)))
        table_base = META_GROUP_OFFSETS + group_count + 1
        with vf(mode="simt", thread=META_LANES):
            tid = thread_idx()[0]
            for g in range(0, group_count):
                scratch[_COUNTS_OFF + tid * MAX_W + g] = 0
                scratch[_LOCAL_RANK_OFF + tid * MAX_W + g] = 0
            scratch[_INVALID_LOCAL_OFF + tid] = 0
        # ---- count every thread's task_row_count per group ----
        with vf(mode="simt", thread=META_LANES):
            tid = thread_idx()[0]
            lanes = thread_dim()[0]
            slice_len = (batch + lanes - 1) // lanes
            lo = tid * slice_len
            if lo > batch:
                lo = batch
            hi = lo + slice_len
            if hi > batch:
                hi = batch
            for source_row in range(lo, hi):
                value = gm_indices[source_row]
                if value >= 0 and value < group_count:
                    slot = _COUNTS_OFF + tid * MAX_W + value
                    scratch[slot] = scratch[slot] + 1
        # ---- scans: rank bases, group prefixes, task table ----
        with vf(mode="simt", thread=META_LANES):
            tid = thread_idx()[0]
            lanes = thread_dim()[0]
            slice_len = (batch + lanes - 1) // lanes
            lo = tid * slice_len
            if lo > batch:
                lo = batch
            hi = lo + slice_len
            if hi > batch:
                hi = batch
            seg = tid // self.SEG
            segments = lanes // self.SEG
            lane = tid % self.SEG
            valid = 0
            for g in range(0, group_count):
                valid = valid + scratch[_COUNTS_OFF + tid * MAX_W + g]
            inv = (hi - lo) - valid
            acc = self._seg_scan(inv, lane)
            seg_total = shfl(acc, self.SEG - 1, self.SEG)
            if tid % self.SEG == 0:
                scratch[_INVALID_SEG_TOTALS_OFF + seg] = seg_total
            scratch[_INVALID_BASE_OFF + tid] = acc - inv
            for g in range(0, group_count):
                count = scratch[_COUNTS_OFF + tid * MAX_W + g]
                acc = self._seg_scan(count, lane)
                seg_total = shfl(acc, self.SEG - 1, self.SEG)
                if tid % self.SEG == 0:
                    scratch[_SEG_TOTALS_OFF + seg * MAX_W + g] = seg_total
                scratch[_RANK_BASE_OFF + tid * MAX_W + g] = acc - count
            syncthreads()
            offset = 0
            for u in range(0, seg):
                offset = offset + scratch[_INVALID_SEG_TOTALS_OFF + u]
            slot = _INVALID_BASE_OFF + tid
            scratch[slot] = scratch[slot] + offset
            inv_total = 0
            for u in range(0, segments):
                inv_total = inv_total + scratch[_INVALID_SEG_TOTALS_OFF + u]
            group_running = 0
            for g in range(0, group_count):
                offset = 0
                for u in range(0, seg):
                    offset = offset + scratch[_SEG_TOTALS_OFF + u * MAX_W + g]
                slot = _RANK_BASE_OFF + tid * MAX_W + g
                scratch[slot] = scratch[slot] + offset
                total = 0
                for u in range(0, segments):
                    total = total + scratch[_SEG_TOTALS_OFF + u * MAX_W + g]
                if tid == 0:
                    gm_meta[META_GROUP_OFFSETS + g] = group_running
                    scratch[_GROUP_TOTALS_OFF + g] = total
                group_running = group_running + total
            if tid == 0:
                gm_meta[META_GROUP_OFFSETS + group_count] = group_running
                gm_meta[META_GROUP_COUNT] = group_count
                gm_meta[META_VALID_TOTAL] = group_running
                gm_meta[META_INVALID_TOTAL] = inv_total
                scratch[_VALID_TOTAL_OFF] = group_running
                for g in range(0, group_count):
                    scratch[_GROUP_PREFIX_OFF + g] = gm_meta[META_GROUP_OFFSETS + g]
                task_base = META_GROUP_OFFSETS + group_count + 1 + batch
                task_slots = (batch + m_tile - 1) // m_tile + group_count
                task_start_base = task_base + task_slots
                task_rows_base = task_start_base + task_slots
                task_count = 0
                for g in range(0, group_count):
                    total = scratch[_GROUP_TOTALS_OFF + g]
                    blocks = (total + m_tile - 1) // m_tile
                    position = scratch[_GROUP_PREFIX_OFF + g]
                    for k in range(0, blocks):
                        task_row_count = total - k * m_tile
                        if task_row_count > m_tile:
                            task_row_count = m_tile
                        gm_meta[task_base + task_count] = g
                        gm_meta[task_start_base + task_count] = position
                        gm_meta[task_rows_base + task_count] = task_row_count
                        task_count = task_count + 1
                        position = position + task_row_count
                gm_meta[META_TASK_COUNT] = task_count
        # ---- scatter the permutation and the invalid table ----
        with vf(mode="simt", thread=META_LANES):
            tid = thread_idx()[0]
            lanes = thread_dim()[0]
            slice_len = (batch + lanes - 1) // lanes
            lo = tid * slice_len
            if lo > batch:
                lo = batch
            hi = lo + slice_len
            if hi > batch:
                hi = batch
            for source_row in range(lo, hi):
                value = gm_indices[source_row]
                if value >= 0 and value < group_count:
                    slot = _LOCAL_RANK_OFF + tid * MAX_W + value
                    position = scratch[slot]
                    scratch[slot] = position + 1
                    position = position + scratch[_GROUP_PREFIX_OFF + value]
                    position = position + scratch[_RANK_BASE_OFF + tid * MAX_W + value]
                    gm_meta[table_base + position] = source_row
                else:
                    slot = _INVALID_LOCAL_OFF + tid
                    position = scratch[slot]
                    scratch[slot] = position + 1
                    position = position + scratch[_VALID_TOTAL_OFF]
                    position = position + scratch[_INVALID_BASE_OFF + tid]
                    gm_meta[table_base + position] = source_row


# ============================================================================
# P1.5 -- on-device row permutation into x_grouped
# ============================================================================


class AddLoraPermuteKernel:
    # One x_grouped row moves in CHUNK-element hops; the staging buffer stays static.
    CHUNK = 8192

    def __init__(self, cfg):
        self._cfg = cfg

    @kernel
    def permute(self, gm_x, gm_x_grouped, gm_meta, in_features):
        cfg = self._cfg
        m_tile = cfg.m_tile
        chunk = self.CHUNK
        row_chunk = RingBuffer(MemLoc.UB, FP16, make_layout((1, chunk)), depth=2)
        block_idx = get_block_idx()
        block_num = get_block_num()
        task_count = gm_meta[META_TASK_COUNT]
        group_count = gm_meta[META_GROUP_COUNT]
        valid_total = gm_meta[META_VALID_TOTAL]
        inv_total = gm_meta[META_INVALID_TOTAL]
        row_of_pos = META_GROUP_OFFSETS + group_count + 1
        task_group = META_GROUP_OFFSETS + group_count + 1 + valid_total + inv_total
        task_slots = _ceil_div(valid_total + inv_total, m_tile) + group_count
        task_start_offset = task_group + task_slots
        task_rows_offset = task_start_offset + task_slots
        # Spread every task's task_row_count over the whole AIV grid: with
        # ``task_count < block_num`` the task-only loop leaves most cores idle.
        # Each (task, row-group) unit is independent and every row is visited
        # exactly once, so the permutation result is unchanged.
        task_count_guard = task_count
        if task_count_guard < 1:
            task_count_guard = 1
        split_count = (block_num + task_count_guard - 1) // task_count_guard
        if split_count < 1:
            split_count = 1
        work_units = task_count * split_count
        for unit in cannbotdsl.range(block_idx, work_units, block_num):
            task = unit // split_count
            sub_unit = unit % split_count
            first_position = gm_meta[task_start_offset + task]
            task_row_count = gm_meta[task_rows_offset + task]
            row_lo = task_row_count * sub_unit // split_count
            row_hi = task_row_count * (sub_unit + 1) // split_count
            for row_in_task in cannbotdsl.range(row_lo, row_hi):
                source_row = gm_meta[row_of_pos + first_position + row_in_task]
                for offset in cannbotdsl.range(0, in_features, chunk):
                    width = in_features - offset
                    if width > chunk:
                        width = chunk
                    mem_copy(
                        row_chunk.next_write()[0:1, 0:width],
                        tile_slice(
                            gm_x,
                            make_tiler((1, chunk), alignment=(1, ALIGN)),
                            (source_row, offset // chunk),
                        ),
                    )
                    mem_copy(
                        tile_slice(
                            gm_x_grouped,
                            make_tiler((1, chunk), alignment=(1, ALIGN)),
                            (task * m_tile + row_in_task, offset // chunk),
                        ),
                        row_chunk.next_read()[0:1, 0:width],
                    )


class AddLoraZeroKernel:
    """Zero the permutation workspace without a torch fill kernel."""

    def __init__(self, cfg):
        self._cfg = cfg

    @kernel
    def zero(self, gm_x_grouped, workspace_rows, in_features):
        cols = _align_up(in_features, self._cfg.k_l1)
        block_idx = get_block_idx()
        block_num = get_block_num()
        zero_chunk = Buffer(MemLoc.UB, FP16, make_layout((1, ZERO_CHUNK)))
        with vf(mode="simd"):
            zero = vdups(0.0, FP16, mask=full_mask(elem_bits=16))
            for offset in range(0, ZERO_CHUNK, VL):
                width = min(VL, ZERO_CHUNK - offset)
                vstore(zero_chunk, offset, zero, update_mask(width, elem_bits=16)[0])
        for row in cannbotdsl.range(block_idx, workspace_rows, block_num):
            for offset in cannbotdsl.range(0, cols, ZERO_CHUNK):
                width = cols - offset
                if width > ZERO_CHUNK:
                    width = ZERO_CHUNK
                mem_copy(
                    tile_slice(
                        gm_x_grouped,
                        make_tiler((1, ZERO_CHUNK), alignment=(1, ALIGN)),
                        (row, offset // ZERO_CHUNK),
                    ),
                    zero_chunk[0:1, 0:width],
                )


class AddLoraPackKernel:
    """Materialise each group's layer slice and pad weightA / weightB in a DSL kernel."""

    def __init__(self, cfg, rank):
        self._cfg = cfg
        self._rank = int(rank)

    @jit
    def _copy_weight_b(
        self, gm_weight_b, wb, stage, zero_wb, group, layer_idx, lora_features
    ):
        tile = make_tiler((PACK_WB_ROWS, self._rank), alignment=(ALIGN, ALIGN))
        source = gm_weight_b[group : group + 1, layer_idx : layer_idx + 1, None, None]
        chunks = lora_features // PACK_WB_ROWS
        for chunk in cannbotdsl.range(chunks):
            mem_copy(stage.next_write(), tile_slice(source, tile, (chunk, 0)))
            mem_copy(tile_slice(wb, tile, (chunk, 0)), stage.next_read())
        pad_chunks = _align_up(lora_features, self._cfg.n_chunk) // PACK_WB_ROWS
        for chunk in cannbotdsl.range(chunks, pad_chunks):
            mem_copy(tile_slice(wb, tile, (chunk, 0)), zero_wb)

    @jit
    def _copy_weight_a(
        self, gm_weight_a, wa, stage, zero_rows, group, layer_idx, in_features
    ):
        source = gm_weight_a[group : group + 1, layer_idx : layer_idx + 1, None, None]
        h1_pad = _align_up(in_features, self._cfg.k_l1)
        tile = make_tiler((1, PACK_WA_COLS), alignment=(1, ALIGN))
        column_blocks = (in_features + PACK_WA_COLS - 1) // PACK_WA_COLS
        for row in cannbotdsl.range(self._rank):
            for column in cannbotdsl.range(column_blocks):
                width = in_features - column * PACK_WA_COLS
                if width > PACK_WA_COLS:
                    width = PACK_WA_COLS
                mem_copy(
                    stage.next_write()[0:1, 0:width],
                    tile_slice(source, tile, (row, column)),
                )
                mem_copy(
                    tile_slice(wa, tile, (row, column)),
                    stage.next_read()[0:1, 0:width],
                )
        pad_chunks = (h1_pad - in_features) // ALIGN
        for chunk in cannbotdsl.range(pad_chunks):
            mem_copy(
                tile_slice(
                    wa,
                    make_tiler((self._rank, ALIGN), alignment=(ALIGN, ALIGN)),
                    (0, in_features // ALIGN + chunk),
                ),
                zero_rows,
            )

    @kernel
    def pack_lora(
        self,
        gm_weight_b,
        gm_weight_a,
        gm_weight_a_ws,
        gm_weight_b_ws,
        layer_idx,
        group_count,
        in_features,
        lora_features,
    ):
        block_idx = get_block_idx()
        block_num = get_block_num()
        wb_stage = RingBuffer(
            MemLoc.UB, FP16, make_layout((PACK_WB_ROWS, self._rank)), depth=2
        )
        wa_stage = RingBuffer(MemLoc.UB, FP16, make_layout((1, PACK_WA_COLS)), depth=2)
        zero_rows = Buffer(MemLoc.UB, FP16, make_layout((self._rank, ALIGN)))
        zero_wb = Buffer(MemLoc.UB, FP16, make_layout((PACK_WB_ROWS, self._rank)))
        with vf(mode="simd"):
            zero = vdups(0.0, FP16, mask=full_mask(elem_bits=16))
            for row in range(self._rank):
                vstore(
                    zero_rows, row * ALIGN, zero, update_mask(ALIGN, elem_bits=16)[0]
                )
            for offset in range(0, PACK_WB_ROWS * self._rank, VL):
                vstore(zero_wb, offset, zero, update_mask(VL, elem_bits=16)[0])
        for group in cannbotdsl.range(block_idx, group_count, block_num):
            self._copy_weight_b(
                gm_weight_b,
                gm_weight_b_ws[group, None, None],
                wb_stage,
                zero_wb,
                group,
                layer_idx,
                lora_features,
            )
            self._copy_weight_a(
                gm_weight_a,
                gm_weight_a_ws[group, None, None],
                wa_stage,
                zero_rows,
                group,
                layer_idx,
                in_features,
            )

    @kernel
    def pack_bgmv(
        self, gm_weight_b, gm_weight_b_ws, layer_idx, group_count, lora_features
    ):
        block_idx = get_block_idx()
        block_num = get_block_num()
        wb_stage = RingBuffer(
            MemLoc.UB, FP16, make_layout((PACK_WB_ROWS, self._rank)), depth=2
        )
        zero_wb = Buffer(MemLoc.UB, FP16, make_layout((PACK_WB_ROWS, self._rank)))
        with vf(mode="simd"):
            zero = vdups(0.0, FP16, mask=full_mask(elem_bits=16))
            for offset in range(0, PACK_WB_ROWS * self._rank, VL):
                vstore(zero_wb, offset, zero, update_mask(VL, elem_bits=16)[0])
        for group in cannbotdsl.range(block_idx, group_count, block_num):
            self._copy_weight_b(
                gm_weight_b,
                gm_weight_b_ws[group, None, None],
                wb_stage,
                zero_wb,
                group,
                layer_idx,
                lora_features,
            )


# ============================================================================
# P2 -- AIC GEMM kernel
# ============================================================================


class AddLoraGemmKernel:
    def __init__(self, cfg, has_weight_a, rank):
        self._cfg = cfg
        self._has_a = bool(has_weight_a)
        self._rank = int(rank)

    @jit
    def _gemm2(
        self,
        l1_weight_b,
        l0c_gemm2,
        weight_b_group,
        gm_z2,
        task_index,
        source_a,
        lora_features,
    ):
        # L0 operand slots match the matmul (M,K)/(N,K) extents exactly; the
        # compiler converts the L1(ND) layout to L0 fractals while copying.
        cfg = self._cfg
        m_tile = cfg.m_tile
        rank = self._rank
        n_chunk = cfg.n_chunk
        column_blocks = _align_up(lora_features, n_chunk) // n_chunk
        weight_b_tile = make_tiler((n_chunk, rank), alignment=(ALIGN, ALIGN))
        z2_tile = make_tiler((m_tile, n_chunk), alignment=(ALIGN, ALIGN))
        l0a_gemm2 = RingBuffer(MemLoc.L0A, FP16, make_layout((m_tile, rank)), depth=2)
        l0b_gemm2 = RingBuffer(MemLoc.L0B, FP16, make_layout((n_chunk, rank)), depth=2)
        for column_block in cannbotdsl.range(column_blocks):
            mem_copy(
                l1_weight_b.next_write(),
                tile_slice(weight_b_group, weight_b_tile, (column_block, 0)),
            )
            weight_b_l1 = l1_weight_b.next_read()
            mem_copy(l0a_gemm2.next_write(), source_a)
            mem_copy(l0b_gemm2.next_write(), weight_b_l1)
            matmul(
                l0c_gemm2.next_write(),
                l0a_gemm2.next_read(),
                l0b_gemm2.next_read(),
                init=True,
            )
            mem_copy(
                tile_slice(gm_z2, z2_tile, (task_index, column_block)),
                l0c_gemm2.next_read(),
            )

    @kernel
    def gemm_lora(
        self,
        gm_x_grouped,
        gm_weight_a_ws,
        gm_weight_b_ws,
        gm_meta,
        gm_z2,
        in_features,
        lora_features,
    ):
        cfg = self._cfg
        m_tile = cfg.m_tile
        rank = self._rank
        base_k = cfg.base_k
        k_l1 = cfg.k_l1
        n_chunk = cfg.n_chunk
        l1_xg = RingBuffer(
            MemLoc.L1, FP16, make_layout((m_tile, k_l1)), depth=cfg.l1_depth
        )
        l1_weight_a = RingBuffer(
            MemLoc.L1, FP16, make_layout((rank, k_l1)), depth=cfg.l1_depth
        )
        z1_l1 = RingBuffer(MemLoc.L1, FP16, make_layout((m_tile, rank)), depth=2)
        l1_weight_b = RingBuffer(
            MemLoc.L1, FP16, make_layout((n_chunk, rank)), depth=cfg.l1_depth
        )
        l0a_gemm1 = RingBuffer(
            MemLoc.L0A, FP16, make_layout((m_tile, base_k)), depth=cfg.l0_depth
        )
        l0b_gemm1 = RingBuffer(
            MemLoc.L0B, FP16, make_layout((rank, base_k)), depth=cfg.l0_depth
        )
        l0c_gemm1 = RingBuffer(MemLoc.L0C, FP32, make_layout((m_tile, rank)), depth=1)
        l0c_gemm2 = RingBuffer(
            MemLoc.L0C, FP32, make_layout((m_tile, n_chunk)), depth=cfg.l0_depth
        )

        block_idx = get_block_idx()
        block_num = get_block_num()
        task_count = gm_meta[META_TASK_COUNT]
        group_count = gm_meta[META_GROUP_COUNT]
        valid_total = gm_meta[META_VALID_TOTAL]
        inv_total = gm_meta[META_INVALID_TOTAL]
        task_group = META_GROUP_OFFSETS + group_count + 1 + valid_total + inv_total

        h1_pad = _align_up(in_features, k_l1)
        full_k_blocks = h1_pad // k_l1
        sub_blocks_per_full = k_l1 // base_k
        xg_tile = make_tiler((m_tile, k_l1), alignment=(ALIGN, ALIGN))
        weight_a_tile = make_tiler((rank, k_l1), alignment=(ALIGN, ALIGN))
        xg_l0_tile = make_tiler((m_tile, base_k), alignment=(ALIGN, ALIGN))
        weight_a_l0_tile = make_tiler((rank, base_k), alignment=(ALIGN, ALIGN))

        for task in cannbotdsl.range(block_idx, task_count, block_num):
            group = gm_meta[task_group + task]
            weight_a_group = gm_weight_a_ws[group, None, None]
            weight_b_group = gm_weight_b_ws[group, None, None]
            z1_accumulator = l0c_gemm1.next_write()
            for k_block in cannbotdsl.range(0, full_k_blocks):
                mem_copy(
                    l1_xg.next_write(),
                    tile_slice(gm_x_grouped, xg_tile, (task, k_block)),
                )
                xg_l1 = l1_xg.next_read()
                mem_copy(
                    l1_weight_a.next_write(),
                    tile_slice(weight_a_group, weight_a_tile, (0, k_block)),
                )
                weight_a_l1 = l1_weight_a.next_read()
                for k_sub in cannbotdsl.range_constexpr(sub_blocks_per_full):
                    mem_copy(
                        l0a_gemm1.next_write(),
                        tile_slice(xg_l1, xg_l0_tile, (0, k_sub)),
                    )
                    mem_copy(
                        l0b_gemm1.next_write(),
                        tile_slice(weight_a_l1, weight_a_l0_tile, (0, k_sub)),
                    )
                    matmul(
                        z1_accumulator,
                        l0a_gemm1.next_read(),
                        l0b_gemm1.next_read(),
                        init=(k_block == 0 and k_sub == 0),
                    )
            z1_l1_slot = z1_l1.next_write()
            mem_copy(z1_l1_slot, z1_accumulator)
            self._gemm2(
                l1_weight_b,
                l0c_gemm2,
                weight_b_group,
                gm_z2,
                task,
                z1_l1_slot,
                lora_features,
            )

    @kernel
    def gemm_bgmv(self, gm_x_grouped, gm_weight_b_ws, gm_meta, gm_z2, lora_features):
        cfg = self._cfg
        m_tile = cfg.m_tile
        rank = self._rank
        n_chunk = cfg.n_chunk
        l1_xg = RingBuffer(
            MemLoc.L1, FP16, make_layout((m_tile, rank)), depth=cfg.l1_depth
        )
        l1_weight_b = RingBuffer(
            MemLoc.L1, FP16, make_layout((n_chunk, rank)), depth=cfg.l1_depth
        )
        l0c_gemm2 = RingBuffer(
            MemLoc.L0C, FP32, make_layout((m_tile, n_chunk)), depth=cfg.l0_depth
        )

        block_idx = get_block_idx()
        block_num = get_block_num()
        task_count = gm_meta[META_TASK_COUNT]
        group_count = gm_meta[META_GROUP_COUNT]
        valid_total = gm_meta[META_VALID_TOTAL]
        inv_total = gm_meta[META_INVALID_TOTAL]
        task_group = META_GROUP_OFFSETS + group_count + 1 + valid_total + inv_total

        for task in cannbotdsl.range(block_idx, task_count, block_num):
            group = gm_meta[task_group + task]
            weight_b_group = gm_weight_b_ws[group, None, None]
            mem_copy(
                l1_xg.next_write(),
                tile_slice(
                    gm_x_grouped,
                    make_tiler((m_tile, rank), alignment=(ALIGN, ALIGN)),
                    (task, 0),
                ),
            )
            self._gemm2(
                l1_weight_b,
                l0c_gemm2,
                weight_b_group,
                gm_z2,
                task,
                l1_xg.next_read(),
                lora_features,
            )


# ============================================================================
# P3 -- AIV epilogue kernel
# ============================================================================


class AddLoraEpilogueKernel:
    """P3 row assembly.

    ``out`` row = ``y`` row, with ``scale * z2`` added on the slice
    ``[y_offset, y_offset + H2)``.  ``y``/``out`` are accessed only at
    32B-aligned 128-lane (VL) chunks; the arbitrary ``y_offset`` is absorbed by
    an ALIGN-element-granularity ``d_chunk`` window read with ``vload_unalign``
    (arch35 ``vldus``).  Invalid rows are bit-preserving copies.
    """

    # Epilogue column block: y_chunk holds C_EP fp16 elements.
    C_EP = 8192
    # Compact z2 window width copied per overlapping chunk (>= VL + ALIGN margin).
    WOV = VL + ALIGN
    # Leading pad so every overlapping chunk's unaligned read offset is >= 0
    # (the vadd mask discards the pad lanes).
    PRE = VL

    def __init__(self, cfg):
        self._cfg = cfg

    @jit
    def _copy_aligned_blocks(self, seg, gm_src, gm_dst, row, start_block, block_count):
        """Bit-preserving row copy in ALIGN-element (32B) blocks."""
        for k in cannbotdsl.range(block_count):
            ws = seg.next_write()
            mem_copy(
                ws,
                tile_slice(
                    gm_src,
                    make_tiler((1, ALIGN), alignment=(1, ALIGN)),
                    (row, start_block + k),
                ),
            )
            mem_copy(
                tile_slice(
                    gm_dst,
                    make_tiler((1, ALIGN), alignment=(1, ALIGN)),
                    (row, start_block + k),
                ),
                seg.next_read(),
            )

    @kernel
    def epilogue(
        self, gm_y, gm_out, gm_z2, gm_meta, scale, y_offset, lora_features, out_features
    ):
        cfg = self._cfg
        C_EP = self.C_EP
        WOV = self.WOV
        PRE = self.PRE
        n_blocks = (out_features + C_EP - 1) // C_EP
        block_ub = RingBuffer(MemLoc.UB, FP16, make_layout((1, ALIGN)), depth=1)
        y_ub = RingBuffer(MemLoc.UB, FP16, make_layout((1, C_EP)), depth=2)
        z2_window_ub = RingBuffer(
            MemLoc.UB, FP16, make_layout((1, C_EP + ALIGN)), depth=2
        )
        out_ub = RingBuffer(MemLoc.UB, FP16, make_layout((1, VL)), depth=1)
        block_idx = get_block_idx()
        block_num = get_block_num()
        task_count = gm_meta[META_TASK_COUNT]
        group_count = gm_meta[META_GROUP_COUNT]
        valid_total = gm_meta[META_VALID_TOTAL]
        inv_total = gm_meta[META_INVALID_TOTAL]
        row_of_pos = META_GROUP_OFFSETS + group_count + 1
        inv_rows = META_GROUP_OFFSETS + group_count + 1 + valid_total
        task_group = META_GROUP_OFFSETS + group_count + 1 + valid_total + inv_total
        task_slots = _ceil_div(valid_total + inv_total, cfg.m_tile) + group_count
        task_start_offset = task_group + task_slots
        task_rows_offset = task_start_offset + task_slots
        # Same task-row splitting as the permutation kernel: row assembly is
        # independent per row and each row is owned by exactly one (task,
        # row-group) unit, so out is byte-identical while all AIV cores work.
        task_count_guard = task_count
        if task_count_guard < 1:
            task_count_guard = 1
        split_count = (block_num + task_count_guard - 1) // task_count_guard
        if split_count < 1:
            split_count = 1
        work_units = task_count * split_count
        for unit in cannbotdsl.range(block_idx, work_units, block_num):
            task = unit // split_count
            sub_unit = unit % split_count
            first_position = gm_meta[task_start_offset + task]
            task_row_count = gm_meta[task_rows_offset + task]
            row_lo = task_row_count * sub_unit // split_count
            row_hi = task_row_count * (sub_unit + 1) // split_count
            for row_in_task in cannbotdsl.range(row_lo, row_hi):
                row = gm_meta[row_of_pos + first_position + row_in_task]
                z2_row = task * cfg.m_tile + row_in_task
                for column_block in cannbotdsl.range(n_blocks):
                    column_base = column_block * C_EP
                    y_width = out_features - column_base
                    if y_width > C_EP:
                        y_width = C_EP
                    y_slot = y_ub.next_write()
                    mem_copy(
                        y_slot[0:1, 0:y_width],
                        gm_y[row : row + 1, column_base : column_base + y_width],
                    )
                    y_values = y_ub.next_read()
                    for lane_offset in cannbotdsl.range(0, y_width, VL):
                        column = column_base + lane_offset
                        valid_width = y_width - lane_offset
                        if valid_width > VL:
                            valid_width = VL
                        if column + valid_width > y_offset:
                            if column < y_offset + lora_features:
                                # --- slice overlap: build the z2_window_ub window ----
                                # The window slides only when the slice is wider than
                                # WOV; a narrower slice is copied whole from column 0.
                                z2_window_slot = z2_window_ub.next_write()
                                slice_offset = column - y_offset
                                if slice_offset < 0:
                                    slice_offset = 0
                                window_start = (slice_offset // ALIGN) * ALIGN
                                window_limit = lora_features - WOV
                                if window_limit < 0:
                                    window_limit = 0
                                if window_start > window_limit:
                                    window_start = window_limit
                                window_len = lora_features
                                if window_len > WOV:
                                    window_len = WOV
                                mem_copy(
                                    z2_window_slot[0:1, PRE : PRE + window_len],
                                    gm_z2[
                                        z2_row : z2_row + 1,
                                        window_start : window_start + window_len,
                                    ],
                                )
                                window_offset = PRE + (column - y_offset) - window_start
                                z2_window = z2_window_ub.next_read()
                                # Lane interval [slice_lo, slice_hi) inside this 128-lane
                                # chunk.  Clamp into [0, VL] so the lane-index
                                # comparison never overflows int16 for large
                                # lora_features; lanes >= valid_width are dropped by the vstore tail
                                # mask below.
                                slice_lo = y_offset - column
                                if slice_lo < 0:
                                    slice_lo = 0
                                slice_hi = y_offset + lora_features - column
                                if slice_hi > VL:
                                    slice_hi = VL
                                out_slot = out_ub.next_write()
                                with vf(mode="simd"):
                                    full = full_mask(elem_bits=16)
                                    y_values_reg = vload(y_values, lane_offset)
                                    vload_unalign_init(z2_window, window_offset)
                                    z2_values = vload_unalign(z2_window, window_offset)
                                    scaled_values = vmuls(z2_values, scale, mask=full)
                                    summed_values = vadd(
                                        y_values_reg, scaled_values, mask=full
                                    )
                                    lane = varange(0, dtypes.int16)
                                    mask_lo = vges(lane, slice_lo, mask=full)
                                    mask_hi = vlts(lane, slice_hi, mask=full)
                                    lane_mask = mask_and(
                                        mask_lo, mask_hi, exec_mask=full
                                    )
                                    out_values = vselect(
                                        summed_values, y_values_reg, cond_mask=lane_mask
                                    )
                                    store_mask = update_mask(valid_width, elem_bits=16)[
                                        0
                                    ]
                                    vstore(out_slot, 0, out_values, store_mask)
                                mem_copy(
                                    gm_out[
                                        row : row + 1, column : column + valid_width
                                    ],
                                    out_ub.next_read()[0:1, 0:valid_width],
                                )
                            else:
                                mem_copy(
                                    gm_out[
                                        row : row + 1, column : column + valid_width
                                    ],
                                    y_values[
                                        0:1, lane_offset : lane_offset + valid_width
                                    ],
                                )
                        else:
                            mem_copy(
                                gm_out[row : row + 1, column : column + valid_width],
                                y_values[0:1, lane_offset : lane_offset + valid_width],
                            )
        for invalid_index in cannbotdsl.range(block_idx, inv_total, block_num):
            row = gm_meta[inv_rows + invalid_index]
            self._copy_aligned_blocks(
                block_ub, gm_y, gm_out, row, 0, out_features // ALIGN
            )


# ============================================================================
# Program (run path / export path share this factory)
# ============================================================================


# aclnn 直连入口的编译期特化状态：build_program 编译 AddLoraEntry 前设置。
# @host 体在编译期被追踪执行，模块全局读取发生在追踪时刻，运行期执行编译产物。
_COMPILE_SPECIALIZE = None


class AddLoraEntry:
    """无参直连入口（python 直调与 ACLNN ``Owner().method()`` 直连共用）。

    tile 配置、has_weight_a 与 rank 经 _COMPILE_SPECIALIZE 在编译期固定（@host 体编译期被
    追踪执行，模块全局读取发生在追踪时刻，运行期执行编译产物）；H1/H2/H3 是
    运行期标量。launch 必须词法上位于 @host 体内（框架约束），故 b0/b1 序列各自内联。
    """

    @host
    def run_lora(
        self,
        gm_y,
        gm_x,
        gm_weight_b,
        gm_weight_a,
        gm_indices,
        gm_weight_a_ws,
        gm_weight_b_ws,
        gm_meta,
        gm_z2,
        gm_x_grouped,
        gm_out,
        scale,
        y_offset,
        layer_idx,
        group_count,
        cube_blocks,
        vector_blocks,
        workspace_rows,
        batch,
        in_features,
        lora_features,
        out_features,
    ):
        """B0 variant: both weight tensors; P1 meta first, P2 after P1.5, then P3.

        The AIC/AIV grid sizes, the workspace row count and H1/H2/H3 are runtime
        scalars; the compiled program therefore serves every batch/group_count and every shape.
        """
        cfg, has_weight_a, rank = _COMPILE_SPECIALIZE
        meta = AddLoraMetaKernel()
        meta.meta[1](gm_indices, gm_meta, batch, group_count, cfg.m_tile)
        zero = AddLoraZeroKernel(cfg)
        pack = AddLoraPackKernel(cfg, rank)
        perm = AddLoraPermuteKernel(cfg)
        gemm = AddLoraGemmKernel(cfg, has_weight_a, rank)
        epi = AddLoraEpilogueKernel(cfg)
        zero.zero[vector_blocks](gm_x_grouped, workspace_rows, in_features)
        pack.pack_lora[vector_blocks](
            gm_weight_b,
            gm_weight_a,
            gm_weight_a_ws,
            gm_weight_b_ws,
            layer_idx,
            group_count,
            in_features,
            lora_features,
        )
        perm.permute[vector_blocks](gm_x, gm_x_grouped, gm_meta, in_features)
        gemm.gemm_lora[cube_blocks](
            gm_x_grouped,
            gm_weight_a_ws,
            gm_weight_b_ws,
            gm_meta,
            gm_z2,
            in_features,
            lora_features,
        )
        epi.epilogue[vector_blocks](
            gm_y, gm_out, gm_z2, gm_meta, scale, y_offset, lora_features, out_features
        )

    @host
    def run_bgmv(
        self,
        gm_y,
        gm_x,
        gm_weight_b,
        gm_weight_a,
        gm_indices,
        gm_weight_a_ws,
        gm_weight_b_ws,
        gm_meta,
        gm_z2,
        gm_x_grouped,
        gm_out,
        scale,
        y_offset,
        layer_idx,
        group_count,
        cube_blocks,
        vector_blocks,
        workspace_rows,
        batch,
        in_features,
        lora_features,
        out_features,
    ):
        """B1 variant: signature aligned with run_lora (gm_weight_a/gm_weight_a_ws/gm_indices 占位但 meta 仍需)."""
        cfg, has_weight_a, rank = _COMPILE_SPECIALIZE
        meta = AddLoraMetaKernel()
        meta.meta[1](gm_indices, gm_meta, batch, group_count, cfg.m_tile)
        zero = AddLoraZeroKernel(cfg)
        pack = AddLoraPackKernel(cfg, rank)
        perm = AddLoraPermuteKernel(cfg)
        gemm = AddLoraGemmKernel(cfg, has_weight_a, rank)
        epi = AddLoraEpilogueKernel(cfg)
        zero.zero[vector_blocks](gm_x_grouped, workspace_rows, in_features)
        pack.pack_bgmv[vector_blocks](
            gm_weight_b, gm_weight_b_ws, layer_idx, group_count, lora_features
        )
        perm.permute[vector_blocks](gm_x, gm_x_grouped, gm_meta, in_features)
        gemm.gemm_bgmv[cube_blocks](
            gm_x_grouped, gm_weight_b_ws, gm_meta, gm_z2, lora_features
        )
        epi.epilogue[vector_blocks](
            gm_y, gm_out, gm_z2, gm_meta, scale, y_offset, lora_features, out_features
        )


# Compiled programs are bounded; evicted handles are closed explicitly.
_PROGRAMS = OrderedDict()
_PROGRAM_LOCK = threading.Lock()
_PROGRAM_IN_USE = {}
_PROGRAM_RETIRED = []


def _close_program(program):
    close = getattr(program, "close", None)
    if close is not None:
        close()


def _sync_close_program(program):
    npu = getattr(torch, "npu", None)
    if npu is not None:
        try:
            npu.synchronize()
        except Exception:
            pass
    _close_program(program)


def _clear_programs():
    with _PROGRAM_LOCK:
        for program in list(_PROGRAMS.values()) + list(_PROGRAM_RETIRED):
            _sync_close_program(program)
        _PROGRAMS.clear()
        _PROGRAM_RETIRED.clear()
        _PROGRAM_IN_USE.clear()


atexit.register(_clear_programs)


def _compile_key(cfg, has_weight_a, rank, device):
    """Exact compile key: device, rank plus tile configuration."""
    return (
        str(device),
        int(rank),
        bool(has_weight_a),
        int(cfg.m_tile),
        int(cfg.base_k),
        int(cfg.k_l1),
        int(cfg.n_chunk),
        int(cfg.l1_depth),
        int(cfg.l0_depth),
    )


def _tensor_specs(has_weight_a, rank):
    """Tensor contracts: y, x, weightB, [weightA], [weightA pack], weightB pack,
    meta, z2, x_grouped, out.

    batch / in_features / lora_features / out_features / group_count /
    layer_count and the pack lengths are dynamic; rank is compile-time
    because it sizes the on-chip buffers.  ``weightA`` is packed and
    zero-padded to ``in_features_pad = align(in_features, k_l1)`` by the DSL
    pack kernel, so the K loop has no tail; ``weightB`` and ``z2`` are padded
    to ``lora_features_pad = align(lora_features, n_chunk)`` so the N loop
    has no tail.
    """
    b_dim = Dim("batch", min=1, max=MAX_DYNAMIC)
    w_dim = Dim("group_count", min=1, max=MAX_W)
    l_dim = Dim("layer_count", min=1, max=MAX_L)
    h1_dim = Dim("in_features", min=ALIGN, max=MAX_DIM, multiple_of=ALIGN)
    h2_dim = Dim("lora_features", min=ALIGN, max=MAX_DIM, multiple_of=ALIGN)
    h3_dim = Dim("out_features", min=ALIGN, max=MAX_DIM, multiple_of=ALIGN)
    h1_pad_dim = Dim("H1_PAD", min=ALIGN, max=MAX_DIM, multiple_of=ALIGN)
    h2_pad_dim = Dim("H2_PAD", min=ALIGN, max=MAX_DIM, multiple_of=ALIGN)
    y_stride = Dim("Y_ROW_STRIDE", min=ALIGN, max=MAX_DYNAMIC)
    x_stride = Dim("X_ROW_STRIDE", min=ALIGN, max=MAX_DYNAMIC)
    meta_dim = Dim("META_N", min=1, max=MAX_DYNAMIC)
    pad_dim = Dim("TASK_PAD_ROWS", min=1, max=MAX_DYNAMIC)
    y_spec = TensorSpec((b_dim, h3_dim), dtypes.float16, stride=(y_stride, 1))
    x_spec = TensorSpec((b_dim, h1_dim), dtypes.float16, stride=(x_stride, 1))
    wb_spec = TensorSpec((w_dim, l_dim, h2_dim, rank), dtypes.float16)
    idx_spec = TensorSpec((b_dim,), dtypes.int32)
    wb_ws_spec = TensorSpec((w_dim, h2_pad_dim, rank), dtypes.float16)
    meta_spec = TensorSpec((meta_dim,), dtypes.int32)
    z2_spec = TensorSpec((pad_dim, h2_pad_dim), dtypes.float16)
    xg_spec = TensorSpec((pad_dim, h1_pad_dim), dtypes.float16)
    out_spec = TensorSpec((b_dim, h3_dim), dtypes.float16)
    if has_weight_a:
        wa_spec = TensorSpec((w_dim, l_dim, rank, h1_dim), dtypes.float16)
        wa_ws_spec = TensorSpec((w_dim, rank, h1_pad_dim), dtypes.float16)
        return (
            y_spec,
            x_spec,
            wb_spec,
            wa_spec,
            idx_spec,
            wa_ws_spec,
            wb_ws_spec,
            meta_spec,
            z2_spec,
            xg_spec,
            out_spec,
        )
    # b1 与 b0 签名对齐：weight_a 槽以 wb 同形 dummy，gm_weight_a_ws 槽以 gm_weight_b_ws 同形 dummy
    return (
        y_spec,
        x_spec,
        wb_spec,
        wb_spec,
        idx_spec,
        wb_ws_spec,
        wb_ws_spec,
        meta_spec,
        z2_spec,
        xg_spec,
        out_spec,
    )


@compile_cache
def build_program(m_tile, base_k, k_l1, n_chunk, has_weight_a, rank):
    """Shared compile factory for the run and export paths.

    ``scale`` (f32), ``y_offset``/``layer_idx``/``group_count``/``workspace_rows``/in_features/lora_features/out_features and the
    AIC/AIV grid sizes (i32) are runtime scalars; batch, group_count, layer_count and the pack lengths
    are dynamic extents.  The compile key is rank plus the tile configuration.

    编译目标统一为 AddLoraEntry；变体参数经 _COMPILE_SPECIALIZE 闭包固定。
    原始参数（cfg 拆散 + has_weight_a + rank）作为 CompileFactory 配置发布，
    @aclnn 体经别名绑定按运行期配置选择已编译变体。
    """
    global _COMPILE_SPECIALIZE
    cfg = TileConfig(
        m_tile=int(m_tile), base_k=int(base_k), k_l1=int(k_l1), n_chunk=int(n_chunk)
    )
    _COMPILE_SPECIALIZE = (cfg, bool(has_weight_a), int(rank))
    specs = _tensor_specs(has_weight_a, rank)
    entry = AddLoraEntry()
    run = entry.run_lora if has_weight_a else entry.run_bgmv
    return cannbotdsl.compile(
        run,
        *specs,
        float,
        dtypes.int32,
        dtypes.int32,
        dtypes.int32,
        dtypes.int32,
        dtypes.int32,
        dtypes.int32,
        dtypes.int32,
        dtypes.int32,
        dtypes.int32,
        dtypes.int32,
    )


def _get_program(cfg, has_weight_a, rank, device):
    """Return a cached ProviderCallable lease for this compile key."""
    key = _compile_key(cfg, has_weight_a, rank, device)
    with _PROGRAM_LOCK:
        program = _PROGRAMS.get(key)
        if program is None:
            program = build_program(
                cfg.m_tile, cfg.base_k, cfg.k_l1, cfg.n_chunk, has_weight_a, rank
            )
            _PROGRAMS[key] = program
            while len(_PROGRAMS) > PROGRAM_CACHE_LIMIT:
                _, evicted = _PROGRAMS.popitem(last=False)
                if _PROGRAM_IN_USE.get(id(evicted), 0) > 0:
                    _PROGRAM_RETIRED.append(evicted)
                else:
                    _sync_close_program(evicted)
        else:
            _PROGRAMS.move_to_end(key)
        _PROGRAM_IN_USE[id(program)] = _PROGRAM_IN_USE.get(id(program), 0) + 1
        return program


def _release_program(program):
    with _PROGRAM_LOCK:
        identity = id(program)
        count = _PROGRAM_IN_USE.get(identity, 0) - 1
        if count > 0:
            _PROGRAM_IN_USE[identity] = count
            return
        _PROGRAM_IN_USE.pop(identity, None)
        for index, retired in enumerate(_PROGRAM_RETIRED):
            if retired is program:
                _PROGRAM_RETIRED.pop(index)
                _sync_close_program(program)
                break


@export("add_lora")
def export_operator():
    """AOT export entry.

    Every ``(rank, has_weight_a)`` is compiled through the same ``build_program`` factory
    used by the run path, so the exported Provider contract is exactly the run
    contract and covers every legal shape.
    """
    for rank, has_weight_a in _EXPORT_VARIANTS:
        cfg, _ = select_config(1, 1, rank, has_weight_a)
        with build_program(
            cfg.m_tile, cfg.base_k, cfg.k_l1, cfg.n_chunk, has_weight_a, rank
        ):
            pass


# ============================================================================
# Public entry
# ============================================================================


def add_lora(
    y,
    x,
    weight_b,
    indices,
    weight_a=None,
    *,
    layer_idx=0,
    scale=1e-3,
    y_offset=0,
    y_slice_size=-1,
):
    """AddLora: grouped LoRA update; returns `out` ([batch, out_features], FP16, non-aliasing)."""
    batch, in_features, lora_features, out_features, rank, group_count, layer_count = (
        _validate(y, x, weight_b, indices, weight_a, layer_idx, y_offset, y_slice_size)
    )
    y_contig, x_contig, weight_b_contig, indices_contig, weight_a_contig = (
        _normalize_layouts(y, x, weight_b, indices, weight_a)
    )
    cfg, plan = select_config(batch, group_count, rank, weight_a is not None)
    aic_max, aiv_max = _device_core_budget(y_contig)

    device = y_contig.device
    h1_pad = _align_up(in_features, cfg.k_l1)
    h2_pad = _align_up(lora_features, cfg.n_chunk)
    scale_value = float(scale)
    y_offset_value = int(y_offset)
    layer_idx_value = int(layer_idx)
    cube_blocks_value = min(aic_max, plan.max_task_count)
    vector_blocks_value = min(aiv_max, batch)
    workspace_rows_value = plan.workspace_rows
    has_weight_a = weight_a is not None
    program = _get_program(cfg, has_weight_a, rank, device)

    try:
        with torch.npu.device(device):
            out = torch.empty((batch, out_features), dtype=torch.float16, device=device)
            meta = torch.empty((plan.meta_words,), dtype=torch.int32, device=device)
            z2 = torch.empty(
                (plan.workspace_rows, h2_pad), dtype=torch.float16, device=device
            )
            xg = torch.empty(
                (plan.workspace_rows, h1_pad), dtype=torch.float16, device=device
            )
            gm_weight_b_ws = torch.empty(
                (group_count, h2_pad, rank), dtype=torch.float16, device=device
            )
            gm_weight_a_ws = None
            if weight_a_contig is not None:
                gm_weight_a_ws = torch.empty(
                    (group_count, rank, h1_pad), dtype=torch.float16, device=device
                )

            if has_weight_a:
                program(
                    y_contig,
                    x_contig,
                    weight_b_contig,
                    weight_a_contig,
                    indices_contig,
                    gm_weight_a_ws,
                    gm_weight_b_ws,
                    meta,
                    z2,
                    xg,
                    out,
                    scale_value,
                    y_offset_value,
                    layer_idx_value,
                    group_count,
                    cube_blocks_value,
                    vector_blocks_value,
                    workspace_rows_value,
                    batch,
                    in_features,
                    lora_features,
                    out_features,
                )
            else:
                program(
                    y_contig,
                    x_contig,
                    weight_b_contig,
                    weight_b_contig,
                    indices_contig,
                    gm_weight_b_ws,
                    gm_weight_b_ws,
                    meta,
                    z2,
                    xg,
                    out,
                    scale_value,
                    y_offset_value,
                    layer_idx_value,
                    group_count,
                    cube_blocks_value,
                    vector_blocks_value,
                    workspace_rows_value,
                    batch,
                    in_features,
                    lora_features,
                    out_features,
                )
    finally:
        _release_program(program)
    return out


def run(
    y,
    x,
    weightB,
    indices,
    weightAOptional=None,
    layerIdx=0,
    scale=0.001,
    yOffset=0,
    ySliceSize=-1,
):
    """Fixed-runner entry (spec / case-CSV argument names)."""
    return add_lora(
        y,
        x,
        weightB,
        indices,
        weightAOptional,
        layer_idx=layerIdx,
        scale=scale,
        y_offset=yOffset,
        y_slice_size=ySliceSize,
    )
