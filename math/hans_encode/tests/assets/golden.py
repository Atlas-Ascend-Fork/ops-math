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
"""Standalone TTK TestSpec for small, deterministic hans_decode ST cases.

The input hook constructs valid HANS streams without calling hans_encode. The
golden retains the supplied byte-exact decoder and only adapts its interface
from the legacy registered context API to the standalone TestSpec API.
"""

import numpy as np

__spec__ = {"hans_decode": "HansDecodeTestSpec"}

MAGIC = 12138
BLOCK_SIZE = 64
STATE_COUNT = 4096
GROUP_COUNT = 64
PDF_LENGTH = 256
HEADER_BYTES = 512
DEVICE_START_IDX = 8
HOST_START_IDX = 64
MAX_CORE_COUNT = 56
RECORD_BITS = 16
GROUP_BITS_BYTES = 128
STATE_TAIL_BYTES = 8192
COUNTER_TAIL_BYTES = 256
TAIL_BYTES = STATE_TAIL_BYTES + COUNTER_TAIL_BYTES


def _raw_bytes(value):
    return np.ascontiguousarray(value).view(np.uint8).reshape(-1)


def _rank_tables(pdf):
    """Return symbol -> rank and rank -> symbol with stable symbol tie-break."""
    histogram = np.asarray(pdf, dtype=np.int64).reshape(-1)
    if histogram.size != PDF_LENGTH:
        raise ValueError("HANS pdf must contain exactly 256 elements")
    order = np.lexsort((np.arange(PDF_LENGTH, dtype=np.int64), -histogram))
    rank = np.empty(PDF_LENGTH, dtype=np.uint16)
    rank[order] = np.arange(PDF_LENGTH, dtype=np.uint16)
    return rank, order.astype(np.uint8)


def _decode_core(payload, value_count, rank_to_symbol):
    if len(payload) < TAIL_BYTES:
        raise ValueError("HANS compressed payload is shorter than its state tail")
    record_end = len(payload) - TAIL_BYTES
    states = np.frombuffer(
        payload[record_end : record_end + STATE_TAIL_BYTES], dtype="<u2"
    ).astype(np.uint32)
    counters = np.frombuffer(
        payload[record_end + STATE_TAIL_BYTES :], dtype="<i4"
    ).astype(np.int32)
    tile_count = (value_count + STATE_COUNT - 1) // STATE_COUNT
    decoded = np.empty(value_count, dtype=np.uint8)
    for tile_index in range(tile_count - 1, -1, -1):
        bits_start = record_end - GROUP_BITS_BYTES
        if bits_start < 0:
            raise ValueError("HANS payload has a truncated group-width record")
        bits = np.frombuffer(payload[bits_start:record_end], dtype="<u2").astype(
            np.int32
        )
        tile_values = min(STATE_COUNT, value_count - tile_index * STATE_COUNT)
        active_groups = (tile_values + BLOCK_SIZE - 1) // BLOCK_SIZE
        overflow = np.zeros(GROUP_COUNT, dtype=bool)
        for group in range(active_groups):
            width = int(bits[group])
            if width < 1 or width > 8:
                raise ValueError("HANS payload contains an invalid group width")
            overflow[group] = counters[group] < width or (
                counters[group] == width and tile_index > 0
            )
        overflow_bytes = int(overflow[:active_groups].sum()) * BLOCK_SIZE * 2
        record_start = bits_start - overflow_bytes
        if record_start < 0:
            raise ValueError("HANS payload has a truncated overflow record")
        words = np.frombuffer(payload[record_start:bits_start], dtype="<u2")
        word_offset = 0
        base = tile_index * STATE_COUNT
        for group in range(active_groups):
            begin = group * BLOCK_SIZE
            end = begin + BLOCK_SIZE
            width = int(bits[group])
            current = states[begin:end].astype(np.uint64)
            if overflow[group]:
                low = words[word_offset : word_offset + BLOCK_SIZE].astype(np.uint64)
                word_offset += BLOCK_SIZE
                current = (current << RECORD_BITS) | low
                counters[group] = counters[group] - width + RECORD_BITS
            else:
                counters[group] -= width
            rank = current & ((1 << width) - 1)
            states[begin:end] = (current >> width).astype(np.uint32)
            count = min(BLOCK_SIZE, tile_values - begin)
            decoded[base + begin : base + begin + count] = rank_to_symbol[rank[:count]]
        record_end = record_start
    if record_end != 0 or np.any(states) or np.any(counters):
        raise ValueError("HANS payload state does not reduce to its initial state")
    return decoded


def _decode(mantissa, fixed, var, pdf, reshuff, width, value_count):
    """Rebuild original values from a HANS stream, preserving all raw bits."""
    mantissa_raw = _raw_bytes(mantissa)
    if mantissa_raw.size % (width - 1):
        raise ValueError("HANS mantissa byte size is invalid")
    if mantissa_raw.size // (width - 1) < value_count:
        raise ValueError("HANS mantissa input is smaller than the decode output")
    fixed_raw = _raw_bytes(fixed)
    var_raw = _raw_bytes(var)
    if fixed_raw.size < HEADER_BYTES:
        raise ValueError("HANS fixed input is shorter than its header")
    header = fixed_raw[:HEADER_BYTES].view("<i4")
    if int(header[0]) != MAGIC:
        raise ValueError("HANS fixed input has an invalid magic value")
    cores = int(header[1])
    loops = int(header[2])
    if (
        cores < 1
        or cores > MAX_CORE_COUNT
        or loops * BLOCK_SIZE > value_count
        or loops < 1
    ):
        raise ValueError("HANS fixed input has inconsistent core or loop metadata")
    _, rank_to_symbol = _rank_tables(pdf)
    covered = loops * BLOCK_SIZE
    loops_per_core, extra_loops = divmod(loops, cores)
    slot = (fixed_raw.size - HEADER_BYTES) // cores
    symbols = np.zeros(value_count, dtype=np.uint8)
    value_offset = 0
    var_offset = 0
    compact_offset = HEADER_BYTES
    for core in range(cores):
        core_loops = loops_per_core + (extra_loops if core == cores - 1 else 0)
        core_values = core_loops * BLOCK_SIZE
        host_values = int(header[HOST_START_IDX + core])
        payload_bytes = int(header[DEVICE_START_IDX + core])
        compressed_values = core_values - host_values
        if (
            host_values < 0
            or compressed_values < 0
            or var_offset + host_values > var_raw.size
        ):
            raise ValueError("HANS fixed input describes an inconsistent host suffix")
        payload_offset = compact_offset if reshuff else HEADER_BYTES + core * slot
        if payload_bytes:
            if payload_offset + payload_bytes > fixed_raw.size:
                raise ValueError("HANS fixed input has a truncated compressed payload")
            payload = fixed_raw[
                payload_offset : payload_offset + payload_bytes
            ].tobytes()
            symbols[value_offset : value_offset + compressed_values] = _decode_core(
                payload, compressed_values, rank_to_symbol
            )
        if reshuff:
            compact_offset += payload_bytes
        if host_values:
            symbols[value_offset + compressed_values : value_offset + core_values] = (
                var_raw[var_offset : var_offset + host_values]
            )
            var_offset += host_values
        value_offset += core_values
    if value_offset != covered:
        raise ValueError("HANS fixed input core layout does not match its loop count")
    result_raw = np.zeros(value_count * width, dtype=np.uint8).reshape(
        value_count, width
    )
    result_raw[:covered, :-1] = mantissa_raw[: covered * (width - 1)].reshape(
        covered, width - 1
    )
    result_raw[:covered, -1] = symbols[:covered]
    return result_raw.reshape(-1)


def _output_shape(kwargs):
    shapes = kwargs.get("output_ori_shapes") or kwargs.get("output_shapes")
    if not shapes:
        raise ValueError("hans_decode golden requires output_ori_shapes")
    return tuple(int(dim) for dim in shapes[0])


def hans_decode_golden(mantissa, fixed, var, pdf, reshuff=False, **kwargs):
    """TestSpec golden: (mantissa, fixed, var, pdf, reshuff) -> output."""
    from ttk.utilities import resolve_numpy_dtypes

    out_shape = _output_shape(kwargs)
    value_count = int(np.prod(out_shape, dtype=np.int64))
    out_dtypes = kwargs.get("output_dtypes") or (mantissa.dtype,)
    out_dtype = np.dtype(resolve_numpy_dtypes(out_dtypes)[0])
    raw = _decode(
        mantissa, fixed, var, pdf, bool(reshuff), out_dtype.itemsize, value_count
    )
    return [raw.view(out_dtype).reshape(out_shape)]


def _view_like(raw, template):
    raw_bytes = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1)
    if raw_bytes.nbytes != template.nbytes:
        raise ValueError(
            f"Generated HANS input has {raw_bytes.nbytes} bytes, expected {template.nbytes} "
            "bytes; check the CSV shapes"
        )
    return raw_bytes.view(template.dtype).reshape(template.shape).copy()


def _simple_payload(value_count):
    """Encode rank 1 with one-bit groups and no overflow words.

    All PDF entries are one, so stable ranking maps rank 1 to symbol byte 1.
    These fixtures cover at most sixteen tiles and therefore fit the uint16
    state tail without overflow records.
    """
    if value_count == 0:
        return b""
    if value_count % BLOCK_SIZE:
        raise ValueError("The simple HANS fixture requires complete 64-value groups")
    tile_count = (value_count + STATE_COUNT - 1) // STATE_COUNT
    if tile_count > RECORD_BITS:
        raise ValueError("The simple HANS fixture supports at most sixteen tiles")
    records = []
    group_tile_counts = np.zeros(GROUP_COUNT, dtype=np.int32)
    for tile_index in range(tile_count):
        tile_values = min(STATE_COUNT, value_count - tile_index * STATE_COUNT)
        active_groups = tile_values // BLOCK_SIZE
        bits = np.zeros(GROUP_COUNT, dtype="<u2")
        bits[:active_groups] = 1
        group_tile_counts[:active_groups] += 1
        records.append(bits.tobytes())
    states = np.zeros(STATE_COUNT, dtype="<u2")
    counters = np.zeros(GROUP_COUNT, dtype="<i4")
    for group in range(GROUP_COUNT):
        active_tiles = int(group_tile_counts[group])
        if active_tiles:
            begin = group * BLOCK_SIZE
            states[begin : begin + BLOCK_SIZE] = (1 << active_tiles) - 1
            counters[group] = active_tiles
    return b"".join(records) + states.tobytes() + counters.tobytes()


def _case_layout(testcase_name, value_count):
    if value_count <= 0 or value_count % BLOCK_SIZE:
        raise ValueError("hans_decode ST output must contain complete 64-value groups")
    if "_mixed_" in testcase_name:
        mode = "mixed"
    elif "_var_" in testcase_name:
        mode = "var"
    elif "_fixed_" in testcase_name:
        mode = "fixed"
    else:
        raise ValueError("testcase_name must contain _fixed_, _var_, or _mixed_")
    cores = 2 if "2core" in testcase_name else 1
    loops = value_count // BLOCK_SIZE
    if loops % cores:
        raise ValueError("The small ST fixtures require equal loops per core")
    core_values = value_count // cores
    if mode == "var":
        host_values = core_values
    elif mode == "mixed":
        host_values = core_values // 2
    else:
        host_values = 0
    if host_values % BLOCK_SIZE:
        raise ValueError("The mixed fixture requires a complete-group var suffix")
    return mode, cores, core_values, host_values


def hans_decode_input(mantissa, fixed, var, pdf, reshuff=False, **kwargs):
    """Generate deterministic fixed-only, var-only, or mixed valid HANS inputs."""
    out_shape = _output_shape(kwargs)
    value_count = int(np.prod(out_shape, dtype=np.int64))
    width = mantissa.dtype.itemsize
    mode, cores, core_values, host_values = _case_layout(
        kwargs.get("testcase_name", ""), value_count
    )
    encoded_values = core_values - host_values

    mantissa_raw = (
        (np.arange(value_count * (width - 1), dtype=np.uint64) * 151 + 37) & 0xFF
    ).astype(np.uint8)
    safe_symbols = np.array([0x3E, 0x3F, 0x40, 0x41, 0x42, 0x3D], dtype=np.uint8)
    var_chunks = []
    payloads = []
    for core in range(cores):
        if host_values:
            host = safe_symbols[np.arange(host_values) % safe_symbols.size].copy()
            var_chunks.append(host)
        payloads.append(_simple_payload(encoded_values))

    fixed_raw = np.zeros(fixed.nbytes, dtype=np.uint8)
    header = fixed_raw[:HEADER_BYTES].view("<i4")
    header[0] = MAGIC
    header[1] = cores
    header[2] = value_count // BLOCK_SIZE
    header[3] = encoded_values * cores // BLOCK_SIZE
    header[4] = host_values * cores // BLOCK_SIZE
    slot = (fixed.nbytes - HEADER_BYTES) // cores
    compact_offset = HEADER_BYTES
    for core, payload in enumerate(payloads):
        header[DEVICE_START_IDX + core] = len(payload)
        header[HOST_START_IDX + core] = host_values
        payload_offset = compact_offset if reshuff else HEADER_BYTES + core * slot
        if payload_offset + len(payload) > fixed_raw.size:
            raise ValueError(
                "The CSV fixed tensor is too small for the generated HANS payload"
            )
        fixed_raw[payload_offset : payload_offset + len(payload)] = np.frombuffer(
            payload, dtype=np.uint8
        )
        compact_offset += len(payload)

    if mode == "fixed":
        var_raw = np.zeros(var.nbytes, dtype=np.uint8)
    else:
        var_raw = (
            np.concatenate(var_chunks) if var_chunks else np.zeros(0, dtype=np.uint8)
        )
    pdf_array = np.ones_like(pdf, dtype=np.int32)
    if pdf_array.size != PDF_LENGTH:
        raise ValueError("The CSV pdf tensor must contain 256 elements")
    return (
        _view_like(mantissa_raw, mantissa),
        _view_like(fixed_raw, fixed),
        _view_like(var_raw, var),
        pdf_array,
    )


class HansDecodeTestSpec:
    golden = staticmethod(hans_decode_golden)
    customize_inputs = staticmethod(hans_decode_input)
    tolerance = {
        "float16": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
    }
