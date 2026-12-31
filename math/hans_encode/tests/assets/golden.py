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

import numpy as np
import torch


__golden__ = {
    "kernel": {
        "hans_encode": "hans_encode_golden",
    },
    "aclnn": {
        "aclnnHansEncode": "aclnn_hans_encode_golden",
    },
}

__spec__ = {
    "hans_encode": "HansEncodeKernelSpec",
    "aclnnHansEncode": "HansEncodeAclnnSpec",
    "torch_npu.npu_hans_encode": "TorchNpuHansEncodeSpec",
}

MAGIC = 12138
BLOCK_SIZE = 64
STATE_COUNT = 4096
GROUP_COUNT = 64
PDF_LENGTH = 256
HEADER_BYTES = 512
HEADER_INT32_COUNT = 128
DEVICE_START_IDX = 8
HOST_START_IDX = 64
MAX_CORE_COUNT = 56
RECORD_BITS = 16
GROUP_BITS_BYTES = 128
STATE_TAIL_BYTES = 8192
COUNTER_TAIL_BYTES = 256
TAIL_BYTES = STATE_TAIL_BYTES + COUNTER_TAIL_BYTES
UINT32_MASK = 0xFFFFFFFF
UINT16_MASK = 0xFFFF

_TOLERANCE = {
    # HANS 为无损压缩编码，按原始字节进行二进制一致性比较。
    "float16": {"standard": "binary_equal"},
    "bfloat16": {"standard": "binary_equal"},
    "float32": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
}


def _is_torch_tensor(value):
    return isinstance(value, torch.Tensor)


def _to_cpu_tensor(value):
    """ndarray/Tensor bridge only; no NumPy reference arithmetic."""
    if _is_torch_tensor(value):
        return value.detach().cpu().contiguous()
    array = np.ascontiguousarray(value)
    return torch.from_numpy(array.copy())


def _raw_bytes(value):
    if _is_torch_tensor(value):
        return value.detach().cpu().contiguous().view(-1).view(torch.uint8)
    array = np.ascontiguousarray(value).view(np.uint8).reshape(-1)
    return torch.from_numpy(array.copy())


def _dtype_bytes(value):
    if _is_torch_tensor(value):
        return value.element_size()
    return np.asarray(value).dtype.itemsize


def _shape(value):
    return (
        tuple(value.shape)
        if _is_torch_tensor(value)
        else tuple(np.asarray(value).shape)
    )


def _empty_like_output(output, raw):
    """Torch byte tensor -> declared output, with NumPy only as ndarray serializer."""
    raw = raw.detach().cpu().contiguous().to(torch.uint8)
    if _is_torch_tensor(output):
        if raw.numel() == 0:
            return torch.empty_like(output)
        return raw.view(output.dtype).reshape(output.shape)
    array = raw.numpy().view(np.asarray(output).dtype)
    return array.reshape(np.asarray(output).shape)


def _empty_from_shape(dtype, shape, raw):
    array = raw.detach().cpu().contiguous().numpy().view(np.dtype(dtype))
    return array.reshape(tuple(int(dim) for dim in shape))


def _output_shapes(kwargs):
    # Kernel Golden receives output_ori_shapes from the local TTK Golden path.
    # Remote Kernel third_party receives only named inputs + attributes, so the
    # static CSV delivery carries the same declaration as TTK-internal metadata.
    return (
        kwargs.get("output_shapes")
        or kwargs.get("output_ori_shapes")
        or kwargs.get("@hans_output_shapes")
        or []
    )


def _third_party_output_shapes(kwargs):
    shapes = _output_shapes(kwargs)
    if not shapes:
        raise ValueError(
            "Kernel third_party requires @hans_output_shapes in the TTK attribute pool"
        )
    return shapes


def _le_bytes(value, numpy_dtype):
    """Serialize integer values explicitly as little-endian; no NumPy math."""
    array = value.detach().cpu().contiguous().numpy().astype(numpy_dtype, copy=False)
    return array.tobytes()


def _bytes_to_torch(data):
    return torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy())


def _le_tensor(raw, numpy_dtype):
    array = _raw_bytes(raw).numpy().tobytes()
    return torch.from_numpy(np.frombuffer(array, dtype=numpy_dtype).copy()).to(
        torch.int64
    )


def _rank_tables(pdf):
    histogram = _to_cpu_tensor(pdf).to(torch.int64).reshape(-1)
    if histogram.numel() != PDF_LENGTH:
        raise ValueError("HANS pdf must contain exactly 256 elements")
    if torch.any(histogram < 0).item():
        raise ValueError("HANS pdf frequencies must be non-negative")
    # Stable descending sort preserves ascending symbol order for equal counts,
    # matching BuildStableRank/BuildRankToSymbol in the arch35 kernels.
    order = torch.argsort(histogram, descending=True, stable=True)
    rank = torch.empty(PDF_LENGTH, dtype=torch.int64)
    rank[order] = torch.arange(PDF_LENGTH, dtype=torch.int64)
    return rank, order


def _symbols_and_mantissa(input_tensor):
    raw = _raw_bytes(input_tensor)
    width = _dtype_bytes(input_tensor)
    if width not in (2, 4):
        raise ValueError("HANS supports only 2-byte and 4-byte floating types")
    values = raw.reshape(-1, width)
    symbols = values[:, -1].clone()
    mantissa = values[:, :-1].reshape(-1).clone()
    return symbols, mantissa, width


def _bits_for_max_rank(maximum):
    thresholds = torch.tensor([2, 4, 8, 16, 32, 64, 128], dtype=torch.int64)
    return 1 + (maximum >= thresholds).to(torch.int64).sum()


def _encode_tile(tile_ranks, states, counters):
    process_count = tile_ranks.numel()
    if process_count % BLOCK_SIZE != 0:
        raise ValueError("HANS tile value count must be a multiple of 64")
    padded = torch.zeros(STATE_COUNT, dtype=torch.int64)
    padded[:process_count] = tile_ranks.to(torch.int64)
    # The on-wire contract requires every inactive partial-tile group to be 0.
    bits = torch.zeros(GROUP_COUNT, dtype=torch.int64)
    active_groups = process_count // BLOCK_SIZE
    for group in range(active_groups):
        begin = group * BLOCK_SIZE
        end = begin + BLOCK_SIZE
        maximum = padded[begin:end].max()
        bits[group] = _bits_for_max_rank(maximum)

    overflow_words = []
    for group in range(active_groups):
        begin = group * BLOCK_SIZE
        end = begin + BLOCK_SIZE
        width = int(bits[group].item())
        updated = ((states[begin:end] << width) + padded[begin:end]) & UINT32_MASK
        states[begin:end] = updated
        counters[group] += width
        if counters[group].item() > RECORD_BITS:
            overflow_words.append(states[begin:end] & UINT16_MASK)
            states[begin:end] = (states[begin:end] >> RECORD_BITS) & UINT32_MASK
            counters[group] -= RECORD_BITS

    if overflow_words:
        prefix = _le_bytes(torch.cat(overflow_words), "<u2")
    else:
        prefix = b""
    return prefix + _le_bytes(bits, "<u2")


def _encode_core(ranks, capacity):
    if capacity < TAIL_BYTES:
        return b"", 0
    states = torch.zeros(STATE_COUNT, dtype=torch.int64)
    counters = torch.zeros(GROUP_COUNT, dtype=torch.int64)
    records = bytearray()
    committed = 0
    for offset in range(0, ranks.numel(), STATE_COUNT):
        trial_states = states.clone()
        trial_counters = counters.clone()
        tile = ranks[offset : offset + STATE_COUNT]
        record = _encode_tile(tile, trial_states, trial_counters)
        if len(records) + len(record) + TAIL_BYTES > capacity:
            break
        records.extend(record)
        states = trial_states
        counters = trial_counters
        committed += tile.numel()
    records.extend(_le_bytes(states & UINT16_MASK, "<u2"))
    records.extend(_le_bytes(counters, "<i4"))
    return bytes(records), committed


def _ascend950_core_count(value_count, kwargs):
    soc = str(
        kwargs.get("short_soc_version") or kwargs.get("full_soc_version") or "ascend950"
    ).lower()
    if "950" not in soc and "960" not in soc:
        raise ValueError(
            "This golden implements the Ascend 950/960 family HANS bitstream only"
        )
    aiv_count = int(kwargs.get("aiv_core_count", MAX_CORE_COUNT))
    if aiv_count <= 0:
        raise ValueError("aiv_core_count must be positive")
    return max(1, min(value_count // 32768, aiv_count, MAX_CORE_COUNT))


def _store_bytes(destination, offset, data):
    source = _bytes_to_torch(data)
    end = offset + source.numel()
    if end > destination.numel():
        raise ValueError("HANS output capacity is smaller than the encoded payload")
    destination[offset:end] = source


def _encode(input_tensor, pdf, statistic, reshuff, output_templates, kwargs):
    symbols, mantissa_raw, width = _symbols_and_mantissa(input_tensor)
    if symbols.numel() < 32768 or symbols.numel() % BLOCK_SIZE:
        raise ValueError("HANS input count must be >=32768 and divisible by 64")
    if statistic:
        effective_pdf = torch.bincount(
            symbols.to(torch.int64), minlength=PDF_LENGTH
        ).to(torch.int32)
    else:
        effective_pdf = _to_cpu_tensor(pdf).to(torch.int32).reshape(-1).clone()
    ranks, _ = _rank_tables(effective_pdf)
    encoded_ranks = ranks[symbols.to(torch.int64)]

    fixed_template, var_template = output_templates[2], output_templates[3]
    fixed_raw = torch.zeros(_raw_bytes(fixed_template).numel(), dtype=torch.uint8)
    var_raw = torch.zeros(_raw_bytes(var_template).numel(), dtype=torch.uint8)
    if fixed_raw.numel() < HEADER_BYTES:
        raise ValueError("HANS fixed output must reserve at least 512 bytes")

    cores = _ascend950_core_count(symbols.numel(), kwargs)
    loops = symbols.numel() // BLOCK_SIZE
    loops_per_core, extra_loops = divmod(loops, cores)
    slot, slot_remainder = divmod(fixed_raw.numel() - HEADER_BYTES, cores)
    header = torch.zeros(HEADER_INT32_COUNT, dtype=torch.int32)
    header[0:5] = torch.tensor([MAGIC, cores, loops, 0, 0], dtype=torch.int32)
    var_offset = 0
    compact_offset = HEADER_BYTES
    value_offset = 0
    for core in range(cores):
        core_loops = loops_per_core + (extra_loops if core == cores - 1 else 0)
        core_values = core_loops * BLOCK_SIZE
        capacity = slot + (slot_remainder if core == cores - 1 else 0)
        core_ranks = encoded_ranks[value_offset : value_offset + core_values]
        payload, committed = _encode_core(core_ranks, capacity)
        remaining = core_values - committed
        header[DEVICE_START_IDX + core] = len(payload)
        header[HOST_START_IDX + core] = remaining
        header[3] += committed // BLOCK_SIZE
        header[4] += remaining // BLOCK_SIZE
        payload_offset = compact_offset if reshuff else HEADER_BYTES + core * slot
        if payload:
            _store_bytes(fixed_raw, payload_offset, payload)
        if reshuff:
            compact_offset += len(payload)
        if remaining:
            if var_offset + remaining > var_raw.numel():
                raise ValueError(
                    "HANS var output is too small for the uncompressed suffix"
                )
            suffix = symbols[value_offset + committed : value_offset + core_values]
            var_raw[var_offset : var_offset + remaining] = suffix
            var_offset += remaining
        value_offset += core_values

    _store_bytes(fixed_raw, 0, _le_bytes(header, "<i4"))
    pdf_result = effective_pdf.reshape(_shape(pdf))
    mantissa_buffer = torch.zeros(
        _raw_bytes(output_templates[1]).numel(), dtype=torch.uint8
    )
    if mantissa_buffer.numel() != mantissa_raw.numel():
        raise ValueError("HANS mantissa output byte size does not match the input")
    mantissa_buffer[:] = mantissa_raw
    return pdf_result, mantissa_buffer, fixed_raw, var_raw


def _decode_core(payload, value_count, rank_to_symbol):
    payload = _raw_bytes(payload)
    if payload.numel() < TAIL_BYTES:
        raise ValueError("HANS compressed payload is shorter than its state tail")
    record_end = payload.numel() - TAIL_BYTES
    states = _le_tensor(payload[record_end : record_end + STATE_TAIL_BYTES], "<u2")
    counters = _le_tensor(payload[record_end + STATE_TAIL_BYTES :], "<i4")
    if value_count % BLOCK_SIZE != 0:
        raise ValueError("HANS encoded value count must be a multiple of 64")
    tile_count = value_count // STATE_COUNT + (value_count % STATE_COUNT != 0)
    decoded = torch.empty(value_count, dtype=torch.uint8)
    for tile_index in range(tile_count - 1, -1, -1):
        bits_start = record_end - GROUP_BITS_BYTES
        if bits_start < 0:
            raise ValueError("HANS payload has a truncated group-width record")
        bits = _le_tensor(payload[bits_start:record_end], "<u2")
        tile_values = min(STATE_COUNT, value_count - tile_index * STATE_COUNT)
        active_groups = tile_values // BLOCK_SIZE
        if torch.any(bits[active_groups:] != 0).item():
            raise ValueError("HANS partial tile has non-zero inactive group bits")
        overflow = torch.zeros(GROUP_COUNT, dtype=torch.bool)
        for group in range(active_groups):
            width = int(bits[group].item())
            if width < 1 or width > 8:
                raise ValueError("HANS payload contains an invalid group width")
            # Latest decoder: only tiles after the first may overflow.
            overflow[group] = tile_index > 0 and counters[group].item() <= width
        overflow_count = int(overflow[:active_groups].to(torch.int64).sum().item())
        overflow_bytes = overflow_count * BLOCK_SIZE * 2
        record_start = bits_start - overflow_bytes
        if record_start < 0:
            raise ValueError("HANS payload has a truncated overflow record")
        words = _le_tensor(payload[record_start:bits_start], "<u2")
        word_offset = 0
        base = tile_index * STATE_COUNT
        for group in range(active_groups):
            begin = group * BLOCK_SIZE
            end = begin + BLOCK_SIZE
            width = int(bits[group].item())
            current = states[begin:end].clone()
            if overflow[group].item():
                low = words[word_offset : word_offset + BLOCK_SIZE]
                word_offset += BLOCK_SIZE
                current = ((current << RECORD_BITS) | low) & UINT32_MASK
                counters[group] = counters[group] - width + RECORD_BITS
            else:
                counters[group] -= width
            if tile_index == 0 and counters[group].item() != 0:
                raise ValueError("HANS first tile does not rewind its counter to zero")
            rank = current & ((1 << width) - 1)
            states[begin:end] = (current >> width) & UINT32_MASK
            count = min(BLOCK_SIZE, tile_values - begin)
            decoded[base + begin : base + begin + count] = rank_to_symbol[
                rank[:count]
            ].to(torch.uint8)
        if tile_index == 0 and torch.any(counters[active_groups:] != 0).item():
            raise ValueError("HANS inactive group counter is non-zero")
        record_end = record_start
    if (
        record_end != 0
        or torch.any(states != 0).item()
        or torch.any(counters != 0).item()
    ):
        raise ValueError("HANS payload state does not reduce to its initial state")
    return decoded


def _decode(mantissa, fixed, var, pdf, reshuff, output_template):
    width = _dtype_bytes(output_template)
    mantissa_raw = _raw_bytes(mantissa)
    if width <= 1 or mantissa_raw.numel() % (width - 1):
        raise ValueError("HANS mantissa byte size is invalid")
    value_count = mantissa_raw.numel() // (width - 1)
    fixed_raw = _raw_bytes(fixed)
    var_raw = _raw_bytes(var)
    if fixed_raw.numel() < HEADER_BYTES:
        raise ValueError("HANS fixed input is shorter than its header")
    header = _le_tensor(fixed_raw[:HEADER_BYTES], "<i4")
    if int(header[0].item()) != MAGIC:
        raise ValueError("HANS fixed input has an invalid magic value")
    cores = int(header[1].item())
    loops = int(header[2].item())
    if cores < 1 or cores > MAX_CORE_COUNT or loops * BLOCK_SIZE != value_count:
        raise ValueError("HANS fixed input has inconsistent core or loop metadata")
    _, rank_to_symbol = _rank_tables(pdf)
    loops_per_core, extra_loops = divmod(loops, cores)
    slot = (fixed_raw.numel() - HEADER_BYTES) // cores
    symbols = torch.empty(value_count, dtype=torch.uint8)
    value_offset = 0
    var_offset = 0
    compact_offset = HEADER_BYTES
    for core in range(cores):
        core_loops = loops_per_core + (extra_loops if core == cores - 1 else 0)
        core_values = core_loops * BLOCK_SIZE
        host_values = int(header[HOST_START_IDX + core].item())
        payload_bytes = int(header[DEVICE_START_IDX + core].item())
        compressed_values = core_values - host_values
        payload_offset = compact_offset if reshuff else HEADER_BYTES + core * slot
        if payload_bytes:
            payload = fixed_raw[payload_offset : payload_offset + payload_bytes]
            if payload.numel() != payload_bytes:
                raise ValueError("HANS payload exceeds the fixed input")
            symbols[value_offset : value_offset + compressed_values] = _decode_core(
                payload, compressed_values, rank_to_symbol
            )
        if reshuff:
            compact_offset += payload_bytes
        if host_values:
            suffix = var_raw[var_offset : var_offset + host_values]
            if suffix.numel() != host_values:
                raise ValueError("HANS var suffix exceeds the var input")
            symbols[value_offset + compressed_values : value_offset + core_values] = (
                suffix
            )
            var_offset += host_values
        value_offset += core_values
    result_raw = torch.empty(value_count * width, dtype=torch.uint8).reshape(
        value_count, width
    )
    result_raw[:, :-1] = mantissa_raw.reshape(value_count, width - 1)
    result_raw[:, -1] = symbols
    return result_raw.reshape(-1)


def hans_encode_golden(input_tensor, pdf, *, statistic=False, reshuff=False, **kwargs):
    shapes = _output_shapes(kwargs)
    if len(shapes) != 4:
        raise ValueError("Kernel HansEncode Golden requires four output shapes")
    if _is_torch_tensor(input_tensor):
        templates = [torch.empty(shapes[0], dtype=torch.int32)]
        templates.extend(
            torch.empty(shapes[index], dtype=input_tensor.dtype) for index in (1, 2, 3)
        )
    else:
        dtype = np.asarray(input_tensor).dtype
        templates = [np.empty(shapes[0], dtype=np.int32)]
        templates.extend(np.empty(shapes[index], dtype=dtype) for index in (1, 2, 3))
    pdf_result, mantissa_raw, fixed_raw, var_raw = _encode(
        input_tensor, pdf, bool(statistic), bool(reshuff), templates, kwargs
    )
    if _is_torch_tensor(input_tensor):
        return [
            pdf_result,
            _empty_like_output(templates[1], mantissa_raw),
            _empty_like_output(templates[2], fixed_raw),
            _empty_like_output(templates[3], var_raw),
        ]
    dtype = np.asarray(input_tensor).dtype
    return [
        pdf_result.numpy(),
        _empty_from_shape(dtype, shapes[1], mantissa_raw),
        _empty_from_shape(dtype, shapes[2], fixed_raw),
        _empty_from_shape(dtype, shapes[3], var_raw),
    ]


def aclnn_hans_encode_golden(
    inputTensor, pdfRef, statistic, reshuff, mantissaOut, fixedOut, varOut, **kwargs
):
    templates = [pdfRef, mantissaOut, fixedOut, varOut]
    pdf_result, mantissa_raw, fixed_raw, var_raw = _encode(
        inputTensor, pdfRef, bool(statistic), bool(reshuff), templates, kwargs
    )
    return [
        pdf_result.to(pdfRef.dtype).reshape(pdfRef.shape),
        _empty_like_output(mantissaOut, mantissa_raw),
        _empty_like_output(fixedOut, fixed_raw),
        _empty_like_output(varOut, var_raw),
    ]


def torch_npu_hans_encode_golden(
    input, statistic=False, reshuff=False, out=None, **kwargs
):
    pdf_result, mantissa_raw, fixed_raw, var_raw = _encode(
        input, out[0], statistic, reshuff, out, kwargs
    )
    return [
        pdf_result,
        _empty_like_output(out[1], mantissa_raw),
        _empty_like_output(out[2], fixed_raw),
        _empty_like_output(out[3], var_raw),
    ]


def _defined_stream_compare(
    actual_fixed, actual_var, expected_fixed, expected_var, reshuff
):
    """Compare independent Golden bytes only for the format-defined segments.

    Reserved/unused fixed slots and unused var tails are deliberately excluded.
    The expected Header supplies the segment contract; no roundtrip result is
    used to manufacture or replace these expected bytes.
    """
    actual_fixed = _raw_bytes(actual_fixed)
    actual_var = _raw_bytes(actual_var)
    expected_fixed = _raw_bytes(expected_fixed)
    expected_var = _raw_bytes(expected_var)
    if (
        actual_fixed.numel() != expected_fixed.numel()
        or actual_var.numel() != expected_var.numel()
    ):
        return False, False, "NPU and Golden fixed/var buffer byte sizes differ"
    if expected_fixed.numel() < HEADER_BYTES:
        return False, False, "Golden fixed output is shorter than the HANS Header"

    actual_header = _le_tensor(actual_fixed[:HEADER_BYTES], "<i4")
    expected_header = _le_tensor(expected_fixed[:HEADER_BYTES], "<i4")
    cores = int(expected_header[1].item())
    if cores < 1 or cores > MAX_CORE_COUNT:
        return False, False, "Golden Header contains an invalid core count"

    defined_indexes = list(range(5))
    defined_indexes += [DEVICE_START_IDX + core for core in range(cores)]
    defined_indexes += [HOST_START_IDX + core for core in range(cores)]
    header_matches = torch.equal(
        actual_header[defined_indexes], expected_header[defined_indexes]
    )
    fixed_matches = header_matches
    var_matches = header_matches
    problems = [] if header_matches else ["defined Header fields differ"]
    slot = (expected_fixed.numel() - HEADER_BYTES) // cores
    compact_offset = HEADER_BYTES
    meaningful_var = 0
    for core in range(cores):
        payload_bytes = int(expected_header[DEVICE_START_IDX + core].item())
        host_values = int(expected_header[HOST_START_IDX + core].item())
        payload_offset = compact_offset if reshuff else HEADER_BYTES + core * slot
        if payload_bytes < 0 or payload_offset < HEADER_BYTES:
            fixed_matches = False
            problems.append(f"core {core} has an invalid Golden payload range")
        else:
            payload_end = payload_offset + payload_bytes
            if payload_end > expected_fixed.numel():
                fixed_matches = False
                problems.append(f"core {core} Golden payload exceeds fixed output")
            elif not torch.equal(
                actual_fixed[payload_offset:payload_end],
                expected_fixed[payload_offset:payload_end],
            ):
                fixed_matches = False
                problems.append(
                    f"core {core} effective payload differs from independent Golden"
                )
        if reshuff and payload_bytes >= 0:
            compact_offset += payload_bytes
        if host_values < 0:
            var_matches = False
            problems.append(f"core {core} has a negative Golden host-value count")
        else:
            meaningful_var += host_values

    if meaningful_var > expected_var.numel():
        var_matches = False
        problems.append("Golden meaningful var prefix exceeds the var output")
    elif not torch.equal(actual_var[:meaningful_var], expected_var[:meaningful_var]):
        var_matches = False
        problems.append("meaningful var prefix differs from independent Golden")
    if not problems:
        problems.append(
            "defined Header, every effective fixed payload and meaningful var prefix match Golden"
        )
    return fixed_matches, var_matches, "; ".join(problems)


def hans_encode_compare(*values, compare_context=None, **kwargs):
    del kwargs
    output_count = len(values) // 2
    if output_count != 4 or compare_context is None:
        raise ValueError(
            "HansEncode semantic compare requires four NPU and four Golden outputs"
        )
    outputs = values[:output_count]
    goldens = values[output_count:]
    inputs = compare_context.input_tensors
    input_tensor = inputs[0]
    reshuff = bool(compare_context.attributes.get("reshuff", False))

    # These four slots are either generated by this golden or loaded from
    # manual_golden_binaries. In both cases they are independent expected
    # outputs, not values recovered from the NPU bitstream.
    pdf_matches = torch.equal(_raw_bytes(outputs[0]), _raw_bytes(goldens[0]))
    mantissa_matches = torch.equal(_raw_bytes(outputs[1]), _raw_bytes(goldens[1]))
    fixed_matches, var_matches, stream_diagnostic = _defined_stream_compare(
        outputs[2], outputs[3], goldens[2], goldens[3], reshuff
    )
    try:
        recovered = _decode(
            outputs[1], outputs[2], outputs[3], goldens[0], reshuff, input_tensor
        )
        roundtrip_matches = torch.equal(recovered, _raw_bytes(input_tensor))
        roundtrip_diagnostic = (
            "supplementary NPU decode roundtrip matches the original input"
        )
    except (TypeError, ValueError, IndexError, RuntimeError) as exc:
        roundtrip_matches = False
        roundtrip_diagnostic = f"supplementary NPU decode roundtrip failed: {exc}"

    def result(passed, reason, scope):
        return {
            "pass": passed,
            "precision": 100.0 if passed else 0.0,
            "error_info": None if passed else reason,
            "metrics": {
                "comparison_scope": scope,
                "golden_output_slots_consumed": True,
            },
        }

    stream_reason = (
        f"independent Golden comparison: {stream_diagnostic}; {roundtrip_diagnostic}"
    )
    return [
        result(
            pdf_matches,
            "PDF output does not match its independent Golden output",
            "pdf_exact_golden",
        ),
        result(
            mantissa_matches,
            "mantissa bytes do not match their independent Golden output",
            "mantissa_exact_golden",
        ),
        result(
            fixed_matches and roundtrip_matches,
            stream_reason,
            "defined_header_and_effective_payload_golden_plus_supplementary_roundtrip",
        ),
        result(
            var_matches and roundtrip_matches,
            stream_reason,
            "meaningful_var_prefix_golden_plus_supplementary_roundtrip",
        ),
    ]


class HansEncodeThirdParty:
    def __init__(self, *, statistic=False, reshuff=False, **kwargs):
        # The merged pool also contains named tensors and shape metadata here.
        # Do not retain it: __call__ receives the same pool and owns forwarding.
        del kwargs
        self.statistic = statistic
        self.reshuff = reshuff

    def __call__(self, input_tensor, pdf, *, statistic=None, reshuff=None, **kwargs):
        statistic = self.statistic if statistic is None else statistic
        reshuff = self.reshuff if reshuff is None else reshuff
        options = dict(kwargs)
        options["output_shapes"] = _third_party_output_shapes(options)
        options.pop("@hans_output_shapes", None)
        return hans_encode_golden(
            input_tensor, pdf, statistic=statistic, reshuff=reshuff, **options
        )


class HansEncodeAclnnThirdParty:
    def __init__(self, *, statistic=False, reshuff=False, **kwargs):
        del kwargs
        self.statistic = statistic
        self.reshuff = reshuff

    def __call__(
        self,
        inputTensor,
        pdfRef,
        mantissaOut,
        fixedOut,
        varOut,
        *,
        statistic=None,
        reshuff=None,
        **kwargs,
    ):
        statistic = self.statistic if statistic is None else statistic
        reshuff = self.reshuff if reshuff is None else reshuff
        return aclnn_hans_encode_golden(
            inputTensor,
            pdfRef,
            statistic,
            reshuff,
            mantissaOut,
            fixedOut,
            varOut,
            **kwargs,
        )


class HansEncodeKernelSpec:
    golden = staticmethod(hans_encode_golden)
    compare = staticmethod(hans_encode_compare)
    third_party = {"torch": HansEncodeThirdParty}
    tolerance = _TOLERANCE


class HansEncodeAclnnSpec:
    golden = staticmethod(aclnn_hans_encode_golden)
    compare = staticmethod(hans_encode_compare)
    third_party = {"torch": HansEncodeAclnnThirdParty}
    tolerance = _TOLERANCE


class TorchNpuHansEncodeSpec:
    golden = staticmethod(torch_npu_hans_encode_golden)
    compare = staticmethod(hans_encode_compare)
    tolerance = _TOLERANCE
