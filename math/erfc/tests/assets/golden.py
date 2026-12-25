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

"""Erfc multi-path golden in the TestSpec format.

y = erfc(x) = 1 - erf(x), element-wise.

Pathway support (registered names = CSV ``op_name`` / ``api_name``):

| Pathway | Registered names | Golden input | Source of truth |
|---------|------------------|--------------|-----------------|
| kernel  | ``erfc`` | numpy.ndarray | op_host/erfc_def.cpp, op_kernel/arch35/erfc_dag.h |
| geir    | ``erfc`` / ``Erfc`` (GE op type) | numpy.ndarray | op_graph/erfc_proto.h REG_OP(Erfc); reuses kernel spec |
| aclnn   | ``aclnnErfc`` / ``aclnnInplaceErfc`` | torch.Tensor | op_api/aclnn_erfc.h GetWorkspaceSize signatures |
| e2e     | ``torch.erfc`` | torch.Tensor | torch_npu dispatches torch.erfc to aclnnErfc |
| e2e     | ``tf.math.erfc`` / ``tf.raw_ops.Erfc`` | tf.Tensor | framework/erfc_tf_plugin.cpp (TF op "Erfc") |

Reference computation (mirrors the NPU compute path, not the NPU rounding):

- float16 / bfloat16: cast to float32, erfc. The arch35 kernel does the same
  Cast -> Erfc<float> -> Cast(RINT) chain (op_kernel/arch35/erfc_dag.h).
- float32 / float64: native erfc.
- bool / int64 (aclnn only): aclnnErfc casts self to FLOAT before Erfc (op_api/aclnn_erfc.cpp), so the
  input is cast to float32 first; large int64 lose low bits exactly like the operator.

Write-back dtype (every golden rounds its result back to the operator's output dtype):

- The output dtype is read from the tensors the golden received: the dtype of x, or ``out`` for
  aclnnErfc (selfRef for the inplace form); bool / int64 inputs yield float32.
- TTK Promote (implicit for cross_check / mix_tolerance) raises the golden's inputs first
  (float16 / bfloat16 -> float32, float32 -> float64), so the write-back is then a no-op and the
  golden stays the high-precision true value. TTK keys the tolerance by the declared output dtype
  and its comparators promote both sides to at least float32 before comparing.
- Outside Promote (legacy ``__golden__`` callers, golden_mode=Enable / NPU) the golden carries the
  operator's output dtype, as the pre-TestSpec goldens did.
- aclnn keeps ``out`` at its declared dtype under Promote (it is only the result container), so a
  result is never narrowed below the received dtype of self.

Precision level: cross_check L2 for float16 / bfloat16 / float32 outputs (TTK level presets are
L0 loose / L1 default / L2 strict). float64 outputs use isclose because cross_check only supports
float16 / bfloat16 / float32 outputs.

Import discipline: torch / tensorflow are imported lazily inside function bodies only. TTK execs
this file inside processes where aclrt may already be initialized, and a module-level framework
import risks SIGSEGV.
"""

import numpy as np

__spec__ = {
    "erfc": "ErfcKernelTestSpec",
    "Erfc": "ErfcKernelTestSpec",  # GEIR: GE op type CamelCase (REG_OP(Erfc))
    "aclnnErfc": "AclnnErfcTestSpec",
    "aclnnInplaceErfc": "AclnnErfcTestSpec",
    "torch.erfc": "TorchErfcTestSpec",
    "tf.math.erfc": "ErfcTensorFlowTestSpec",
    "tf.raw_ops.Erfc": "ErfcTensorFlowTestSpec",
}

# Legacy entry points kept for consumers that have not migrated to TestSpec yet.
__golden__ = {
    "kernel": {"erfc": "erfc_golden"},
    "aclnn": {
        "aclnnErfc": "aclnn_erfc_golden",
        "aclnnInplaceErfc": "aclnn_erfc_golden",
    },
}

# TTK keys tolerance by OUTPUT dtype.
TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L2"},
    "bfloat16": {"standard": "cross_check", "level": "L2"},
    "float32": {"standard": "cross_check", "level": "L2"},
    "float64": {"standard": "isclose"},
}

_LOW_PRECISION = ("float16", "bfloat16", "bf16", "fp16")


def _erfc_torch(x):
    """torch.erfc on a CPU tensor with the operator's input-side casts.

    bool / int64 -> float32 (aclnnErfc cast chain); float16 / bfloat16 -> float32 (arch35 kernel
    computes Erfc<float>). The result keeps the compute precision.
    """
    import torch

    if x.dtype in (torch.bool, torch.int64, torch.float16, torch.bfloat16):
        x = x.to(torch.float32)
    return torch.erfc(x)


def _erfc_numpy(x):
    """numpy.ndarray -> torch -> erfc -> numpy.ndarray (kernel / geir golden core)."""
    x = np.asarray(x)
    if x.dtype.name in _LOW_PRECISION:
        x = x.astype(np.float32)
    if not x.flags.c_contiguous:
        x = np.ascontiguousarray(x)
    import torch

    return torch.erfc(torch.from_numpy(x)).numpy()


def _round_to(result, dtype):
    """Write a reference result back in the operator's output dtype (no-op when it already matches).

    numpy arrays are cast with astype(), torch tensors with to().
    """
    if result.dtype == dtype:
        return result
    if isinstance(result, np.ndarray):
        return result.astype(dtype, copy=False)
    return result.to(dtype)


def _torch_output_dtype(x):
    """Output dtype for a torch input: its own dtype, or float32 for bool / int64, which
    aclnnErfc computes in FLOAT."""
    import torch

    return torch.float32 if x.dtype in (torch.bool, torch.int64) else x.dtype


def erfc_golden(x, **kwargs):
    """
    Kernel golden for erfc.
    All the parameters follow @erfc_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes, golden_mode.
    The result is written back in the dtype of x, which is also the declared output dtype.
    """
    x = np.asarray(x)
    return [_round_to(_erfc_numpy(x), x.dtype)]


def aclnn_erfc_golden(self, out=None, **kwargs):
    """
    Aclnn golden for aclnnErfc(self, out) and aclnnInplaceErfc(selfRef).
    Parameters follow @aclnnErfcGetWorkspaceSize / @aclnnInplaceErfcGetWorkspaceSize
    without workspaceSize & executor.
    All the input Tensors are torch.Tensor.
    kwargs may contain: short_soc_version, testcase_name, tensor_dtypes, tensor_formats.
    Mirrors the cast chain of op_api/aclnn_erfc.cpp: the result takes the dtype of self (FLOAT
    for bool / int64) and is then cast into out, which the inplace form does not take.
    """
    import torch

    rank = {torch.float16: 0, torch.bfloat16: 0, torch.float32: 1, torch.float64: 2}
    dtype = _torch_output_dtype(self)
    result = _round_to(_erfc_torch(self), dtype)
    # TTK Promote raises self but leaves out (a mere result container) at its declared dtype:
    # never narrow the raised true value back down.
    if out is None or rank.get(out.dtype, 0) < rank[dtype]:
        return [result]
    return [result.to(out.dtype)]


def torch_erfc_golden(x, **kwargs):
    """Torch e2e golden for torch.erfc(input). All the input Tensors are CPU torch.Tensor."""
    return [_round_to(_erfc_torch(x), _torch_output_dtype(x))]


def tf_erfc_golden(x, **kwargs):
    """TensorFlow e2e golden for tf.math.erfc(x) / tf.raw_ops.Erfc(x)."""
    import tensorflow as tf

    x_t = x if isinstance(x, tf.Tensor) else tf.convert_to_tensor(np.asarray(x))
    dtype = (
        x_t.dtype
        if x_t.dtype in (tf.float16, tf.bfloat16, tf.float32, tf.float64)
        else tf.float32
    )
    if x_t.dtype not in (tf.float32, tf.float64):
        x_t = tf.cast(x_t, tf.float32)
    result = tf.math.erfc(x_t)
    return [result if result.dtype == dtype else tf.cast(result, dtype)]


class ErfcKernelTestSpec:
    """Kernel / GEIR spec registered by CSV ``op_name`` ("erfc" / "Erfc"); golden receives numpy arrays."""

    golden = staticmethod(erfc_golden)
    third_party = {"torch": "torch.erfc"}
    tolerance = TOLERANCE


class AclnnErfcTestSpec:
    """ACLNN spec for aclnnErfc / aclnnInplaceErfc; golden receives CPU torch tensors."""

    golden = staticmethod(aclnn_erfc_golden)
    third_party = {"torch": "torch.erfc"}
    tolerance = TOLERANCE


class TorchErfcTestSpec:
    """Torch e2e spec (eager / graph mode) registered by CSV ``api_name`` torch.erfc."""

    golden = staticmethod(torch_erfc_golden)
    third_party = {"torch": "torch.erfc"}
    tolerance = TOLERANCE


class ErfcTensorFlowTestSpec:
    """TensorFlow e2e spec registered by CSV ``api_name`` tf.math.erfc / tf.raw_ops.Erfc."""

    golden = staticmethod(tf_erfc_golden)
    third_party = {"tf": "tf.math.erfc"}
    tolerance = TOLERANCE
