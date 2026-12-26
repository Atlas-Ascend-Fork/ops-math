# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-only regression tests for the greater golden FP8 scalar quantization (no device access)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

_PATH = Path(__file__).parents[1] / "assets" / "golden.py"
_SPEC = importlib.util.spec_from_file_location("greater_golden_scalar_quant", _PATH)
_G = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_G)

# (dtype, scalar, x, expected): scalar lies strictly between two FP8 grid points, so the
# NPU compares against quantize(scalar) rather than the raw scalar. In every case
# quantize(scalar) equals x[0], hence x[0] > scalar is False (not True as raw comparison gives).
# e4m3fn: q(447.5)=448, q(0.99)=1.0; e5m2: q(57343)=57344, q(0.99)=1.0
_OFFGRID_CASES = [
    (torch.float8_e4m3fn, 447.5, [448.0, 416.0], [False, False]),
    (torch.float8_e4m3fn, 0.99, [1.0, 0.9375], [False, False]),
    (torch.float8_e5m2, 57343.0, [57344.0, 49152.0], [False, False]),
    (torch.float8_e5m2, 0.99, [1.0, 0.875], [False, False]),
]

# Scalar exactly on an FP8 grid point: quantization is identity, behavior unchanged.
_ONGRID_CASES = [
    (torch.float8_e4m3fn, 448.0, [448.0, 416.0], [False, False]),
    (torch.float8_e4m3fn, 1.0, [1.5, 1.0, 0.5], [True, False, False]),
    (torch.float8_e5m2, 57344.0, [57344.0, 0.0], [False, False]),
]


def _fp8(dtype, values):
    return torch.tensor(values, dtype=torch.float32).to(dtype)


@pytest.mark.parametrize("dtype,scalar,x,expected", _OFFGRID_CASES)
def test_e2e_offgrid_scalar_is_quantized(dtype, scalar, x, expected):
    # Scalar strictly between grid points: e2e golden must compare against the quantized scalar
    out = _G.TorchGtTestSpec.golden(_fp8(dtype, x), scalar)[0]
    assert out.tolist() == expected


@pytest.mark.parametrize("dtype,scalar,x,expected", _ONGRID_CASES)
def test_e2e_ongrid_scalar_unchanged(dtype, scalar, x, expected):
    out = _G.TorchGtTestSpec.golden(_fp8(dtype, x), scalar)[0]
    assert out.tolist() == expected


@pytest.mark.parametrize("dtype,scalar,x,expected", _OFFGRID_CASES)
def test_all_specs_agree_on_offgrid_scalar(dtype, scalar, x, expected):
    # kernel / aclnn / e2e / third-party must give the same expectation for the same scalar
    t = _fp8(dtype, x)
    e2e = _G.TorchGtTestSpec.golden(t, scalar)[0].tolist()
    aclnn = _G.AclnnGtTestSpec.golden(t, scalar, None)[0].tolist()
    inplace = _G.AclnnInplaceGtTestSpec.golden(t, scalar)[0].tolist()
    third = _G.ThirdPartyImpl()(t, scalar)[0].tolist()
    assert e2e == aclnn == inplace == third == expected


@pytest.mark.parametrize("dtype,scalar,x,expected", _OFFGRID_CASES)
def test_zero_dim_tensor_scalar_is_quantized(dtype, scalar, x, expected):
    # TTK wraps csv scalars as 0-dim tensors before calling golden; must still quantize
    scalar_t = torch.tensor(scalar)
    t = _fp8(dtype, x)
    assert _G.AclnnGtTestSpec.golden(t, scalar_t, None)[0].tolist() == expected
    assert _G.AclnnInplaceGtTestSpec.golden(t, scalar_t)[0].tolist() == expected
    assert _G.TorchGtTestSpec.golden(t, scalar_t)[0].tolist() == expected
    assert _G.ThirdPartyImpl()(t, scalar_t)[0].tolist() == expected


# numpy scalar forms a caller may pass: np.float32 (not a float subclass), 0-dim ndarray, np.float64
_NUMPY_SCALAR_FORMS = [np.float32, lambda v: np.array(v), np.float64]


@pytest.mark.parametrize("wrap", _NUMPY_SCALAR_FORMS)
@pytest.mark.parametrize("dtype,scalar,x,expected", _OFFGRID_CASES)
def test_numpy_scalar_form_is_quantized(wrap, dtype, scalar, x, expected):
    # Scalar arrives as a numpy scalar / 0-dim ndarray: must still take the quantization branch
    t = _fp8(dtype, x)
    assert _G.TorchGtTestSpec.golden(t, wrap(scalar))[0].tolist() == expected
    assert _G.AclnnGtTestSpec.golden(t, wrap(scalar), None)[0].tolist() == expected


# self non-FP8 x FP8 scalar: aclnn rejects (CanCast FP8 -> int/bool fails); golden must raise, not crash
_NON_FP8_SELF = [torch.int8, torch.int16, torch.int32, torch.uint8, torch.bool]
_FP8_SCALAR_DTYPES = [torch.float8_e4m3fn, torch.float8_e5m2]


@pytest.mark.parametrize("sdtype", _FP8_SCALAR_DTYPES)
@pytest.mark.parametrize("self_dtype", _NON_FP8_SELF)
def test_non_fp8_self_with_fp8_scalar_raises_like_aclnn(self_dtype, sdtype):
    # TTK passes the csv scalar as a 0-dim tensor of scalar_dtypes; aclnn layer rejects FP8->int/bool
    t = torch.tensor([0, 1, 2, 3], dtype=torch.int64).to(self_dtype)
    scalar_t = torch.tensor(0.5).to(sdtype)
    with pytest.raises(NotImplementedError, match="rejects FP8 scalar"):
        _G.AclnnGtTestSpec.golden(t, scalar_t, None)
    with pytest.raises(NotImplementedError, match="rejects FP8 scalar"):
        _G.TorchGtTestSpec.golden(t, scalar_t)


def test_non_fp8_self_with_fp8_tensor_other_unchanged():
    # 1-dim FP8 tensor as other (not scalar) is out of aclnn's GtScalar contract; keep original behavior
    t = torch.tensor([0, 1], dtype=torch.int32)
    other = torch.tensor([0.5, 0.5]).to(torch.float8_e4m3fn)
    with pytest.raises(RuntimeError):
        _G.AclnnGtTestSpec.golden(t, other, None)


# ---- _orderable_pair: float self x unsigned scalar must not truncate self to integer ----


@pytest.mark.parametrize("sdtype", [torch.uint16, torch.uint32, torch.uint64])
@pytest.mark.parametrize("fdtype", [torch.float32, torch.float64, torch.bfloat16])
def test_float_self_with_unsigned_scalar_keeps_float_compare(fdtype, sdtype):
    # Regression: _orderable_pair used to cast float self to int64 (0.0055 -> 0), giving all-False
    x = torch.tensor([0.0055, 0.0079, -1.0], dtype=fdtype)
    scalar = torch.tensor(0).to(sdtype)
    out = _G.AclnnGtTestSpec.golden(x, scalar, None)[0].tolist()
    assert out == [True, True, False]


def test_unsigned_self_still_orderable():
    # Existing behaviour: uint16/32/64 self is not comparable in torch; golden maps it to int64
    x32 = torch.from_numpy(np.array([2**31, 5, 2**32 - 1], dtype=np.uint32))
    assert _G.AclnnGtTestSpec.golden(x32, -8, None)[0].tolist() == [True, True, True]
    x64 = torch.from_numpy(np.array([0, 2**63, 2**64 - 1], dtype=np.uint64))
    assert _G.AclnnGtTestSpec.golden(x64, 0, None)[0].tolist() == [False, True, True]
    assert _G.AclnnGtTestSpec.golden(x64, 2**62, None)[0].tolist() == [
        False,
        True,
        True,
    ]


def test_bool_self_with_unsigned_scalar():
    # torch rejects bool x uint promotion; golden maps bool self to int8
    x = torch.tensor([False, True])
    assert _G.AclnnGtTestSpec.golden(x, torch.tensor(0).to(torch.uint16), None)[
        0
    ].tolist() == [False, True]


def test_uint64_self_with_uint64_tensor_other():
    # Both sides uint64 tensors: both mapped to the same order-preserving space
    x = torch.from_numpy(np.array([0, 2**63, 2**64 - 1], dtype=np.uint64))
    y = torch.from_numpy(np.array([1, 2**63, 2**63], dtype=np.uint64))
    assert _G.AclnnGtTestSpec.golden(x, y, None)[0].tolist() == [False, False, True]


def test_e2e_tensor_other_still_supported():
    # other given as a 1-dim tensor: scalar-quantization branch must not apply
    t = _fp8(torch.float8_e4m3fn, [1.0, 0.5])
    other = _fp8(torch.float8_e4m3fn, [0.5, 0.5])
    assert _G.TorchGtTestSpec.golden(t, other)[0].tolist() == [True, False]
    assert _G.AclnnGtTestSpec.golden(t, other, None)[0].tolist() == [True, False]


def test_e2e_non_fp8_scalar_unchanged():
    # Non-FP8 dtype: scalar is compared as-is, no quantization
    t = torch.tensor([0.5, 1.0, 1.5], dtype=torch.float32)
    assert _G.TorchGtTestSpec.golden(t, 1.0)[0].tolist() == [False, False, True]


def test_e2e_int_scalar_non_fp8():
    t = torch.tensor([1, 2, 3], dtype=torch.int32)
    assert _G.TorchGtTestSpec.golden(t, 2)[0].tolist() == [False, False, True]
