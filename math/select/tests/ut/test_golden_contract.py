# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-only regression tests for the Select third-party golden left-aligned broadcast contract."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

_PATH = Path(__file__).parents[1] / "assets" / "golden.py"
_SPEC = importlib.util.spec_from_file_location("select_golden_contract", _PATH)
_G = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_G)

_COND_SHAPE = (32, 1)
_X_SHAPE = (32, 1, 192)


def _left_align_oracle(cond, x1, x2):
    """numpy oracle: condition (32,1) is left-aligned to x1 (32,1,192) by appending a trailing 1."""
    cond_aligned = cond.reshape(cond.shape + (1,) * (x1.ndim - cond.ndim))
    return np.where(cond_aligned, x1, x2)


def _make_inputs(dtype):
    rng = np.random.default_rng(0)
    cond = rng.integers(0, 2, size=_COND_SHAPE).astype(bool)
    x1 = (rng.integers(0, 256, size=_X_SHAPE)).astype(np.uint8).view(dtype)
    x2 = (rng.integers(0, 256, size=_X_SHAPE) + 97).astype(np.uint8).view(dtype)
    return cond, x1, x2


def _to_torch_fp8(np_u8, torch_dtype):
    """torch.from_numpy rejects ml_dtypes FP8, so go through the uint8 view."""
    return torch.from_numpy(np.ascontiguousarray(np_u8).view(np.uint8)).view(
        torch_dtype
    )


@pytest.mark.parametrize("fp8_name", ["float8_e4m3fn", "float8_e5m2"])
def test_select_third_party_fp8_left_aligned(fp8_name):
    """FP8 branch: condition (32,1) + x1/x2 (32,1,192) must produce (32,1,192) by left-aligned broadcast."""
    np_dtype = pytest.importorskip("ml_dtypes").__getattribute__(fp8_name)
    cond_np, x1_np, x2_np = _make_inputs(np_dtype)
    expected = _left_align_oracle(cond_np, x1_np, x2_np)
    assert expected.shape == _X_SHAPE

    cond = torch.from_numpy(cond_np)
    x1 = _to_torch_fp8(x1_np, getattr(torch, fp8_name))
    x2 = _to_torch_fp8(x2_np, getattr(torch, fp8_name))

    out = _G.SelectThirdPartyImpl()(cond, x1, x2)
    assert len(out) == 1
    assert tuple(out[0].shape) == _X_SHAPE
    np.testing.assert_array_equal(
        out[0].view(torch.uint8).numpy(), expected.view(np.uint8)
    )


def test_select_third_party_non_fp8_left_aligned():
    """Non-FP8 branch: same left-aligned contract as the FP8 branch."""
    rng = np.random.default_rng(1)
    cond = torch.from_numpy(rng.integers(0, 2, size=_COND_SHAPE).astype(bool))
    x1 = torch.from_numpy(rng.integers(0, 100, size=_X_SHAPE).astype(np.int32))
    x2 = torch.from_numpy(rng.integers(100, 200, size=_X_SHAPE).astype(np.int32))

    out = _G.SelectThirdPartyImpl()(cond, x1, x2)
    assert tuple(out[0].shape) == _X_SHAPE
    expected = _left_align_oracle(cond.numpy(), x1.numpy(), x2.numpy())
    np.testing.assert_array_equal(out[0].numpy(), expected)


def test_select_spec_golden_fp8_left_aligned():
    """SelectTestSpec.golden FP8 branch must also left-align condition (same contract as non-FP8 path).

    cond (32,1) vs x1/x2 (32,1,192): left-aligned gives (32,1,192); numpy right-aligned broadcast would give (32,32,192).
    """
    np_dtype = pytest.importorskip("ml_dtypes").__getattribute__("float8_e4m3fn")
    cond_np, x1_np, x2_np = _make_inputs(np_dtype)
    expected = _left_align_oracle(cond_np, x1_np, x2_np)
    out = _G.SelectTestSpec.golden(
        cond_np, x1_np, x2_np, testcase_name="SWhere_fp8_left_align_contract"
    )
    assert len(out) == 1
    assert tuple(out[0].shape) == _X_SHAPE
    np.testing.assert_array_equal(out[0].view(np.uint8), expected.view(np.uint8))


def test_third_party_generic_stays_right_aligned():
    """ThirdPartyImpl keeps torch's trailing-aligned (right-aligned) broadcast and is not changed.

    condition (32,1) against x (32,1,192): torch.where right-aligns cond to (1,32,1) and broadcasts to
    (32,32,192); the left-aligned SelectThirdPartyImpl gives (32,1,192) on the same inputs. The shapes
    differ, so this test fails if ThirdPartyImpl is ever switched to left-aligned broadcast.
    """
    rng = np.random.default_rng(2)
    cond = torch.from_numpy(rng.integers(0, 2, size=_COND_SHAPE).astype(bool))
    x1 = torch.from_numpy(rng.integers(0, 100, size=_X_SHAPE).astype(np.int32))
    x2 = torch.from_numpy(rng.integers(100, 200, size=_X_SHAPE).astype(np.int32))
    out = _G.ThirdPartyImpl()(cond, x1, x2)
    assert tuple(out[0].shape) == (32, 32, 192)
    expected = np.where(cond.numpy(), x1.numpy(), x2.numpy())
    np.testing.assert_array_equal(out[0].numpy(), expected)
    left = _G.SelectThirdPartyImpl()(cond, x1, x2)
    assert tuple(left[0].shape) == _X_SHAPE
