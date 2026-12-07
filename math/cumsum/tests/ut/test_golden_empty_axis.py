# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-only regression tests for the cumsum golden empty-axis handling (no device access)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).parents[1] / "assets" / "golden.py"
_SPEC = importlib.util.spec_from_file_location(
    "cumsum_golden_" + _PATH.parents[2].name, _PATH
)
_G = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_G)
_GOLDEN = getattr(_G, _G.__golden__["kernel"]["cumsum"])

# (shape, accumulate-axis dim): covers empty accumulate axis at head/middle/tail
# positions with positive and negative axis forms, plus an empty non-accumulate
# dimension where the accumulate axis itself stays non-empty.
_EMPTY_CASES = [
    ((0,), 0),
    ((2, 0, 3), 1),
    ((2, 0, 3), -2),
    ((0, 2, 3), 0),
    ((0, 2, 3), -3),
    ((2, 3, 0), 2),
    ((2, 3, 0), -1),
    ((0, 3), 1),
]

_MODES = [(False, False), (False, True), (True, False), (True, True)]


def _call(x, dim, exclusive, reverse):
    return _GOLDEN(
        x, dim, exclusive=exclusive, reverse=reverse, input_dtypes=[x.dtype.name]
    )


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int64])
@pytest.mark.parametrize("axis_scalar", [False, True])
@pytest.mark.parametrize("exclusive,reverse", _MODES)
@pytest.mark.parametrize("shape,dim", _EMPTY_CASES)
def test_empty_axis_returns_empty_result(
    shape, dim, exclusive, reverse, axis_scalar, dtype
):
    axis = np.array(dim, dtype=np.int64) if axis_scalar else dim
    x = np.empty(shape, dtype=dtype)
    out = _call(x, axis, exclusive, reverse)
    assert out.shape == shape
    assert out.dtype == x.dtype
    assert out.size == 0


_CONTIGUOUS_EXPECTED = {
    (False, False): [1, 3, 6],
    (False, True): [6, 5, 3],
    (True, False): [0, 1, 3],
    (True, True): [5, 3, 0],
}
_STRIDED_EXPECTED = {
    (False, False): [1, 4, 9],
    (False, True): [9, 8, 5],
    (True, False): [0, 1, 4],
    (True, True): [8, 5, 0],
}


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int64])
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("exclusive,reverse", _MODES)
@pytest.mark.parametrize("strided", [False, True])
def test_nonempty_controls_unchanged(strided, exclusive, reverse, dim, dtype):
    x = (
        np.arange(1, 7, dtype=dtype)[::2]
        if strided
        else np.array([1, 2, 3], dtype=dtype)
    )
    original = x.copy()
    expected = (_STRIDED_EXPECTED if strided else _CONTIGUOUS_EXPECTED)[
        (exclusive, reverse)
    ]
    out = _call(x, dim, exclusive, reverse)
    np.testing.assert_array_equal(out, np.array(expected, dtype=dtype))
    np.testing.assert_array_equal(x, original)
    assert out.dtype == x.dtype


@pytest.mark.parametrize("exclusive", [False, True])
@pytest.mark.parametrize("dim", [1, -2])
def test_invalid_axis_still_rejected(dim, exclusive):
    with pytest.raises(IndexError):
        _call(np.empty((0,), dtype=np.float32), dim, exclusive, False)
