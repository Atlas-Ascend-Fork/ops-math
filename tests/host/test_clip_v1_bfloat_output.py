# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def golden(x, lo, hi):
    spec = importlib.util.spec_from_file_location(
        "clip_v1_host", ROOT / "conversion/clip_by_value/tests/assets/golden.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.clip_by_value_golden(x, lo, hi)


@pytest.mark.parametrize("bounds", ["scalar", "broadcast"])
def test_bfloat16_result_retains_registered_dtype(bounds):
    dtype = ml_dtypes.bfloat16
    x = np.array([[-3, 0, 3], [-2, 0.25, 2]], dtype=dtype)
    if bounds == "scalar":
        lo, hi = np.array(-1, dtype=dtype), np.array(1, dtype=dtype)
    else:
        lo, hi = np.array([-1, -1, -1], dtype=dtype), np.array([1, 1, 1], dtype=dtype)
    actual = golden(x, lo, hi)
    assert actual.dtype == np.dtype(dtype)
    expected = np.array([[-1, 0, 1], [-1, 0.25, 1]], dtype=dtype)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_existing_float_paths_remain_unchanged(dtype):
    x = np.array([-3, 0, 3], dtype=dtype)
    actual = golden(x, np.array(-1, dtype=dtype), np.array(1, dtype=dtype))
    assert actual.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(actual, np.array([-1, 0, 1], dtype=dtype))
