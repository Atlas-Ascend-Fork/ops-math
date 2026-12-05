# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def golden(x, **attrs):
    spec = importlib.util.spec_from_file_location(
        "power_host", ROOT / "math/power/tests/assets/golden.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with np.errstate(over="ignore", invalid="ignore"):
        return module.power_golden(x, **attrs)


@pytest.mark.parametrize("power", [1.0, 2.0, 3.0])
def test_half_linear_cancellation_before_final_cast(power):
    x = np.array([400, 401], dtype=np.float16)
    # 400*200-80000=0 and 401*200-80000=200 are exactly representable in fp32.
    base = np.array([0, 200], dtype=np.float32)
    with np.errstate(over="ignore"):
        expected = (base**power).astype(np.float16)
    actual = golden(x, power=power, scale=200.0, shift=-80000.0)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float16


def test_regular_half_and_float32_controls():
    for dtype in (np.float16, np.float32):
        x = np.array([1, 2, 3], dtype=dtype)
        actual = golden(x, power=2.0, scale=2.0, shift=1.0)
        np.testing.assert_array_equal(actual, np.array([9, 25, 49], dtype=dtype))
        assert actual.dtype == dtype
