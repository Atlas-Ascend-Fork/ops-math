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


def golden(inputs, **attrs):
    spec = importlib.util.spec_from_file_location(
        "eltwise_host", ROOT / "math/eltwise/tests/assets/golden.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    golden_name = module.__golden__["kernel"]["eltwise"]
    (result,) = getattr(module, golden_name)(inputs, **attrs)
    return result


@pytest.mark.parametrize("mode,expected", [(0, 6), (1, 5), (2, 3)])
def test_supported_scalar_inputs(mode, expected):
    inputs = [np.array(2, dtype=np.float32), np.array(3, dtype=np.float32)]
    result = golden(inputs, mode=mode)
    assert result.shape == ()
    assert result.item() == expected
    assert result.dtype == np.float32


def test_single_scalar_with_weight():
    result = golden([np.array(3, dtype=np.float32)], mode=1, coeff=[2])
    assert result.item() == 6


def test_nonscalar_control():
    result = golden(
        [np.array([2, 4], dtype=np.float32), np.array([3, 5], dtype=np.float32)], mode=1
    )
    np.testing.assert_array_equal(result, [5, 9])
