# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
from pathlib import Path
import unittest

import numpy as np


def load_asset(name):
    path = Path(__file__).parents[1] / "assets" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HistogramAssetsTest(unittest.TestCase):
    def test_small_integer_large_bin_product_does_not_wrap(self):
        golden = load_asset("golden")
        x = np.array([32767, -32768, 0], dtype=np.int16)
        result = golden.histogram_v2_golden(
            x,
            np.array([-32768], dtype=np.int16),
            np.array([32767], dtype=np.int16),
            bins=100000,
        )
        np.testing.assert_array_equal(np.flatnonzero(result), [0, 50000, 99999])
        np.testing.assert_array_equal(result[result != 0], [1, 1, 1])

    def test_negative_range_is_not_legalized(self):
        adapter = load_asset("input")
        for dtype, low, high in [(np.float32, 3, 0), (np.int64, 2**53 + 3, 2**53 + 1)]:
            x = np.array([1, 2], dtype=dtype)
            minimum = np.array([low], dtype=dtype)
            maximum = np.array([high], dtype=dtype)
            originals = [a.copy() for a in (x, minimum, maximum)]
            result = adapter.histogram_v2_input(x, minimum, maximum)
            for actual, expected in zip(result, originals):
                np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
