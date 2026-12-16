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

    def test_scalar_min_max_preserve_integer_dtype(self):
        golden = load_asset("golden")
        for dtype in (np.float32, np.int16, np.int64):
            x = np.array([0, 1, 2, 3], dtype=dtype)
            lo = np.array(0, dtype=dtype)
            hi = np.array(4, dtype=dtype)
            actual = golden.histogram_v2_golden(x, lo, hi, bins=2)
            expected = golden.histogram_v2_golden(
                x, lo.reshape(1), hi.reshape(1), bins=2
            )
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(actual, [2, 2])
        with self.assertRaises(ValueError):
            golden.histogram_v2_golden(x, np.array([0, 1]), hi, bins=2)

    def test_opapi_golden_returns_computed_counts(self):
        import sys
        import types
        import torch

        path = Path(__file__).parent / "op_api/aclnnHistc.py"
        module_spec = importlib.util.spec_from_file_location("histc_ut_golden", path)
        module = importlib.util.module_from_spec(module_spec)
        common = types.ModuleType("ut_golden_common")
        common.numpy_to_torch_tensor = torch.as_tensor
        from unittest.mock import patch

        with patch.dict(sys.modules, {"ut_golden_common": common}):
            module_spec.loader.exec_module(module)
        values = np.array([[0, 1], [2, 3]], dtype=np.float32)
        case = {
            "input_desc": [
                {"value": values, "view_shape": [2, 2], "storage_shape": [2, 2]},
                {"value": 2},
                {"value": 0},
                {"value": 4},
            ],
            "output_desc": [{"view_shape": [2], "dtype": "float32"}],
        }
        torch.testing.assert_close(module.gen_golden(case), torch.tensor([2.0, 2.0]))
        base = 2**53 + 1
        case["input_desc"][0] = {
            "value": np.array([base, base + 2], dtype=np.int64),
            "view_shape": [2],
            "storage_shape": [2],
        }
        case["input_desc"][2]["value"] = base
        case["input_desc"][3]["value"] = base + 2
        case["output_desc"][0]["dtype"] = "int64"
        torch.testing.assert_close(module.gen_golden(case), torch.tensor([1, 1]))

    def test_finite_float32_range_does_not_overflow_reference(self):
        golden = load_asset("golden")
        maximum = np.finfo(np.float32).max
        x = np.array([0, maximum / 2, maximum], dtype=np.float32)
        result = golden.histogram_v2_golden(
            x,
            np.array([0], dtype=np.float32),
            np.array([maximum], dtype=np.float32),
            bins=100,
        )
        np.testing.assert_array_equal(np.flatnonzero(result), [0, 50, 99])
        np.testing.assert_array_equal(result[result != 0], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
