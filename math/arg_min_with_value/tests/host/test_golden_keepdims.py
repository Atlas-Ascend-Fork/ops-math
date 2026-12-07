#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------

"""Host golden checks with real NumPy, ml_dtypes and CPU torch.min.

Run from the repository root with NumPy, ml_dtypes and CPU PyTorch installed:

    python3 -m unittest discover -s math/arg_min_with_value/tests/host -p test_golden_keepdims.py -v
"""

import importlib.util
import unittest
from itertools import product
from pathlib import Path

import ml_dtypes
import numpy as np
import torch


GOLDEN_PATH = Path(__file__).resolve().parents[1] / "assets/golden.py"
SPEC = importlib.util.spec_from_file_location("arg_min_golden", GOLDEN_PATH)
GOLDEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GOLDEN)


class ArgMinGoldenTest(unittest.TestCase):
    def check_result(self, x, dimension, keep_dims, index_dtype="int32"):
        before = x.tobytes()
        indices, values = GOLDEN.arg_min_with_value_golden(
            x,
            dimension=dimension,
            keep_dims=keep_dims,
            input_dtypes=[str(x.dtype)],
            output_dtypes=[index_dtype, str(x.dtype)],
        )
        reference_input = (
            x.astype(np.float32) if x.dtype == np.dtype(ml_dtypes.bfloat16) else x
        )
        ref_values, ref_indices = torch.min(
            torch.from_numpy(reference_input), dim=dimension, keepdim=keep_dims
        )
        self.assertEqual(indices.dtype, np.dtype(index_dtype))
        self.assertEqual(values.dtype, x.dtype)
        np.testing.assert_array_equal(
            indices.reshape(-1), ref_indices.numpy().reshape(-1)
        )
        np.testing.assert_array_equal(
            values.astype(reference_input.dtype).reshape(-1),
            ref_values.numpy().reshape(-1),
        )
        self.assertEqual(x.tobytes(), before)
        self.assertEqual(indices.shape, tuple(ref_indices.shape))
        self.assertEqual(values.shape, tuple(ref_values.shape))

    def test_positive_negative_axes_and_scalar_output(self):
        cases = (
            ((5,), 0),
            ((2, 3), 0),
            ((2, 3), -1),
            ((2, 3, 4), 0),
            ((2, 3, 4), 1),
            ((2, 3, 4), -1),
        )
        for (shape, axis), keep in product(cases, (False, True)):
            with self.subTest(shape=shape, axis=axis, keep_dims=keep):
                x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) % 7 - 3
                self.check_result(x, axis, keep)

    def test_input_and_index_dtypes_are_preserved(self):
        dtypes = (np.float16, np.float32, np.int32, np.int64, ml_dtypes.bfloat16)
        for dtype, index_dtype, keep in product(
            dtypes, ("int32", "int64"), (False, True)
        ):
            with self.subTest(dtype=dtype, index_dtype=index_dtype, keep_dims=keep):
                x = np.array([[3, 1, 2], [0, 5, -1]], dtype=dtype)
                self.check_result(x, 1, keep, index_dtype)

    def test_ties_and_singleton_reduction_axis(self):
        cases = (
            (np.array([[2, 1, 1], [0, 0, 3]], dtype=np.float32), -1),
            (np.array([[[3, 1, 2]]]), 1),
        )
        for (x, axis), keep in product(cases, (False, True)):
            with self.subTest(axis=axis, keep_dims=keep):
                self.check_result(x, axis, keep)

    def test_default_keep_dims_is_false(self):
        x = np.array([[3, 1, 2], [0, 5, -1]], dtype=np.float32)
        indices, values = GOLDEN.arg_min_with_value_golden(x, dimension=1)
        self.assertEqual(indices.shape, (2,))
        self.assertEqual(values.shape, (2,))


if __name__ == "__main__":
    unittest.main()
