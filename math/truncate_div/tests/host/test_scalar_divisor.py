#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for the registered TruncateDiv Kernel reference."""

import importlib.util
from pathlib import Path
import unittest

from ml_dtypes import bfloat16
import numpy as np


ASSETS = Path(__file__).resolve().parents[1] / "assets" / "golden.py"
SPEC = importlib.util.spec_from_file_location("truncate_div_reference", ASSETS)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
GOLDEN = getattr(MODULE, MODULE.__golden__["kernel"]["truncate_div"])
DTYPES = (
    (bfloat16, bfloat16, bfloat16),
    (np.float16, np.float16, np.float16),
    (np.float16, np.float32, np.float32),
    (np.float32, np.float16, np.float32),
    (np.float32, np.float32, np.float32),
    (np.float32, np.int32, np.float32),
    (np.int32, np.int32, np.int32),
    (np.int32, np.float32, np.float32),
    (np.uint8, np.uint8, np.uint8),
    (np.int8, np.int8, np.int8),
    (np.int64, np.int64, np.int64),
    (np.int16, np.int16, np.int16),
)


class ScalarDivisorTest(unittest.TestCase):
    def assert_reference(self, x1, x2, output_type, *, default=False, expected=None):
        original = (x1.tobytes(), x2.tobytes(), x1.shape, x2.shape)
        kwargs = {} if default else {"output_dtypes": [np.dtype(output_type).name]}
        result = GOLDEN(x1, x2, **kwargs)
        if expected is None:
            expected = np.trunc(x1.astype(np.float64) / x2.astype(np.float64)).astype(
                output_type
            )
        self.assertEqual(result.shape, np.broadcast_shapes(x1.shape, x2.shape))
        self.assertEqual(result.dtype, np.dtype(output_type))
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(original, (x1.tobytes(), x2.tobytes(), x1.shape, x2.shape))

    @staticmethod
    def values(dtype):
        values = (
            [0, 1, 7, 17, 33, 41, 71, 99]
            if dtype is np.uint8
            else [-17, -7, -1, 0, 1, 7, 17, 33]
        )
        return np.array(values, dtype=dtype)

    def test_nonzero_scalar_divisors(self):
        for first, second, output in DTYPES:
            values = self.values(first)
            shapes = [
                values,
                values.reshape(4, 2).T,
                values.reshape(1, 1, 2, 1, 1, 2, 1, 2),
            ]
            divisors = [2, 3, 5] if second is np.uint8 else [-3, 2, 5]
            for x1 in shapes:
                for divisor in divisors:
                    with self.subTest(
                        dtype=np.dtype(first).name,
                        other=np.dtype(second).name,
                        shape=x1.shape,
                        divisor=divisor,
                    ):
                        self.assert_reference(
                            x1, np.array(divisor, dtype=second), output
                        )

    def test_nonscalar_broadcast_controls(self):
        for first, second, output in DTYPES:
            x1 = self.values(first).reshape(2, 4)
            cases = [
                (x1, np.array([3], dtype=second)),
                (x1, np.array([[2], [5]], dtype=second)),
                (np.array(7, dtype=first), np.array([2, 3, 5], dtype=second)),
            ]
            for a, b in cases:
                with self.subTest(
                    dtype=np.dtype(first).name,
                    other=np.dtype(second).name,
                    shapes=(a.shape, b.shape),
                ):
                    self.assert_reference(a, b, output)

    def test_default_dtype_and_empty_inputs(self):
        for first, second, output in DTYPES:
            if first is second:
                for shape in [(), (1,)]:
                    with self.subTest(
                        default=np.dtype(first).name, divisor_shape=shape
                    ):
                        self.assert_reference(
                            self.values(first),
                            np.full(shape, 2, dtype=second),
                            output,
                            default=True,
                        )
            with self.subTest(empty=np.dtype(first).name, other=np.dtype(second).name):
                self.assert_reference(
                    np.empty((0, 3), dtype=first), np.array(2, dtype=second), output
                )

    def test_existing_st_scalar_shape(self):
        # ttk_kernel_truncate_div_st.csv: enabled custom_15 uses (13,17,21) / ().
        x1 = (
            ((np.arange(13 * 17 * 21) % 33) - 16).astype(np.float16).reshape(13, 17, 21)
        )
        self.assert_reference(x1, np.array(0.5, dtype=np.float16), np.float16)

    def test_existing_integer_edge_behavior(self):
        # These preserve the current Host reference; device division by zero is undefined.
        for dtype in [np.int8, np.uint8, np.int16, np.int32, np.int64]:
            x1 = np.array([[0, 7, 7], [1, 5, 3]], dtype=dtype)
            x2 = np.array([[0, 2, 0]], dtype=dtype)
            fill = 255 if dtype is np.uint8 else 4294967295 if dtype is np.int64 else -1
            expected = np.array([[fill, 3, fill], [fill, 2, fill]], dtype=dtype)
            with self.subTest(zero_control=np.dtype(dtype).name):
                self.assert_reference(x1, x2, dtype, expected=expected)
        for dtype in [np.int8, np.int16, np.int32, np.int64]:
            info = np.iinfo(dtype)
            x1 = np.array([info.min, info.max, -7, 7], dtype=dtype)
            expected = np.array([info.min, -info.max, 7, -7], dtype=dtype)
            for shape in [(), (1,)]:
                with self.subTest(overflow=np.dtype(dtype).name, divisor_shape=shape):
                    self.assert_reference(
                        x1, np.full(shape, -1, dtype=dtype), dtype, expected=expected
                    )


if __name__ == "__main__":
    unittest.main()
