# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check nonempty ACLNN dimension arrays on the Host without CANN or an NPU.

Run from the repository root with NumPy, ml_dtypes and CPU PyTorch installed:

    python3 math/reduce_log_sum_exp/tests/host/test_aclnn_dim_array.py
"""

import importlib.util
import itertools
import unittest
from pathlib import Path

import numpy as np
import torch

SOURCE = Path(__file__).resolve().parents[1] / "assets/golden.py"
SPEC = importlib.util.spec_from_file_location("logsumexp_dim_golden", SOURCE)
GOLDEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GOLDEN)
ACLNN = getattr(GOLDEN, GOLDEN.__golden__["aclnn"]["aclnnLogSumExp"])
KERNEL = getattr(GOLDEN, GOLDEN.__golden__["kernel"]["reduce_log_sum_exp"])
DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def dim_argument(axes, representation):
    if representation == "list":
        return list(axes)
    if representation == "tuple":
        return tuple(axes)
    if representation == "numpy":
        return np.array(axes, dtype=np.int64)
    if representation == "torch":
        return torch.tensor(axes, dtype=torch.int64)
    interleaved = [value for axis in axes for value in (axis, 7)]
    if representation == "numpy_view":
        return np.array(interleaved, dtype=np.int64)[::2]
    return torch.tensor(interleaved, dtype=torch.int64)[::2]


def reference(x, axes, keep):
    """Reduce stable binary log-add-exp in float64, independently of Torch."""
    value = x.detach().to(torch.float64).numpy()
    if x.ndim == 0:
        return value
    normalized = sorted((axis % x.ndim for axis in axes), reverse=True)
    for axis in normalized:
        value = np.logaddexp.reduce(value, axis=axis, keepdims=keep)
    return np.asarray(value)


class TestAclnnLogSumExpDimArray(unittest.TestCase):
    def check_case(self, x, axes, representation, keep, keep_argument):
        dims = dim_argument(axes, representation)
        before = x.clone()
        dims_before = dims.tolist() if hasattr(dims, "tolist") else list(dims)
        expected = torch.from_numpy(reference(x, axes, keep)).to(x.dtype)
        out = torch.full(expected.shape, -123, dtype=x.dtype)
        out_before = out.clone()
        outputs = ACLNN(x, dim=dims, keepDim=keep_argument, out=out)
        self.assertEqual(len(outputs), 1)
        actual = outputs[0]
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, x.dtype)
        tolerance = 0.01 if x.dtype == torch.bfloat16 else 0.001
        if x.dtype == torch.float32:
            tolerance = 2e-6
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        torch.testing.assert_close(x, before, rtol=0, atol=0)
        torch.testing.assert_close(out, out_before, rtol=0, atol=0)
        dims_after = dims.tolist() if hasattr(dims, "tolist") else list(dims)
        self.assertEqual(dims_after, dims_before)

    def test_multiple_axes_all_representations_and_keep_types(self):
        combinations = itertools.product(
            DTYPES,
            ((1, 2), (-1, -2)),
            ("list", "tuple", "numpy", "torch", "numpy_view", "torch_view"),
            (False, True),
            ("python", "numpy", "torch"),
        )
        for dtype, axes, representation, keep, keep_type in combinations:
            with self.subTest(dtype=dtype, axes=axes, rep=representation, keep=keep):
                x = torch.linspace(-20, 20, 24).reshape(2, 3, 4).to(dtype)
                argument = keep
                if keep_type == "numpy":
                    argument = np.bool_(keep)
                elif keep_type == "torch":
                    argument = torch.tensor(keep)
                self.check_case(x, axes, representation, keep, argument)

    def test_single_axis_and_non_contiguous_controls(self):
        combinations = itertools.product(
            DTYPES, ("list", "tuple", "numpy", "torch"), (False, True)
        )
        for dtype, representation, keep in combinations:
            with self.subTest(dtype=dtype, rep=representation, keep=keep):
                x = torch.arange(24).reshape(2, 3, 4).to(dtype).transpose(0, 2)
                self.assertFalse(x.is_contiguous())
                self.check_case(x, (-2,), representation, keep, keep)

    def test_default_keep_and_scalar_dim_controls(self):
        for dtype, dim in itertools.product(
            DTYPES, (0, np.int64(0), np.array(0), torch.tensor(0))
        ):
            with self.subTest(dtype=dtype, dim_type=type(dim).__name__):
                x = torch.tensor([[-100, 0, 100], [0, 1, 2]], dtype=dtype)
                result = ACLNN(x, dim=dim)[0]
                expected = torch.from_numpy(reference(x, (0,), False)).to(dtype)
                self.assertEqual(result.shape, expected.shape)
                self.assertEqual(result.dtype, dtype)
                torch.testing.assert_close(result, expected, rtol=0.01, atol=0.01)

    def test_empty_and_rank_eight_tensors(self):
        for dtype, keep, shape in itertools.product(
            DTYPES, (False, True), ((2, 0, 4), (0, 3, 4), (2, 1, 2, 1, 3, 1, 2, 1))
        ):
            with self.subTest(dtype=dtype, keep=keep, shape=shape):
                x = torch.ones(shape, dtype=dtype)
                self.check_case(x, (-1, -2), "numpy", keep, keep)

    def test_registered_kernel_explicit_axis_controls(self):
        combinations = itertools.product(DTYPES, ((1, 2), (-1, -2)), (False, True))
        for dtype, axes, keep in combinations:
            with self.subTest(dtype=dtype, axes=axes, keep=keep):
                x = torch.arange(24).reshape(2, 3, 4).to(dtype)
                if dtype == torch.bfloat16:
                    from ml_dtypes import bfloat16

                    array = x.view(torch.uint16).numpy().view(bfloat16)
                else:
                    array = x.numpy()
                before = array.tobytes()
                actual = KERNEL(array, axes=np.array(axes), keep_dims=keep)
                expected = reference(x, axes, keep)
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.dtype, array.dtype)
                np.testing.assert_allclose(
                    actual.astype(np.float64), expected, rtol=0.01, atol=0.01
                )
                self.assertEqual(array.tobytes(), before)


if __name__ == "__main__":
    unittest.main()
