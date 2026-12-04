# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-only regression tests for Eye golden contracts (no device access)."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch


_PATH = Path(__file__).parents[1] / "assets" / "golden.py"
_SPEC = importlib.util.spec_from_file_location("eye_golden_output_contract", _PATH)
_G = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_G)
ACLNN_GOLDEN = getattr(_G, _G.__golden__["aclnn"]["aclnnEye"])
KERNEL_GOLDEN = getattr(_G, _G.__golden__["kernel"]["eye"])


def hand_eye(n, m, dtype):
    values = [int(row == column) for row in range(n) for column in range(m)]
    return torch.tensor(values, dtype=dtype).reshape(n, m)


class TestAclnnEyeGolden(unittest.TestCase):
    def check_result(self, result, n, m, dtype):
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        self.assertEqual(tuple(result[0].shape), (n, m))
        self.assertEqual(result[0].dtype, dtype)
        self.assertTrue(torch.equal(result[0], hand_eye(n, m, dtype)))

    def test_explicit_zero_columns_and_default_dtype(self):
        out = torch.empty((3, 0), dtype=torch.float32)
        self.check_result(ACLNN_GOLDEN(3, 0, out), 3, 0, torch.float32)
        self.check_result(ACLNN_GOLDEN(0, 3), 0, 3, torch.float32)
        self.check_result(ACLNN_GOLDEN(0, 0), 0, 0, torch.float32)

    def test_out_dtype_has_priority_and_out_is_unchanged(self):
        out = torch.full((2, 3), 7, dtype=torch.bfloat16)
        original = out.clone()
        result = ACLNN_GOLDEN(2, 3, out, output_dtypes=["float32"])
        self.check_result(result, 2, 3, torch.bfloat16)
        self.assertTrue(torch.equal(out, original))

    def test_metadata_fallbacks(self):
        self.check_result(
            ACLNN_GOLDEN(2, 3, tensor_dtypes=["bfloat16"]), 2, 3, torch.bfloat16
        )
        self.check_result(
            ACLNN_GOLDEN(2, 3, output_dtypes=[], tensor_dtypes=["bfloat16"]),
            2,
            3,
            torch.bfloat16,
        )
        self.check_result(ACLNN_GOLDEN(2, 3), 2, 3, torch.float32)

    def test_scalar_inputs(self):
        self.check_result(ACLNN_GOLDEN(np.int64(1), np.int64(1)), 1, 1, torch.float32)
        self.check_result(
            ACLNN_GOLDEN(torch.tensor(1), torch.tensor(1)), 1, 1, torch.float32
        )

    def test_kernel_default_and_batch_rules_are_unchanged(self):
        for m in (0, -1):
            result = KERNEL_GOLDEN(2, m, batch_shape=(2,), dtype=0)
            self.assertEqual(result.shape, (2, 2, 2))
            for batch in range(2):
                self.assertTrue(
                    np.array_equal(result[batch], hand_eye(2, 2, torch.float32).numpy())
                )


if __name__ == "__main__":
    unittest.main()
