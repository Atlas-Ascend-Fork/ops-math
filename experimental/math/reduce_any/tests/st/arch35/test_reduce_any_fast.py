#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Run with the Ascend 950 package active and one NPU visible."""

import unittest

import torch
import torch_npu  # noqa: F401


class TestReduceAnyFastArch35(unittest.TestCase):
    DTYPES = (torch.bool, torch.bfloat16, torch.float32)

    def check_any(self, x, dim, keep=False):
        expected = torch.any(x, dim=dim, keepdim=keep)
        actual = torch.any(x.to("npu"), dim=dim, keepdim=keep).cpu()
        self.assertEqual(actual.dtype, torch.bool)
        self.assertTrue(
            torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)),
            f"{x.dtype} {x.shape} {x.stride()} {dim} keepdim={keep}",
        )

    def test_row_boundaries(self):
        for dtype in self.DTYPES:
            for width in (
                1,
                2,
                3,
                4,
                7,
                16,
                17,
                31,
                32,
                33,
                63,
                65,
                127,
                128,
                129,
                255,
                256,
                257,
                513,
                1024,
                4095,
                4097,
                16384,
                32769,
                65536,
                65537,
            ):
                with self.subTest(dtype=dtype, width=width):
                    x = torch.zeros((37, width), dtype=dtype)
                    x[1, -1] = 1
                    x[2, 0] = 1
                    x[5, width // 2] = 1
                    if dtype != torch.bool:
                        x[6, 0] = -0.0
                        x[7, -1] = float("nan")
                        x[8, 0] = -float("inf")
                        x[9, -1] = -1.125
                        x[10, -1] = torch.finfo(dtype).tiny / 2
                    self.check_any(x, -1)
                    self.check_any(x[0], 0, True)
                    self.check_any(x[1], 0, True)

    def test_complete_tiles(self):
        for dtype in self.DTYPES:
            for row_bytes in (16, 32, 64, 128, 256, 512, 1024, 2048):
                width = row_bytes // torch.empty((), dtype=dtype).element_size()
                with self.subTest(dtype=dtype, width=width):
                    x = torch.zeros((256, width), dtype=dtype)
                    for row in range(0, 255, 3):
                        x[row, (row * 7) % width] = 1
                        x[row + 1, -1] = 1
                    if dtype != torch.bool:
                        x[2::3, :] = -0.0
                        x[31, -1] = float("nan")
                        x[32, 0] = torch.finfo(dtype).tiny / 2
                        x[64, -1] = -float("inf")
                    self.check_any(x, -1, True)
                    self.check_any(x.reshape(2, 8, 16, width), -1)
                    # Copy to device before slicing to keep unaligned offsets.
                    padded = torch.cat((torch.ones(1, dtype=dtype), x.flatten())).to(
                        "npu"
                    )
                    actual = torch.any(padded[1:].view_as(x), -1).cpu()
                    self.assertTrue(torch.equal(actual, torch.any(x, -1)))

    def test_full_and_short_reductions(self):
        for dtype in self.DTYPES:
            for size in (1, 2, 3, 4, *(1 << i for i in range(5, 17))):
                width = max(1, size // torch.empty((), dtype=dtype).element_size())
                with self.subTest(dtype=dtype, width=width):
                    x = torch.zeros(width, dtype=dtype)
                    self.check_any(x, 0)
                    x[-1] = 1
                    self.check_any(x, 0, True)

    def test_word_negative_zero(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.tensor([-0.0], dtype=dtype)
                self.assertTrue(torch.signbit(x).item())
                self.check_any(x, 0)
                self.check_any(x, -1, True)

        # A full word can hold two BF16 values. Check both sign bits.
        for values in ([-0.0, -0.0], [-0.0, 1.0], [-1.0, -0.0]):
            self.check_any(torch.tensor(values, dtype=torch.bfloat16), 0)

    def test_singleton_views(self):
        for shape in ((31, 1), (1, 1, 1), (3, 7, 1), (2, 3, 5, 1), (2, 3, 4, 5, 1)):
            x = torch.zeros(shape, dtype=torch.bool)
            x.flatten()[::3] = True
            for keep in (False, True):
                self.check_any(x, -1, keep)
                for offset in (1, 2, 3):
                    padded = torch.cat(
                        (torch.zeros(offset, dtype=torch.bool), x.flatten())
                    ).to("npu")
                    actual = torch.any(padded[offset:].view_as(x), -1, keepdim=keep)
                    self.assertTrue(
                        torch.equal(actual.cpu(), torch.any(x, -1, keepdim=keep))
                    )
        x = torch.arange(48).reshape(12, 1, 4) % 3 == 0
        dst = torch.zeros(12, 8, dtype=torch.bool, device="npu")
        torch.any(x.to("npu"), 1, out=dst[:, ::2])
        self.assertTrue(torch.equal(dst[:, ::2].cpu(), x[:, 0]))
        self.assertFalse(dst[:, 1::2].cpu().any())

    def test_axes_and_views(self):
        generator = torch.Generator().manual_seed(143)
        cases = (
            ((2, 3, 5, 17), (1, 2)),
            ((3, 4, 5, 7), (0, 2)),
            ((4, 17, 65), 1),
            ((2, 1, 1, 3, 2, 5, 4, 2), (-3, -2, -1)),
            ((3, 256), 0),
            ((128, 257), 0),
            ((4, 128, 64), 1),
            ((2, 3, 4, 5, 6), (1, 2, 3)),
            ((1024, 16), -1),
            ((2, 0, 17), 1),
        )
        for dtype in self.DTYPES:
            for shape, dim in cases:
                with self.subTest(dtype=dtype, shape=shape, dim=dim):
                    x = (torch.rand(shape, generator=generator) < 0.025).to(dtype)
                    if dtype != torch.bool and x.numel() > 12:
                        x.flatten()[2:5] = -0.0
                        x.flatten()[7] = float("nan")
                        x.flatten()[8] = -2.25
                    self.check_any(x, dim)
                    self.check_any(x.transpose(-1, -2), dim, True)


if __name__ == "__main__":
    unittest.main()
