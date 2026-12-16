#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np
import pytest
import tensorflow as tf

from gen_data import gen_data_and_golden


@pytest.mark.parametrize("name", ["float32", "float16", "bfloat16"])
def test_atan_binary_data(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(5517)
    monkeypatch.setattr(np.random, "uniform", rng.uniform)
    gen_data_and_golden("(16,32)", name)

    dtype = np.dtype(tf.as_dtype(name).as_numpy_dtype)
    input_file = tmp_path / f"{name}_input_t_atan.bin"
    golden_file = tmp_path / f"{name}_golden_t_atan.bin"
    assert (
        input_file.stat().st_size
        == golden_file.stat().st_size
        == 16 * 32 * dtype.itemsize
    )

    inputs = np.fromfile(input_file, dtype).astype(np.float32)
    assert -10 <= inputs.min() < 0 < inputs.max() <= 10
    expected = np.arctan(inputs).astype(dtype)
    np.testing.assert_array_equal(np.fromfile(golden_file, dtype), expected)
