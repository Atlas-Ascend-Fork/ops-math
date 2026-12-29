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
"""NonFiniteCheck TestSpec: kernel/GEIR (numpy).

found_flag = 1.0 if any element of any tensor in tensor_list is inf/nan, else 0.0.

通路注册:
  - Kernel / GEIR: non_finite_check / NonFiniteCheck -> NonFiniteCheckKernelSpec
"""

import numpy as np

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    pass

__spec__ = {
    "non_finite_check": "NonFiniteCheckKernelSpec",
    "NonFiniteCheck": "NonFiniteCheckKernelSpec",
}


class NonFiniteCheckKernelSpec:
    """Kernel / GEIR 通路 — tensor_list 为 TensorList(DYNAMIC)。"""

    @staticmethod
    def golden(tensor_list, **kwargs):
        if tensor_list is None:
            arrs = []
        elif isinstance(tensor_list, (list, tuple)):
            arrs = list(tensor_list)
        else:
            arrs = [tensor_list]

        found = 0.0
        for a in arrs:
            if a is None:
                continue
            if not np.all(np.isfinite(np.asarray(a))):
                found = 1.0
                break
        return [np.array([found], dtype=np.float32)]
