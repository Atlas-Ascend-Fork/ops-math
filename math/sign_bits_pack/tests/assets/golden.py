# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ==========================================================================================================

"""SignBitsPack TestSpec — golden + third_party + tolerance.

按 TestSpec 规范编写，覆盖 Kernel/GEIR 和 ACLNN 通路。

通路注册：
  - Kernel/GEIR: sign_bits_pack / SignBitsPack → SignBitsPackTestSpec
  - ACLNN:       aclnnSignBitsPack → AclnnSignBitsPackTestSpec

计算策略：
  - golden: 输入保持原 dtype，直接与 0 比较
  - third_party: 输入保持原 dtype，直接与 0 比较（性能对标用）

竞品情况：SignBitsPack 是 CANN 特有算子，TF/PyTorch 无原生竞品。
按规范"无竞品算子，通过 torch/tf 小算子拼接"，ACLNN golden 与 third_party 用
torch 小算子组合实现，Kernel/GEIR golden 用 NumPy 位打包（非负标志提取 + LSB-first）。

精度标准：输出 uint8，bit-exact（binary_equal），rtol=0 / atol=0。
"""

from __future__ import annotations

__spec__ = {
    "sign_bits_pack": "SignBitsPackTestSpec",
    "SignBitsPack": "SignBitsPackTestSpec",
    "aclnnSignBitsPack": "AclnnSignBitsPackTestSpec",
}

_LSB_WEIGHTS = (1, 2, 4, 8, 16, 32, 64, 128)


def _sign_bits_pack_torch(x: torch.Tensor, size: int) -> torch.Tensor:  # noqa: F821
    """SignBitsPack 核心计算（torch 小算子拼接，无竞品接口）。

    LSB-first: bit0=第1个元素非负标志, bit7=第8个。
    b_i = (x_i >= 0): +0/-0/+Inf → 1, 负数/-Inf/-1.0 → 0。
    尾部非8倍数时补0 bit。
    """
    import torch

    x_flat = x.reshape(-1)
    n = x_flat.shape[0]
    bits = x_flat >= 0
    pad = (-n) % 8
    if pad:
        padding = torch.zeros((pad,), dtype=torch.bool, device=bits.device)
        bits = torch.cat([bits, padding])
    bits = bits.reshape(-1, 8)
    weights = torch.tensor(_LSB_WEIGHTS, dtype=torch.uint8, device=bits.device)
    zero = torch.zeros((), dtype=torch.uint8, device=bits.device)
    packed = torch.zeros((bits.shape[0],), dtype=torch.uint8, device=bits.device)
    for bit in range(8):
        packed = torch.bitwise_or(packed, torch.where(bits[:, bit], weights[bit], zero))
    packed_len = (n + 7) // 8
    return packed.reshape(size, packed_len // size)


class SignBitsPackTestSpec:
    """Kernel / GEIR 通路 — golden 收 numpy.ndarray，third_party 收 torch.Tensor。"""

    @staticmethod
    def golden(x, *, size=1, **kwargs):
        import numpy as np

        size = int(size)
        x_flat = np.ascontiguousarray(x).reshape(-1)
        n = x_flat.shape[0]
        bits = x_flat >= 0
        pad = (-n) % 8
        if pad:
            bits = np.pad(bits, (0, pad), constant_values=False)
        packed = np.packbits(bits, bitorder="little")
        packed_len = (n + 7) // 8
        return [packed.reshape(size, packed_len // size)]

    class ThirdPartyImpl:
        """三方标杆 — 输入保持原 dtype，直接与 0 比较。"""

        def __init__(self, *, size=1, **kwargs):
            self.size = int(size)

        def __call__(self, x, **kwargs):
            return [_sign_bits_pack_torch(x, self.size)]

    third_party = {"torch": ThirdPartyImpl}

    tolerance = {
        "float16": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
    }


class AclnnSignBitsPackTestSpec:
    """ACLNN 通路 — golden / third_party 均收 torch.Tensor。"""

    @staticmethod
    def golden(self, size, out=None, **kwargs):
        result = _sign_bits_pack_torch(self, int(size))
        return [result]

    class ThirdPartyImpl:
        """三方标杆 — 输入保持原 dtype，直接与 0 比较。"""

        def __init__(self, size, out=None, **kwargs):
            self.size = int(size)

        def __call__(instance, self, out=None, **kwargs):
            # Bind the input by its public name, self.
            return [_sign_bits_pack_torch(self, instance.size)]

    third_party = {"torch": ThirdPartyImpl}

    tolerance = {
        "float16": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
    }
