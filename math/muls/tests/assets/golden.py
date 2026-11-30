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
"""muls 算子测试规范（TTK TestSpec）。

kernel/GEIR = muls（numpy 入/出）：真值经 numpy_to_torch_tensor 转 torch 计算
torch.mul（整数输入按设备语义：浮点相乘后 int16/int32 截断、int64 四舍五入回写；
complex32 拆实虚部抬 complex64 相乘后拼回），再经 torch_to_numpy_tensor 回转 numpy；
aclnn = aclnnMuls / aclnnInplaceMuls（torch 入/出）：out = mul(self, other)（other 为标量；
Inplace 写回 selfRef）；
e2e = torch.mul（torch 入/出）：真值 torch.mul(input, other)，other 为标量。
"""

import numpy
import torch

__spec__ = {
    "muls": "MulsTestSpec",
    "aclnnMuls": "AclnnMulsTestSpec",
    "aclnnInplaceMuls": "AclnnInplaceMulsTestSpec",
    "torch.mul": "TorchMulTestSpec",
}


def _scalar_value(value):
    """把 value 归一为 python 标量（兼容 numpy 标量 / 0 维张量 / 复数）。"""
    if torch.is_tensor(value):
        value = value.item()
    if isinstance(value, complex):
        return value
    if hasattr(value, "item"):
        return value.item()
    return value


_INT_DTYPES = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.bool,
)


def _torch_muls(x, value):
    """torch.mul 包装：整数/布尔输入时浮点相乘后按设备语义截断/四舍五入回写。"""
    if torch.is_tensor(x) and x.dtype in _INT_DTYPES:
        v = float(_scalar_value(value))
        res = x.float() * v
        if x.dtype == torch.int64:
            return res.round().to(x.dtype)
        return res.trunc().to(x.dtype)
    return torch.mul(x, _scalar_value(value))


def _cast_to_out(result, out):
    """按 out 张量的 dtype 回写结果（对齐 NPU 输出 dtype）。"""
    if out is not None and result.dtype != out.dtype:
        return result.to(out.dtype)
    return result


class ThirdPartyImpl:
    """torch 三方标杆（各模式共用）：标量乘数经属性（value/other）绑定。"""

    def __init__(self, *, value=None, other=None, **kwargs):
        self.factor = value if value is not None else other

    def __call__(self, *args, **kwargs):
        x = args[0] if args else list(kwargs.values())[0]
        return [_torch_muls(x, self.factor)]


class MulsTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x, value=1.0, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        input_dtypes = tuple(kwargs.get("input_dtypes") or ())
        dtype = str(input_dtypes[0]).lower() if input_dtypes else None

        if dtype == "complex32":
            real = torch.from_numpy(numpy.asarray(x)[..., 0]).to(torch.float32)
            imag = torch.from_numpy(numpy.asarray(x)[..., 1]).to(torch.float32)
            v = _scalar_value(value)
            res_torch = torch.stack(
                (
                    torch.mul(real, v).to(torch.float16),
                    torch.mul(imag, v).to(torch.float16),
                ),
                dim=-1,
            )
            return [torch_to_numpy_tensor(res_torch)]

        x_torch = numpy_to_torch_tensor(x)
        return [torch_to_numpy_tensor(_torch_muls(x_torch, value))]

    third_party = {"torch": ThirdPartyImpl}


class AclnnMulsTestSpec:
    """aclnnMuls 流程：out = mul(self, other)，other 为标量。"""

    @staticmethod
    def golden(self, other, out=None, **kwargs):
        return [_cast_to_out(torch.mul(self, _scalar_value(other)), out)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnInplaceMulsTestSpec:
    """aclnnInplaceMuls 流程：selfRef = mul(selfRef, other)，other 为标量。"""

    def golden(selfRef, other, **kwargs):
        return [_torch_muls(selfRef, other)]

    third_party = {"torch": ThirdPartyImpl}


class TorchMulTestSpec:
    """e2e 流程（torch.mul）：torch 入/出，other 为标量。"""

    def golden(input, other, **kwargs):
        return [torch.mul(input, other)]

    third_party = {"torch": ThirdPartyImpl}
