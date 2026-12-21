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
"""Addcmul 算子测试规范（TTK TestSpec）。

kernel/GEIR = addcmul（numpy 入/出）：out = input_data + value * (x1 * x2)；
aclnn = aclnnAddcmul / aclnnInplaceAddcmul（torch 入/出）：
out = self + value * (tensor1 * tensor2)；
e2e = torch.addcmul（torch 入/出）。

参考实现调用 `torch.addcmul`，golden 在 CPU 执行。设备 kernel 与 CPU 在以下行为上
可能存在差异，比对时需注意：

1) 求值次序：CPU 左结合 `(value*t1)*t2`，设备 kernel 为 `(t1*t2)*value`。浮点乘法不满足
   结合律，中间量溢出时结果可能不同；此类边界行不宜纳入 binary 判定。
2) FMA 舍入：设备 kernel 末步为融合乘加（舍入一次），CPU 为分离运算。fp32 结果行应使用
   `mixed` / `requant`；`binary` 适用于粗精度组合。
3) value 越界：整型输入下 value 超出该 dtype 范围时，torch CPU 抛
   `value cannot be converted ... without overflow`，设备整型通路按目标 dtype 回绕
   （如 int8 传 300 回绕为 44）；golden 按 promote dtype 走整型通路并同样回绕。
"""

import math

import torch

__spec__ = {
    "addcmul": "AddcmulTestSpec",
    "aclnnAddcmul": "AclnnAddcmulTestSpec",
    "aclnnInplaceAddcmul": "AclnnInplaceAddcmulTestSpec",
    "torch.addcmul": "TorchAddcmulTestSpec",
}

_DTYPE_STR_TO_TORCH = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "double": torch.float64,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
}

_INT_TORCH_DTYPES = {torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64}
_INT64_ABS_LIMIT = 2**63


def _to_scalar(v):
    if isinstance(v, torch.Tensor):
        return v.item() if v.numel() == 1 else v
    if hasattr(v, "item"):
        return v.item()
    return v


def _promote_dtype(*dtypes):
    """三个输入张量的 promote dtype（torch 的逐级提升规则）。"""
    promote = dtypes[0]
    for dtype in dtypes[1:]:
        promote = torch.promote_types(promote, dtype)
    return promote


def _compute_addcmul(self_t, t1, t2, v, out_dtype):
    """计算 out = self + value * (t1 * t2)，并把结果转换成 out_dtype。

    value 按 **promote 后的 dtype** 处理，而不是按任一输入是否为整型：
    - promote 为整型：value 用 int(v) 向零取整，整型张量直接传给 torch.addcmul，
      torch 的补码运算与设备整型通路（Mul、Mul、Add、溢出回绕，见 addcmul_dag.h）一致；
      value 超出可表示范围时（如 int8 传 300，回绕为 44）先按 promote dtype 回绕再计算——设备这样处理，
      而 torch 直接传会抛 overflow。
    - promote 为浮点/复数：value 用 float(v) 或复数原值参与计算。混合 dtype（如 self fp32 +
      t1/t2 int32、value=2.5）时设备 promote 为 fp32、保留 2.5，按整型截断会得到
      错误期望（13 而非 16）。
    - promote 为整型且 value 为 inf/nan/超出 int64 可表示范围（-2**63 可表示）：这类组合无定义语义
      （设备侧是 C 截断，属未定义行为），直接抛 ValueError，避免产出错误的期望值。

    适用范围：本仓 AscendC 内核只注册 fp16/bf16/fp32/int32（addcmul_def.cpp 注册、
    addcmul_tiling_arch35.cpp 拒绝其余 dtype）；int8/uint8/int16/int64 仅经 aclnn 通路
    （AICPU）出现，其整型 promote/value 回绕按 torch 语义建模；AscendC kernel/GEIR 不覆盖
    这些类型。

    函数末尾把结果转成 out_dtype，若 dtype 已一致则不转。
    """
    target = _DTYPE_STR_TO_TORCH.get(out_dtype) if out_dtype else None
    promote = _promote_dtype(self_t.dtype, t1.dtype, t2.dtype)
    is_int_promote = promote in _INT_TORCH_DTYPES
    self_p = self_t.to(promote)
    t1_p = t1.to(promote)
    t2_p = t2.to(promote)

    if is_int_promote:
        if isinstance(v, float):
            valid_value = math.isfinite(v) and -_INT64_ABS_LIMIT <= v < _INT64_ABS_LIMIT
        elif isinstance(v, int):
            valid_value = -_INT64_ABS_LIMIT <= v < _INT64_ABS_LIMIT
        else:
            valid_value = False
        if not valid_value:
            raise ValueError(
                "addcmul golden: promote dtype %s 下 value=%r 无定义语义（设备侧为 C 截断），"
                "请勿将该组合纳入用例" % (promote, v)
            )
        v_int = int(v)
        info = torch.iinfo(promote)
        if v_int < info.min or v_int > info.max:
            # value 超出 promote dtype 范围：先按 promote dtype 回绕再计算（设备行为）
            v_int = int(torch.tensor(v_int, dtype=torch.int64).to(promote).item())
        res = torch.addcmul(self_p, t1_p, t2_p, value=v_int)
    else:
        value_arg = v if isinstance(v, complex) else float(v)
        res = torch.addcmul(self_p, t1_p, t2_p, value=value_arg)

    if target is not None and res.dtype != target:
        res = res.to(target)
    return res


def _cast_to_out(result, out):
    """按 out 张量的 dtype 回写结果（对齐 NPU 输出 dtype）。"""
    if out is not None and result.dtype != out.dtype:
        return result.to(out.dtype)
    return result


def _third_party_inputs(
    args,
    kwargs,
    first_names=("self", "selfT", "input_data", "input", "x1"),
    second_names=("tensor1", "x1"),
    third_names=("tensor2", "x2"),
):
    """从三方标杆调用参数中提取三个输入张量（位置优先，kwargs 兜底）。

    addcmul 的 value 是标量，单独经 kwargs 读取。
    位置不足时按候选名从 kwargs 回退；仍缺失时抛含 args/kwargs 的明确异常。
    """

    def _pick(idx, names):
        if len(args) > idx:
            return args[idx]
        for name in names:
            if name in kwargs:
                return kwargs[name]
        return None

    first = _pick(0, first_names)
    second = _pick(1, second_names)
    third = _pick(2, third_names)
    missing = [
        n
        for n, v in (("input_data", first), ("tensor1", second), ("tensor2", third))
        if v is None
    ]
    if missing:
        raise TypeError(
            "addcmul third_party: input tensors %s not provided (args=%r, kwargs=%r)"
            % (missing, args, sorted(kwargs))
        )
    return first, second, third


def _value_from(kwargs, default=1.0):
    return _to_scalar(kwargs.get("value", default))


class ThirdPartyImpl:
    """torch 三方标杆（各模式共用）：value 属性绑定，三个输入按位置接收（``self`` 为保留名）。"""

    def __init__(self, *, value=1.0, **kwargs):
        self.value = value

    def __call__(self, *args, **kwargs):
        a, b, c = _third_party_inputs(args, kwargs)
        v = kwargs.get("value", self.value)
        return [torch.addcmul(a, b, c, value=_to_scalar(v))]


class AddcmulTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(input_data, x1, x2, value, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        output_dtypes = tuple(kwargs.get("output_dtypes") or ())
        out_dtype = str(output_dtypes[0]).lower() if output_dtypes else None

        t_data = numpy_to_torch_tensor(input_data)
        t_x1 = numpy_to_torch_tensor(x1)
        t_x2 = numpy_to_torch_tensor(x2)
        v = _to_scalar(numpy_to_torch_tensor(value))

        res = _compute_addcmul(t_data, t_x1, t_x2, v, out_dtype)

        return [torch_to_numpy_tensor(res)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnAddcmulTestSpec:
    """aclnnAddcmul 流程：out = self + value * (tensor1 * tensor2)。"""

    @staticmethod
    def golden(self, tensor1, tensor2, value, out, **kwargs):
        """参数跟随 aclnnAddcmul：self、tensor1、tensor2 张量，value 标量，out 张量。"""
        tensor_dtypes = tuple(kwargs.get("tensor_dtypes") or ())
        out_dtype = tensor_dtypes[-1] if tensor_dtypes else None
        v = _to_scalar(value)
        res = _compute_addcmul(self, tensor1, tensor2, v, out_dtype)
        return [_cast_to_out(res, out)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnInplaceAddcmulTestSpec:
    """aclnnInplaceAddcmul 流程：selfRef += value * (tensor1 * tensor2)。"""

    @staticmethod
    def golden(selfRef, tensor1, tensor2, value, **kwargs):
        """参数跟随 aclnnInplaceAddcmul：selfRef、tensor1、tensor2 张量，value 标量。"""
        tensor_dtypes = tuple(kwargs.get("tensor_dtypes") or ())
        out_dtype = tensor_dtypes[0] if tensor_dtypes else None
        v = _to_scalar(value)
        res = _compute_addcmul(selfRef, tensor1, tensor2, v, out_dtype)
        return [_cast_to_out(res, selfRef)]

    third_party = {"torch": ThirdPartyImpl}


class TorchAddcmulTestSpec:
    """e2e 流程：torch 入/出。"""

    @staticmethod
    def golden(input, tensor1, tensor2, value=1.0, **kwargs):
        """参数跟随 torch.addcmul：input/tensor1/tensor2 位置张量，value 标量。"""
        return [torch.addcmul(input, tensor1, tensor2, value=_to_scalar(value))]

    third_party = {"torch": ThirdPartyImpl}
