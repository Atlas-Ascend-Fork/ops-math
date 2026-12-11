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
"""Ger 算子测试规范（TTK TestSpec）。

kernel/GEIR = ger（numpy 入/出）：真值经 numpy_to_torch_tensor 转 torch 计算
torch.outer（fp16/bf16 抬 fp32 中间精度，匹配 GerDag 的
Cast<float> → Mul<float> → Cast<T>(RINT) 计算链），再经 torch_to_numpy_tensor
回转 numpy；整型/布尔走 torch 类型推导（与 CANN PromoteType 一致）。
aclnn = aclnnGer（torch 入/出）：真值 out = outer(self, vec2) 抬 fp32 中间
精度后按 out dtype 回写（对应 aclnnGer 内 PromoteType + Cast 链路）；
e2e = torch.outer（torch 入/出）：真值 torch.outer(input, vec2)。
"""

import torch

__spec__ = {
    "ger": "GerTestSpec",
    "aclnnGer": "AclnnGerTestSpec",
    "torch.outer": "TorchOuterTestSpec",
}


def _torch_outer(a, b, out_dtype=None):
    """torch.outer 包装：fp16/bf16 抬 fp32 中间精度后按需回写 out dtype。

    Ger 内核（ger_dag.h）恒走 Cast<float> → Mul<float> → Cast<T>(RINT) 链路，
    因此 fp16/bf16 输入先在 fp32 域做外积再回写，消除中间精度差异；整型/布尔
    输入直接 torch.outer（torch 类型推导与 CANN PromoteType 结果一致）。
    """
    compute_dtype = torch.result_type(a, b)
    if compute_dtype in (torch.float16, torch.bfloat16):
        result = torch.outer(a.to(torch.float32), b.to(torch.float32)).to(compute_dtype)
    else:
        result = torch.outer(a, b)
    if out_dtype is not None:
        return result.to(out_dtype)
    return result


def _third_party_inputs(
    args,
    kwargs,
    first_names=("self", "x1", "input"),
    second_names=("vec2", "x2"),
):
    """从三方标杆调用参数中提取两个输入向量（位置优先，kwargs 兜底）。

    位置不足时按候选名从 kwargs 回退（兼容关键字喂参如 self=/x1=/input= 与
    vec2=/x2=）；仍缺失时抛含 args/kwargs 的明确异常，避免裸 IndexError。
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
    if first is None or second is None:
        raise TypeError(
            "third_party: two input tensors not provided (args=%r, kwargs=%r)"
            % (args, sorted(kwargs))
        )
    return first, second


class ThirdPartyImpl:
    """torch 三方标杆（各模式共用）：两个 1-D 向量按位置接收。

    Ger 的 aclnn 入参含 Python 保留名 ``self``，故 ``__call__`` 按位置取
    args[0]/args[1] 而非按名绑定。
    """

    def __call__(self, *args, **kwargs):
        a, b = _third_party_inputs(args, kwargs)
        return [torch.outer(a, b)]


class GerTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x1, x2, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        x1_torch = numpy_to_torch_tensor(x1)
        x2_torch = numpy_to_torch_tensor(x2)
        return [torch_to_numpy_tensor(_torch_outer(x1_torch, x2_torch))]

    third_party = {"torch": ThirdPartyImpl}


class AclnnGerTestSpec:
    """aclnnGer 流程：out = outer(self, vec2)，按 out dtype 回写。"""

    @staticmethod
    def golden(self, vec2, out, **kwargs):
        """参数跟随 aclnnGerGetWorkspaceSize：self/vec2 一维向量、out 输出张量。"""
        return [_torch_outer(self, vec2, out.dtype)]

    third_party = {"torch": ThirdPartyImpl}


class TorchOuterTestSpec:
    """e2e 流程：torch 入/出。"""

    @staticmethod
    def golden(input, vec2, **kwargs):
        """参数跟随 torch.outer：input/vec2 位置张量。"""
        return [torch.outer(input, vec2)]

    third_party = {"torch": ThirdPartyImpl}
