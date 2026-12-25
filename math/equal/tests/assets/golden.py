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
"""Equal 算子测试规范（TTK TestSpec）。

通路覆盖：
  kernel/geir : equal（numpy 入/出）——out = x1 == x2，经 ttk 转 torch 后
                用 torch.eq 计算，再回转 numpy；
  aclnn       : aclnnEqScalar / aclnnInplaceEqScalar /
                aclnnEqTensor / aclnnInplaceEqTensor / aclnnIsInTensorScalar / aclnnIsInScalarTensor（torch 入/出）；
  e2e         : torch.eq / torch.isin（torch 入/出）——真值 torch.eq(input, other) /
                torch.isin(elements, test_elements)。
  tf          : tf.raw_ops.Equal（tf.Tensor 入/出）——numpy 真值 np.equal（EagerTensor 经 .numpy() 桥接），三方直调 tf.raw_ops.Equal(x=, y=)。

三方标杆：kernel/aclnn/e2e 各 Spec 声明 third_party={"torch": ...}，以 torch 独立实现做交叉校验，
真值均由 torch 计算（无符号整型经等价位映射规避 torch 混合类型 promote 限制）；
tf 通路 EqualTensorFlowTestSpec 声明 third_party={"tf": ...}，真值为 numpy 纯 oracle
（np.equal，EagerTensor 经 .numpy() 桥接，bf16 由 ml_dtypes bfloat16 原生承载），
三方直调 tf.raw_ops.Equal(x=, y=)。
竞品框架 import 一律函数体内 lazy（顶层零 torch/tf import）；tf 通路 golden 用 numpy 纯 oracle。
"""

__spec__ = {
    "equal": "EqualTestSpec",
    "aclnnEqScalar": "AclnnEqTestSpec",
    "aclnnInplaceEqScalar": "AclnnInplaceEqTestSpec",
    "aclnnEqTensor": "AclnnEqTestSpec",
    "aclnnInplaceEqTensor": "AclnnInplaceEqTestSpec",
    "aclnnIsInTensorScalar": "AclnnIsInTensorScalarTestSpec",
    "aclnnIsInScalarTensor": "AclnnIsInScalarTensorTestSpec",
    "torch.eq": "TorchEqTestSpec",
    "torch.isin": "TorchIsInTestSpec",
    "tf.raw_ops.Equal": "EqualTensorFlowTestSpec",
}

# TTK 按输出 dtype 查表，输出恒 bool。
_TOLERANCE = {
    "bool": {"standard": "binary_equal"},
}


def _to_torch(value):
    """numpy.ndarray / Python 标量 → torch.Tensor（bfloat16 等非原生 dtype 无损转换）。"""
    import torch

    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (bool, int, float, complex)):
        return torch.as_tensor(value)
    from ttk.utilities import numpy_to_torch_tensor

    if not hasattr(value, "shape"):
        return torch.as_tensor(value)
    return numpy_to_torch_tensor(value)


def _cast_to_out(result, out):
    """按 out 张量 dtype 回写结果（对齐 NPU 输出 dtype）。"""
    if (
        out is not None
        and getattr(out, "dtype", None) is not None
        and result.dtype != out.dtype
    ):
        return result.to(out.dtype)
    return result


def _third_party_inputs(args, kwargs):
    """从三方标杆调用参数中提取两个输入（位置优先，关键字兜底）。"""

    def _pick(idx, names):
        if len(args) > idx:
            return args[idx]
        for name in names:
            if name in kwargs:
                return kwargs[name]
        return None

    lhs = _pick(0, ("self", "selfT", "selfRef", "x1", "input", "element"))
    rhs = _pick(1, ("other", "otherT", "x2", "testElement", "testElements"))
    if lhs is None or rhs is None:
        raise TypeError(
            "third_party: two inputs not provided (args=%r, kwargs=%r)"
            % (args, sorted(kwargs))
        )
    return lhs, rhs


def _map_unsigned(lhs, rhs):
    """任一侧为无符号宽整型时，两侧按位等价映射到 int64（等值逐 bit 保持），否则原样返回。"""
    import torch

    _UNSIGNED_ALL = (torch.uint16, torch.uint32, torch.uint64)
    if isinstance(lhs, torch.Tensor) and isinstance(rhs, torch.Tensor):
        if {lhs.dtype, rhs.dtype} & set(_UNSIGNED_ALL):
            return lhs.to(torch.int64), rhs.to(torch.int64)
    return lhs, rhs


def _equal(lhs, rhs):
    """torch 等值比较；无符号宽整型先经 _map_unsigned 按位映射到 int64。"""
    import torch

    lhs, rhs = _map_unsigned(_to_torch(lhs), _to_torch(rhs))
    return torch.eq(lhs, rhs)


class ThirdPartyImpl:
    """torch 三方标杆：两个输入按位置接收，可带 out 张量。"""

    def __call__(self, *args, **kwargs):
        import torch

        lhs, rhs = _third_party_inputs(args, kwargs)
        out = kwargs.get("out")
        if out is None and len(args) > 2 and isinstance(args[2], torch.Tensor):
            out = args[2]
        return [_cast_to_out(_equal(lhs, rhs), out)]


class EqualTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x1, x2, **kwargs):
        """参数跟随 @equal_def.cpp：x1/x2 张量，输出 y（bool）。"""
        from ttk.utilities import torch_to_numpy_tensor

        return [torch_to_numpy_tensor(_equal(x1, x2))]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = _TOLERANCE


class TensorFlowEqualImpl:
    """tf.raw_ops.Equal 三方标杆：按 TF OpDef 形参名 x/y 接收，直调 tf.raw_ops.Equal。"""

    def __call__(self, x, y, **kwargs):
        import tensorflow as tf

        return [tf.raw_ops.Equal(x=x, y=y)]


def _to_numpy(value):
    """numpy.ndarray / 框架张量 / Python 标量 → numpy.ndarray（零 torch import，tf 通路专用）。"""
    import numpy as np

    if not isinstance(value, np.ndarray) and hasattr(value, "numpy"):
        # 框架张量（TF EagerTensor，含 0 维）：经 .numpy() 桥接，0 维保持 0 维
        value = value.numpy()
    return np.asarray(value)


def _numpy_equal(lhs, rhs):
    """numpy 等值比较：tf 通路 golden 计算核，bf16 由 numpy bfloat16 dtype 原生承载，广播语义同 TF。"""
    import numpy as np

    return np.equal(_to_numpy(lhs), _to_numpy(rhs))


class EqualTensorFlowTestSpec:
    """tf e2e 流程（tf.raw_ops.Equal）：入参按 TF OpDef 名 x/y 绑定，numpy 真值。"""

    @staticmethod
    def golden(x, y, **kwargs):
        """参数跟随 tf.raw_ops.Equal：x/y 张量，输出 bool（TF 广播语义）。"""
        return [_numpy_equal(x, y)]

    third_party = {"tf": TensorFlowEqualImpl}
    tolerance = _TOLERANCE


class AclnnEqTestSpec:
    """aclnnEqScalar / aclnnEqTensor：out = self eq other。"""

    @staticmethod
    def golden(self, other, out, **kwargs):
        """参数跟随 aclnnEqScalar/aclnnEqTensor：self、other（张量或标量）、out。"""
        return [_cast_to_out(_equal(self, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnInplaceEqTestSpec:
    """aclnnInplaceEqScalar / aclnnInplaceEqTensor：selfRef = selfRef eq other。"""

    @staticmethod
    def golden(selfRef, other, **kwargs):
        """参数跟随 aclnnInplaceEqScalar/aclnnInplaceEqTensor：selfRef、other。"""
        return [_cast_to_out(_equal(selfRef, other), selfRef)]

    third_party = {"torch": ThirdPartyImpl}


class TorchEqTestSpec:
    """e2e 流程：torch 入/出。"""

    @staticmethod
    def golden(input, other, out=None, **kwargs):
        """参数跟随 torch.eq：input/other 位置张量，out 为可选输出张量。"""
        return [_cast_to_out(_equal(input, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class IsInTensorScalarThirdPartyImpl:
    """aclnnIsInTensorScalar 的 torch 三方标杆。"""

    def __call__(self, *args, **kwargs):
        import torch

        inp, scalar = _third_party_inputs(args, kwargs)
        invert = kwargs.get("invert", args[3] if len(args) > 3 else False)
        result = _is_in_tensor_scalar(inp, scalar)
        if invert:
            result = torch.logical_not(result)
        out = kwargs.get("out")
        if out is None and len(args) > 4 and isinstance(args[4], torch.Tensor):
            out = args[4]
        return [_cast_to_out(result, out)]


class IsInScalarTensorThirdPartyImpl:
    """aclnnIsInScalarTensor 的 torch 三方标杆。"""

    def __call__(self, *args, **kwargs):
        import torch

        inp = args[0] if args else kwargs.get("element")
        tensor = args[1] if len(args) > 1 else kwargs.get("testElements")
        invert = kwargs.get("invert", args[3] if len(args) > 3 else False)
        result = _is_in_scalar_tensor(inp, tensor)
        if invert:
            result = torch.logical_not(result)
        out = kwargs.get("out")
        if out is None and len(args) > 4 and isinstance(args[4], torch.Tensor):
            out = args[4]
        return [_cast_to_out(result, out)]


class AclnnIsInTensorScalarTestSpec:
    """aclnnIsInTensorScalar：out = element == testElement（可选 invert）。"""

    @staticmethod
    def golden(element, testElement, assumeUnique, invert, out, **kwargs):
        """参数跟随 aclnn_isin_tensor_scalar.h：element 张量、testElement 标量、布尔属性、out。"""
        import torch

        del assumeUnique
        result = _is_in_tensor_scalar(element, testElement)
        if invert:
            result = torch.logical_not(result)
        return [_cast_to_out(result, out)]

    third_party = {"torch": IsInTensorScalarThirdPartyImpl}


class AclnnIsInScalarTensorTestSpec:
    """aclnnIsInScalarTensor：out = element 是否存在于 testElements（0 维 bool）。"""

    @staticmethod
    def golden(element, testElements, assumeUnique, invert, out, **kwargs):
        """参数跟随 aclnn_isin.h：element 标量、testElements 张量、布尔属性、out。"""
        import torch

        del assumeUnique
        result = _is_in_scalar_tensor(element, testElements)
        if invert:
            result = torch.logical_not(result)
        return [_cast_to_out(result, out)]

    third_party = {"torch": IsInScalarTensorThirdPartyImpl}


def _to_scalar(value):
    """Python 标量 → 保留 dtype 的 0 维张量；张量与其余类型原样返回。

    aclnn 侧 aclScalar 按 DT_DOUBLE / DT_INT64 承载 Python float / int 并参与 PromoteType，
    element 与 testElements 统一 cast 到推导类型后比较；torch.isin 把 Python 标量当弱类型，
    float 16777216.5 对 int32/float32 张量按 float32 比较，舍成 16777216.0 后与 16777217 相等，
    与真机结果相反。这里按 aclnn 行为把 float 固定为 float64、int 固定为 int64。
    """
    import torch

    if isinstance(value, bool):
        return torch.tensor(value, dtype=torch.bool)
    if isinstance(value, int):
        return torch.tensor(value, dtype=torch.int64)
    if isinstance(value, float):
        return torch.tensor(value, dtype=torch.float64)
    return value


def _promote_dtype(lhs, rhs):
    """CANN PromoteType 的 torch 等价实现：数值类型 torch.promote_types 与 CANN 推导表一致，

    直接复用；唯一差异是 bool：CANN 把 bool 并入另一侧的非 bool 类型（bool+f32→f32 等），
    而 torch 拒绝 bool 参与数值提升，故显式处理。
    """
    import torch

    if lhs == torch.bool and rhs == torch.bool:
        return torch.bool
    if lhs == torch.bool:
        return rhs
    if rhs == torch.bool:
        return lhs
    return torch.promote_types(lhs, rhs)


def _promote_element_pair(element, tensor):
    """标量 element 与张量 tensor 按 aclnn PromoteType 统一 cast 到同一 dtype。

    标量侧经 _to_scalar 固定 dtype（float→float64、int→int64、bool→bool），对齐 aclnn
    aclScalar 的 DT_DOUBLE / DT_INT64；再与张量统一 cast 到 PromoteType，使 CPU golden
    与真机在同一比较类型下逐元素比较。
    """
    import torch

    element = _to_scalar(element)
    tensor = _to_torch(tensor)
    if isinstance(element, torch.Tensor) and isinstance(tensor, torch.Tensor):
        element, tensor = _map_unsigned(element, tensor)
        dtype = _promote_dtype(tensor.dtype, element.dtype)
        element, tensor = element.to(dtype), tensor.to(dtype)
    return element, tensor


def _is_in_tensor_scalar(element, testElement):
    """aclnnIsInTensorScalar 语义：逐元素判断 element 是否等于 testElement。"""
    import torch

    testElement, element = _promote_element_pair(testElement, element)
    return torch.eq(element, testElement)


def _is_in_scalar_tensor(element, testElements):
    """aclnnIsInScalarTensor 语义：判断标量 element 是否出现在 testElements 中（0 维 bool）。"""
    import torch

    element, testElements = _promote_element_pair(element, testElements)
    return torch.eq(testElements, element).any()


def _is_in(element, testElements):
    """torch.isin(element, testElements) 标量-张量重载语义：判断标量 element 是否
    出现在 testElements 中，输出 0 维 bool（与 aclnnIsInScalarTensor 一致）。
    标量侧按 aclnn 标量规则转 0 维张量，与 testElements 统一 cast 到 PromoteType 后比较。"""
    import torch

    element, testElements = _promote_element_pair(element, testElements)
    return torch.isin(element, testElements)


def _isin_invert(kwargs, default=False):
    """读取 invert 属性（e2e 通路属性名已转 snake_case，invert 无驼峰差异）。"""
    return bool(kwargs.get("invert", default))


class TorchIsInThirdPartyImpl:
    """torch.isin（标量-张量重载）的 torch 三方标杆：element 标量、testElements 张量。"""

    def __call__(self, element, test_elements, *args, **kwargs):
        import torch

        result = _is_in(element, test_elements)
        if _isin_invert(kwargs):
            result = torch.logical_not(result)
        return [result]


class TorchIsInTestSpec:
    """e2e 流程（torch 入/出）：标量-张量重载 out = torch.isin(element, testElements)（0 维 bool）。

    ST 表 ttk_torch_isin_scalar_tensor_st.csv 以 1 个张量（testElements）+ 属性
    element（标量）/ assumeUnique / invert 描述用例，对应 TTK 注册的 torch.isin
    重载 (element: Number, test_elements: Tensor)，参数顺序与 aclnnIsInScalarTensor
    一致；真值取 CPU torch.isin（输出 0 维 bool），标量侧按 aclnn PromoteTypeScalar
    保留 dtype 并与 testElements 统一 cast 到 PromoteType 后比较。
    """

    @staticmethod
    def golden(element, test_elements, *args, **kwargs):
        """参数跟随 torch.isin 标量-张量重载：element 标量、test_elements 张量，assume_unique/invert 属性。"""
        import torch

        del args
        result = _is_in(element, test_elements)
        if _isin_invert(kwargs):
            result = torch.logical_not(result)
        return [result]

    third_party = {"torch": TorchIsInThirdPartyImpl}
