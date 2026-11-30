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

"""Transpose 算子多通路 TTK golden（Kernel + GEIR + ACLNN + E2E 合一）。

同一文件按注册名区分通路（__spec__ key 全通路共用一个命名空间）：

  - "transpose"           → Kernel 通路：CSV op_name，golden 收 numpy.ndarray，
                            参数跟随 op_host/transpose_def.cpp（x, perm）。
  - "Transpose"           → GEIR 通路：GE 类型名（REG_OP(Transpose)），
                            复用 TransposeKernelSpec（GEIR op_name 为 Transpose 时命中）。
  - "Permute"             → GEIR 通路：GE 类型名（REG_OP(Permute)），
                            参数跟随 op_graph/permute_proto.h（x + order 属性）。
  - "aclnnPermute"        → ACLNN 通路：CSV api_name，golden 收 torch.Tensor，
                            参数跟随 op_api/aclnn_permute.h（self, dims, out）。
  - "aclnnChannelShuffle" → ACLNN 通路：CSV api_name，golden 收 torch.Tensor，
                            参数跟随 op_api/aclnn_channel_shuffle.h（self, groups, out）。
  - "torch.permute"        → E2E(torch) 通路：CSV api_name，golden 收 torch.Tensor，
                             签名 torch.permute(input, dims)。
  - "tf.raw_ops.Transpose" → E2E(tf) 通路：CSV api_name，golden 收 tf.Tensor，
                             签名 tf.raw_ops.Transpose(x, perm)。
  - "onnx.Transpose"       → E2E(onnx) 通路：CSV api_name，golden 由 onnx
                             ReferenceEvaluator 直接执行同一模型提供（不覆盖原生实现），
                             本 spec 仅声明 binary_equal tolerance。

通路支持表：

| 通路       | 支持 | 依据 |
|------------|------|------|
| kernel     | 是   | op_host/transpose_def.cpp（arch35 策略族） |
| geir       | 是   | op_graph/transpose_proto.h、op_graph/permute_proto.h |
| aclnn      | 是   | op_api/aclnn_permute.h、op_api/aclnn_channel_shuffle.h |
| e2e torch  | 是   | torch.permute（框架 API；view-only 语义需 contiguous 物化） |
| e2e tf     | 是   | framework/transpose_tf_plugin.cpp（OriginOpType("Transpose")） |
| e2e onnx   | 是   | framework/transpose_onnx_plugin.cpp（ai.onnx::8..18::Transpose）+ onnx ReferenceEvaluator |

纯数据重排，任意 dtype（fp16/fp32/bf16/整型/复数/布尔等）均逐 bit 一致，
故 tolerance 统一 binary_equal，无需浮点阈值。

perm / order 统一由 3 个方法处理，各通路按自身能力组合：

  - parse_perm(dim)        解析为 python int 列表；None / 空序列 → None。
  - handle_empty_perm(perm, dim)  空 perm → 逆序置换。仅用于不支持空 perm 的后端
                           （torch / tf 的 third_party），numpy 由 np.transpose(x, None)
                           原生支持，不调用。
  - normalize_perm(perm, dim)     负轴 → 正轴。仅用于不支持负轴的后端（tf）；
                           numpy / torch / aclnn 原生支持负轴，不调用。

即：支持负数的通路不做 normalize，支持 empty 原生的通路不做 handle_empty；
aclnnPermute / E2E torch 要求显式 perm（空仅对 rank 0 合法），两者都不做。
"""

import numpy as np
import torch

__spec__ = {
    # Kernel 通路
    "transpose": "TransposeKernelSpec",
    # GEIR 通路：GE 类型名（REG_OP(Transpose) / REG_OP(Permute)）
    "Transpose": "TransposeKernelSpec",
    "Permute": "PermuteKernelSpec",
    # ACLNN 通路
    "aclnnPermute": "AclnnPermuteSpec",
    "aclnnChannelShuffle": "AclnnChannelShuffleSpec",
    # E2E 通路：CSV api_name（框架 API 名）
    "torch.permute": "TorchPermuteE2eTestSpec",
    "tf.raw_ops.Transpose": "TransposeTfE2eTestSpec",
    "onnx.Transpose": "OnnxTransposeE2eTestSpec",
}


def parse_perm(dim):
    """dim / perm / dims / order → python int 列表；None / 空序列 → None。

    兼容 list / tuple / np.ndarray / torch.Tensor / tf.Tensor / python 标量。
    返回 None 表示“未给出有效置换”，由各通路决定是否按缺省逆序处理。
    """
    if dim is None:
        return None
    if hasattr(dim, "tolist"):
        dim = dim.tolist()
    elif hasattr(dim, "numpy") and callable(dim.numpy):
        dim = dim.numpy()
    if isinstance(dim, (int, np.integer)):
        return [int(dim)]
    perm = [int(axis) for axis in dim]
    return perm or None


def handle_empty_perm(perm, dim):
    """空 perm → 逆序置换 [dim-1, ..., 0]；非空原样返回。

    仅用于后端不支持空 perm 的通路（torch / tf），用来模拟算子“空 perm 取逆序”
    的缺省语义；numpy 由 ``np.transpose(x, None)`` 原生支持，不调用本函数。
    """
    return perm or list(range(dim - 1, -1, -1))


def normalize_perm(perm, dim):
    """负轴 → axis + dim；非负原样返回。

    仅用于不支持负轴的通路（tf）；torch / numpy / aclnn 原生支持负轴，不调用。
    """
    return [axis + dim if axis < 0 else axis for axis in (perm or ())]


def _bf16_numpy_dtype():
    """bf16 的 numpy dtype：优先 ml_dtypes，缺失时回退 TensorFlow 自带类型。"""
    try:
        import ml_dtypes

        return ml_dtypes.bfloat16
    except ImportError:
        pass
    try:
        import tensorflow as tf

        return tf.bfloat16.as_numpy_dtype
    except ImportError:
        return None


def _as_numpy(x):
    """torch.Tensor（含 bf16）/ numpy → numpy.ndarray。"""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        if x.dtype == torch.bfloat16:
            return x.view(torch.int16).numpy().view(_bf16_numpy_dtype())
        return x.numpy()
    return np.asarray(x)


def _to_torch(x):
    """numpy（含 bf16）/ torch → torch.Tensor。"""
    if isinstance(x, torch.Tensor):
        return x
    arr = np.asarray(x)
    if arr.dtype.name == "bfloat16":
        return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


def _numpy_transpose(x, perm, *, empty_is_default=True):
    """numpy 维度重排。

    ``empty_is_default=True``：perm 为空时交给 ``np.transpose(x, None)`` 原生取逆序
    （Kernel / GEIR 支持空 perm）；``False``：空 perm 保留为 ``[]``，rank 0 合法，
    rank>0 由 numpy 报错，匹配要求显式 perm 的 API（如 aclnnPermute）。
    """
    perm = parse_perm(perm)
    if not empty_is_default and perm is None:
        perm = []
    return np.ascontiguousarray(np.transpose(_as_numpy(x), perm))


def _torch_transpose(x, perm):
    """torch 维度重排；perm 必须是已 parse / 补齐的 python int 列表，结果物化。

    transpose / permute 是纯 view 语义；不 materialize 时三方/性能计时只改元数据、
    不触发 copy kernel（ops-test-kit 的 view-only 算子口径），故统一 contiguous。
    """
    return torch.permute(_to_torch(x), tuple(perm or ())).contiguous()


def _write_out(out, result):
    """把 golden 结果写回预分配的 out（torch / numpy 两种承载），返回 out。"""
    if isinstance(out, torch.Tensor) and isinstance(result, torch.Tensor):
        out.copy_(result)
        return out
    np.copyto(np.asarray(out), np.asarray(result))
    return out


def _channel_shuffle_torch(x, groups):
    """torch 版 ChannelShuffle：通道维(dim=1)拆成 g 组后交换第 1/2 维。"""
    groups = int(groups)
    n, c = x.shape[0], x.shape[1]
    rest = tuple(x.shape[2:])
    shuffled = (
        x.reshape((n, groups, c // groups) + rest).transpose(1, 2).reshape(x.shape)
    )
    return shuffled.contiguous()


def _channel_shuffle_numpy(x, groups):
    """numpy 版 ChannelShuffle（非 torch 承载时使用）。"""
    groups = int(groups)
    n, c = x.shape[0], x.shape[1]
    rest = tuple(x.shape[2:])
    reshaped = x.reshape((n, groups, c // groups) + rest)
    return np.ascontiguousarray(np.swapaxes(reshaped, 1, 2).reshape(x.shape))


class TransposeImpl:
    """三方（torch）Transpose 参考：Kernel / GEIR 通路（perm 输入）。

    torch 不支持空 perm，故用 handle_empty_perm 补齐逆序；负轴原生支持，不 normalize。
    """

    def __call__(self, x, perm, **kwargs):
        tensor = _to_torch(x)
        perm = handle_empty_perm(parse_perm(perm), tensor.dim())
        return _torch_transpose(tensor, perm)


class PermuteImpl:
    """三方（torch）Permute 参考：GEIR 通路（order 属性，独立于 Transpose）。

    order 与 Transpose 的 perm 不是同一个入口，单独保留签名；处理规则一致：
    torch 不支持空 order，故 handle_empty_perm 补逆序；负轴原生支持，不 normalize。
    """

    def __call__(self, x, order=None, **kwargs):
        tensor = _to_torch(x)
        order = handle_empty_perm(parse_perm(order), tensor.dim())
        return _torch_transpose(tensor, order)


class AclnnPermuteImpl:
    """三方（torch）aclnnPermute 参考：ACLNN 通路。

    ACLNN 输入张量名为 "self"，远端/类形态绑定会经 *inputs 按位置送达，
    避免与 Python 实例参数冲突。aclnnPermute 不支持空 perm（dims 必须等于 rank），
    负轴原生支持，故只 parse，不 handle_empty / normalize。
    """

    def __call__(self, *inputs, dims=0, out=None, input_formats=None, **kwargs):
        if len(inputs) != 1:
            raise ValueError("aclnnPermute expects exactly one input tensor")
        return _torch_transpose(inputs[0], parse_perm(dims))


class AclnnChannelShuffleImpl:
    """三方（torch）aclnnChannelShuffle 参考：ACLNN 通路。"""

    def __call__(self, *inputs, groups=1, out=None, input_formats=None, **kwargs):
        if len(inputs) != 1:
            raise ValueError("aclnnChannelShuffle expects exactly one input tensor")
        return _channel_shuffle_torch(_to_torch(inputs[0]), groups)


class TransposeTFImpl:
    """三方（tf）Transpose 参考：覆盖 eager / graph 两种执行模式。

    tf 不支持空 perm 和负轴：空 perm 先 handle_empty_perm 补齐逆序（模拟算子缺省），
    再用 normalize_perm 把负轴转正。
    """

    def __call__(self, x, perm, **kwargs):
        import tensorflow as tf

        x_np = _as_numpy(x)
        perm = normalize_perm(handle_empty_perm(parse_perm(perm), x_np.ndim), x_np.ndim)
        if tf.executing_eagerly():
            out_np = tf.transpose(tf.convert_to_tensor(x_np), perm=perm).numpy()
        else:
            graph = tf.Graph()
            with graph.as_default():
                out_g = tf.transpose(tf.convert_to_tensor(x_np), perm=perm)
            with tf.compat.v1.Session(graph=graph) as sess:
                out_np = sess.run(out_g)
        return np.asarray(out_np)


_TOLERANCE = {
    "float32": {"standard": "binary_equal"},
    "float16": {"standard": "binary_equal"},
    "bfloat16": {"standard": "binary_equal"},
    "int8": {"standard": "binary_equal"},
    "int16": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
    "uint16": {"standard": "binary_equal"},
    "uint32": {"standard": "binary_equal"},
    "uint64": {"standard": "binary_equal"},
    "bool": {"standard": "binary_equal"},
    "hifloat8": {"standard": "binary_equal"},
    "float8_e5m2": {"standard": "binary_equal"},
    "float8_e4m3fn": {"standard": "binary_equal"},
}


class TransposeKernelSpec:
    """Kernel / GEIR Transpose：numpy 输入，(x, perm)。"""

    def golden(x, perm, **kwargs):
        return [_numpy_transpose(x, perm)]

    third_party = {"torch": TransposeImpl, "tf": TransposeTFImpl}
    tolerance = _TOLERANCE


class PermuteKernelSpec:
    """GEIR Permute：numpy 输入，(x, order 属性)，order 缺省/为空时逆序置换。"""

    def golden(x, order=None, **kwargs):
        return [_numpy_transpose(x, order)]

    third_party = {"torch": PermuteImpl}
    tolerance = _TOLERANCE


class AclnnPermuteSpec:
    """ACLNN aclnnPermute：torch 输入，(selfT, dims, out)。

    aclnnPermute 的 dims 必须等于输入 rank（空 dims 仅对 rank 0 合法），
    负轴原生支持；不做 handle_empty / normalize。
    """

    def golden(selfT, dims=None, out=None, **kwargs):
        if isinstance(selfT, torch.Tensor):
            result = _torch_transpose(selfT, parse_perm(dims))
        else:
            result = _numpy_transpose(selfT, dims, empty_is_default=False)
        if out is not None:
            return [_write_out(out, result)]
        return [result]

    third_party = {"torch": AclnnPermuteImpl}
    tolerance = _TOLERANCE


class AclnnChannelShuffleSpec:
    """ACLNN aclnnChannelShuffle：torch 输入，(selfT, groups, out)。"""

    def golden(selfT, groups=1, out=None, **kwargs):
        if isinstance(selfT, torch.Tensor):
            result = _channel_shuffle_torch(selfT, groups)
        else:
            result = _channel_shuffle_numpy(_as_numpy(selfT), groups)
        if out is not None:
            return [_write_out(out, result)]
        return [result]

    third_party = {"torch": AclnnChannelShuffleImpl}
    tolerance = _TOLERANCE


class TorchPermuteImpl:
    """E2E(torch) 三方标杆：走 Tensor.permute，物化到连续内存。

    与 golden 的 torch.permute 函数入口区分，避免三方与真值共用同一 wrapper。
    """

    def __call__(self, input, dims=None, **kwargs):
        return input.permute(*(parse_perm(dims) or ())).contiguous()


class TorchPermuteE2eTestSpec:
    """E2E(torch) 通路：CSV api_name ``torch.permute``。

    签名 ``torch.permute(input, dims)``：golden 直接收 CPU torch.Tensor，
    ``dims`` 由 CSV attributes 提供（如 ``{'dims': [2, 0, 1]}``），是必选参数；
    空 dims 仅对 rank 0 合法（E2E torch 不做 handle_empty）。
    """

    def golden(input, dims=None, **kwargs):
        return [_torch_transpose(input, parse_perm(dims))]

    third_party = {"torch": TorchPermuteImpl}
    tolerance = _TOLERANCE


class TransposeTfE2eTestSpec:
    """E2E(tf) 通路：CSV api_name ``tf.raw_ops.Transpose``。

    与 ``framework/transpose_tf_plugin.cpp`` 的 OriginOpType("Transpose") 对齐：
    TF 前端 API 经 TF adapter 入 GE 图后映射到本仓库 Transpose 算子。

    x / perm 都是 TF raw op 的输入张量（签名 ``Transpose(x, perm, name=None)``）：
    perm 的取值通常由 CSV attributes 同名字段钉住（如 ``{'perm': [2, 0, 1]}``），
    框架会把它写入输入并折叠成 Const 供 GE infershape 读取。golden 固定在 CPU
    执行，避免 ``npu_device.open()`` 后参考实现静默跑在 NPU 上。

    TF 不支持空 perm 和负轴：E2E 的 perm 是必选输入，空 perm 不合法，故不
    handle_empty；负轴用 normalize_perm 转正后交给 tf.raw_ops.Transpose。
    """

    def golden(x, perm, **kwargs):
        import tensorflow as tf

        shape = x.shape
        ndim = shape.rank if getattr(shape, "rank", None) is not None else len(shape)
        perm_val = normalize_perm(parse_perm(perm), ndim)
        with tf.device("/CPU:0"):
            out = tf.raw_ops.Transpose(x=x, perm=perm_val)
        return [out]

    third_party = "tf.raw_ops.Transpose"
    tolerance = _TOLERANCE


class OnnxTransposeE2eTestSpec:
    """E2E(onnx) 通路：CSV api_name ``onnx.Transpose``。

    与 ``framework/transpose_onnx_plugin.cpp`` 的 ai.onnx::8..18::Transpose 对齐。
    **不覆盖 golden**：onnx 通路的真值由 TTK 默认的 onnx ``ReferenceEvaluator``
    跑同一模型给出（onnx 原生实现），本 spec 只声明 binary_equal tolerance，
    避免用 numpy 复刻替代 onnx 自身语义。
    """

    tolerance = _TOLERANCE
