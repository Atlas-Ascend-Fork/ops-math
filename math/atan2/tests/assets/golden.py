#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Atan2 算子多通路 TTK golden（Kernel + GEIR + ACLNN 合一）。

同一文件按注册名区分通路（__spec__ key 全通路共用一个命名空间）：

  - "atan2"            → Kernel 通路：CSV op_name，golden 收 numpy.ndarray，
                         参数跟随 op_host/atan2_def.cpp（x1, x2），x1=y 坐标、x2=x 坐标。
  - "Atan2"            → GEIR 通路：GE 类型名（op_graph/atan2_proto.h 的 REG_OP(Atan2)），
                         复用 Atan2KernelSpec。
  - "aclnnAtan2"       → ACLNN 通路：CSV api_name，golden 收 torch.Tensor，
                         参数跟随 op_api/aclnn_atan2.h（self, other, out）。
  - "aclnnInplaceAtan2" → ACLNN 原地通路：golden 收 torch.Tensor（selfRef, other），
                         结果写回 selfRef。

通路支持表：

| 通路       | 支持 | 依据 |
|------------|------|------|
| kernel     | 是   | op_host/atan2_def.cpp（arch35 策略族，fp32/fp16/bf16） |
| geir       | 是   | op_graph/atan2_proto.h（REG_OP(Atan2)） |
| aclnn      | 是   | op_api/aclnn_atan2.h（aclnnAtan2 / aclnnInplaceAtan2） |

计算类浮点算子：tolerance 默认 mix_tolerance（NPU vs CPU golden 混合容差，
golden 自动 Promote 升精度：fp16/bf16→fp32、fp32→fp64）。三方交叉校验
（NPU vs golden vs 远端 XPU torch.atan2）不在 spec 声明，运行期显式开启：

    python3 -m ttk kernel/aclnn -i cases.csv --plugin <本文件> \
        --compare cross_check --config ttk.conf.yaml

third_party 为 torch.atan2 独立实现（远端子进程隔离执行）；float64 输出槽位
cross_check 不支持，spec 固定 mix_tolerance 路由。

已知边界（回归用例见 opstest math/atan2 L2）：fp32/bf16 双侧次正规输入
（|y|、|x| ∈ (1.4e-45, 1.18e-38)）时 kernel 的 Div 把次正规操作数当 0，
0/0 → 输出 NaN；fp16 因 half→float 转换后成为 fp32 正常数而免疫。
"""

import inspect
import sys

import numpy as np
import torch

__spec__ = {
    # Kernel 通路（CSV op_name）
    "atan2": "Atan2KernelSpec",
    # GEIR 通路（GE 类型名）
    "Atan2": "Atan2KernelSpec",
    # ACLNN 通路
    "aclnnAtan2": "AclnnAtan2Spec",
    "aclnnInplaceAtan2": "AclnnInplaceAtan2Spec",
}


def _patch_legacy_server_invoke():
    """兼容旧版 xpu_server：其 _invoke_function 各阶段均剔除名为 self 的输入
    （上游 master 已修复：self 是 aclnn 惯例的真实 API 形参名，须按位送达）。
    本模块被 server 请求进程导入时打上等价修复补丁；请求进程即用即弃，
    不影响远端部署与其它租户。客户端侧未加载 server 模块时为空操作。"""
    mod = sys.modules.get("ttk.remote.server.executor")
    if mod is None or not hasattr(mod, "_invoke_function"):
        return

    def _invoke_function(callable_fn, named, attrs, param_order):
        merged = dict(attrs or {})
        merged.update(named)
        try:
            return callable_fn(**merged)
        except TypeError:
            pass
        try:
            pos_vals = list(named.values())
            pos_kwargs = dict(attrs or {})
            return callable_fn(*pos_vals, **pos_kwargs)
        except TypeError as exc:
            bind_error = exc
        try:
            sig = inspect.signature(callable_fn)
        except ValueError:
            raise TypeError(
                f"{getattr(callable_fn, '__name__', callable_fn)} cannot be parameter-bound "
                f"from inputs {list(named.keys())}: no Python signature, "
                f"and both kwargs and positional invocation failed"
            ) from bind_error
        param_names = [
            p
            for p, v in sig.parameters.items()
            if v.kind
            not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
        ]
        if param_order:
            ordered_vals = [
                merged[k] for k in param_order if k in merged and k not in (attrs or {})
            ]
            if len(ordered_vals) <= len(param_names):
                zip_kwargs = dict(attrs or {})
                return callable_fn(**dict(zip(param_names, ordered_vals), **zip_kwargs))
        vals = list(named.values())
        if len(vals) > len(param_names):
            raise TypeError(
                f"{getattr(callable_fn, '__name__', callable_fn)} expects "
                f"{len(param_names)} params {param_names}, got {len(vals)} inputs {list(named.keys())}"
            ) from bind_error
        zip_kwargs = dict(attrs or {})
        return callable_fn(**dict(zip(param_names, vals), **zip_kwargs))

    mod._invoke_function = _invoke_function


_patch_legacy_server_invoke()


def _numpy_to_torch(x):
    """kernel/GEIR 通路 golden 输入（numpy.ndarray）→ torch.Tensor。

    fp16/fp32/fp64 直转；uint16 视为 bf16 位模式（算子浮点输入无真实 uint16 场景），
    左移 16 位按 fp32 解释（bf16 ⊂ fp32，值精确）；其余 dtype 统一升 float32 计算。
    """
    if isinstance(x, torch.Tensor):
        return x
    a = np.asarray(x)
    if a.dtype in (np.float16, np.float32, np.float64):
        return torch.from_numpy(a)
    if a.dtype == np.uint16:
        bits = (a.astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(np.ascontiguousarray(bits))
    return torch.from_numpy(a.astype(np.float32))


def _third_party_atan2(*args, **kwargs):
    """三方 torch.atan2 包装：server 端按形参名（self/selfRef, other）送达时按名取位，
    否则按位置序（C 头形参序）取位。"""
    if len(args) >= 2 and not kwargs:
        return torch.atan2(args[0], args[1])
    pool = dict(kwargs)
    y = pool.pop("self", pool.pop("selfRef", None))
    x = pool.pop("other", None)
    if y is not None and x is not None:
        return torch.atan2(y, x)
    vals = list(pool.values()) or list(args)
    return torch.atan2(vals[0], vals[1])


_TOLERANCE = {
    "float16": {"standard": "mix_tolerance"},
    "bfloat16": {"standard": "mix_tolerance"},
    "float32": {"standard": "mix_tolerance"},
    "float64": {"standard": "mix_tolerance"},
}


class Atan2KernelSpec:
    """Kernel / GEIR Atan2：numpy 输入，(x1, x2)。x1=y 坐标，x2=x 坐标。"""

    def golden(x1, x2, **kwargs):
        return [torch.atan2(_numpy_to_torch(x1), _numpy_to_torch(x2)).numpy()]

    third_party = {"torch": _third_party_atan2}
    tolerance = _TOLERANCE


class AclnnAtan2Spec:
    """ACLNN aclnnAtan2：torch 输入，(self, other, out)。self=y 坐标，other=x 坐标。"""

    def golden(self_t, other, out=None, **kwargs):
        return [torch.atan2(self_t, other)]

    third_party = {"torch": _third_party_atan2}
    tolerance = _TOLERANCE


class AclnnInplaceAtan2Spec:
    """ACLNN aclnnInplaceAtan2：torch 输入，(selfRef, other)，结果写回 selfRef。"""

    def golden(selfRef, other, **kwargs):
        return [torch.atan2(selfRef, other)]

    third_party = {"torch": _third_party_atan2}
    tolerance = _TOLERANCE
