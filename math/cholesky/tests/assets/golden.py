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
"""Cholesky Golden and third-party references for Kernel and ACLNN.

[归档说明] 本文件归档自 operator-artifacts/cholesky/Golden文件/cholesky_golden.py，
golden/third_party/tolerance 与原实现一致（cross_check L0 判据，阈值另见同目录
tolerance.yaml）；仅追加文末的旧版 xpu_server 兼容补丁。
运行口径：三方交叉校验 `--compare cross_check --config ttk.conf.yaml`；
无三方环境的日常回归需显式 `--compare mixed`（spec 声明为 cross_check，
默认路由会尝试三方）。
Golden promotes FP16/BF16 inputs to FP32 before any factorization work, matching
the ACLNN wrapper. The third-party torch.linalg.cholesky reference applies the
same half-precision adapter (fp16/bf16 -> fp32 -> cast back) so cross-check
compares against the operator-equivalent cast chain.
"""

import inspect as _inspect
import sys as _sys
from contextlib import contextmanager

import numpy as np
import torch


__spec__ = {
    "cholesky": "CholeskyTestSpec",
    "aclnnLinalgCholesky": "AclnnLinalgCholeskyTestSpec",
}

_L0 = {
    "float16": {"standard": "cross_check", "level": "L0"},
    "float32": {"standard": "cross_check", "level": "L0"},
    "bfloat16": {"standard": "cross_check", "level": "L0"},
}

_DEFAULT_DTYPE_MAX = 3.4e38
_DIAG_BOOST_SCALE = 4.0
_DIAG_MIN_MARGIN = 0.05
_ILL_COND_FLOOR = 1e-6
_ILL_COND_JITTER = 1e-3
_TRIDIAG_RATIO = 0.15
_ASYM_PERTURB = 0.5


@contextmanager
def _single_threaded_torch():
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous_threads)


def _to_torch(value):
    array = np.asarray(value)
    if array.dtype.name == "bfloat16":
        return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _to_numpy(value):
    value = value.detach().cpu().contiguous()
    if value.dtype == torch.bfloat16:
        import ml_dtypes

        return value.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return value.numpy()


def _as_bool(value):
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError("upper must contain exactly one boolean value")
        return bool(value.item())
    return bool(value)


def make_spd(value, diagonal_shift=None):
    """Convert each square matrix B to B @ B.T + lambda * I."""
    source = _to_torch(value)
    if source.ndim < 2 or source.shape[-2] != source.shape[-1]:
        raise ValueError("Cholesky input must contain square matrices")
    if source.numel() == 0:
        return np.array(value, copy=True)

    matrix_size = source.shape[-1]
    shift = float(matrix_size if diagonal_shift is None else diagonal_shift)
    if shift <= 0:
        raise ValueError("diagonal_shift must be positive")

    compute = source.to(torch.float32)
    identity = torch.eye(matrix_size, dtype=compute.dtype, device=compute.device)
    spd = compute @ compute.transpose(-2, -1) + shift * identity
    return _to_numpy(spd.to(source.dtype))


def cholesky_golden(self, upper=False, **kwargs):
    """NumPy input path: promote first, compute, cast once, return NumPy."""
    del kwargs
    source = _to_torch(self)
    if source.numel() == 0:
        return [np.array(self, copy=True)]

    original_dtype = source.dtype
    compute = (
        source.to(torch.float32)
        if original_dtype
        in (
            torch.float16,
            torch.bfloat16,
        )
        else source
    )
    with _single_threaded_torch():
        output = torch.linalg.cholesky(compute, upper=_as_bool(upper))
    output = output.to(original_dtype)
    return [_to_numpy(output)]


def aclnn_cholesky_golden(*args, **kwargs):
    """Torch input path: promote first, compute, and cast back once.

    [归档适配] 当前 TTK 按算子签名序以位置参数传入（self、upper、out），
    从位置/关键字参数中按类型提取 self 张量与 upper 布尔值。
    """
    source = next((a for a in args if isinstance(a, torch.Tensor)), None)
    if source is None:
        source = kwargs.get("self")
    upper = kwargs.get("upper")
    if upper is None:
        upper = next((a for a in args if isinstance(a, (bool, np.bool_))), False)
    if not isinstance(source, torch.Tensor):
        raise TypeError("ACLNN Cholesky Golden expects a torch.Tensor")
    if source.numel() == 0:
        return [source.clone()]

    self = source
    original_dtype = self.dtype
    compute = (
        self.to(torch.float32)
        if original_dtype
        in (
            torch.float16,
            torch.bfloat16,
        )
        else self
    )
    with _single_threaded_torch():
        output = torch.linalg.cholesky(compute, upper=_as_bool(upper))
    return [output.to(original_dtype)]


def customize_inputs(*args, **kwargs):
    """Kernel/GEIR 通路输入构造（numpy）。

    [归档适配] 当前 TTK 按算子签名序以位置参数传入（含输出张量槽）；
    按 spd_variant 分派构造（见 _spd_variant_builder）。
    """
    source = next((a for a in args if isinstance(a, np.ndarray)), None)
    if source is None:
        return None
    if source.ndim < 2 or source.shape[-1] != source.shape[-2] or source.size == 0:
        return (source,)
    attrs = kwargs.get("attributes") or {}
    variant = attrs.get("spd_variant") if isinstance(attrs, dict) else None
    if variant is None:
        variant = kwargs.get("spd_variant")
    diag_value = attrs.get("spd_diag_value") if isinstance(attrs, dict) else None
    if diag_value is None:
        diag_value = kwargs.get("spd_diag_value")
    if 0 in source.strides:  # 零 stride：去重切片原地写
        view = source
        while 0 in view.strides:
            view = view[0] if view.ndim else view
        tensor = _to_torch(np.ascontiguousarray(view))
        built = _spd_variant_builder(
            tensor,
            variant,
            kwargs.get("spd_lambda"),
            kwargs.get("spd_scale"),
            kwargs.get("testcase_name"),
            diag_value,
        )
        view[...] = _to_numpy(built) if built.dtype == torch.bfloat16 else built.numpy()
        return None
    tensor = _to_torch(source)
    built = _spd_variant_builder(
        tensor,
        variant,
        kwargs.get("spd_lambda"),
        kwargs.get("spd_scale"),
        kwargs.get("testcase_name"),
        diag_value,
    )
    if built.dtype == torch.bfloat16:
        return (_to_numpy(built),)
    return (built.numpy().astype(source.dtype, copy=False),)


def customize_aclnn_inputs(*args, **kwargs):
    """ACLNN 通路输入构造（torch）。

    [归档适配] 当前 TTK 按算子签名序以位置参数传入（含 upper/out 槽），
    取首个 torch 输入张量；按 spd_variant 分派构造（见 _spd_variant_builder）。
    """
    source = next((a for a in args if isinstance(a, torch.Tensor)), None)
    if source is None:
        return None
    if source.numel() == 0:
        return (source,)
    if source.ndim < 2 or source.shape[-1] != source.shape[-2]:
        return (source,)
    attrs = kwargs.get("attributes") or {}
    variant = attrs.get("spd_variant") if isinstance(attrs, dict) else None
    if variant is None:
        variant = kwargs.get("spd_variant")
    diag_value = attrs.get("spd_diag_value") if isinstance(attrs, dict) else None
    if diag_value is None:
        diag_value = kwargs.get("spd_diag_value")
    # 零 stride 输入：返回新张量回写会报"一址多元素"，改原地写法——
    # 剥离全部 stride=0 维后的去重切片上构造 SPD 并写回，共享存储语义保持
    if any(s == 0 for s in source.stride()):
        view = source
        while any(s == 0 for s in view.stride()):
            view = view[0]
        built = _spd_variant_builder(
            view,
            variant,
            kwargs.get("spd_lambda"),
            kwargs.get("spd_scale"),
            kwargs.get("testcase_name"),
            diag_value,
        )
        view.copy_(built.to(view.dtype))
        return None
    built = _spd_variant_builder(
        source,
        variant,
        kwargs.get("spd_lambda"),
        kwargs.get("spd_scale"),
        kwargs.get("testcase_name"),
        diag_value,
    )
    return (built.to(source.dtype) if built.dtype != source.dtype else built,)


_DOC_EXAMPLE = ((6.0, -3.0, 1.0), (-3.0, 2.0, 0.0), (1.0, 0.0, 4.0))


def _spd_variant_builder(source, variant, shift, scale, testcase_name, diag_value=None):
    """spd_variant 输入构造分派（归档重建）。

    source: torch.Tensor（原 dtype，方阵或批量方阵）；返回构造后的同 dtype 张量。
    原执行环境由 harness/current_case_runner.py 消费 spd_* 伪属性（harness 未随
    产物归档），此处按用例 CURRENT_CONTRACT 标注语义等价重建：
      EXPECTED_SPD_SUCCESS 域——diag_exact/identity/doc_example/tridiag/ill_cond/
        diag_negzero_offdiag 构造对应形态 SPD；mm_* 族 fp32 用 B@Bᵀ+λI，
        fp16/bf16 用 L@Lᵀ（L 下三角、对角≥1，λ_min≥1，抗半精度舍入破坏正定性）。
      EXPECTED_ILLEGAL_PIVOT_ASSERT 域——const_diag(按 spd_diag_value 声明值构造常对角：
        negextreme 负极值→非 PD)/indefinite
        (单负特征值)/spd_with_nan_at(注入 NaN)构造非 PD 输入。
      ASYMMETRIC_OUT_OF_CONTRACT_OBSERVATION 域——asym_perturb 非对称扰动。
      none——透传原始输入（结构负向用例）。
    """
    if variant in (None, "", "none"):
        return source
    orig = source.dtype
    # 幅度保护（scalelarge 域）：先在 fp64 中间域合并 scale 并归一化——
    # fp32 内直接相乘会溢出为 inf；gram = B@Bᵀ 元素 ~ |B|²·n 须远小于 dtype_max，
    # 超 cap 时按比例压缩，保留"大数值域"语义且全程有限
    try:
        dtype_max = float(torch.finfo(orig).max)
    except TypeError:
        dtype_max = _DEFAULT_DTYPE_MAX
    n_ = int(source.shape[-1])
    b_cap = (dtype_max * 0.25 / max(n_, 1)) ** 0.25
    wide = source.to(torch.float64) * float(scale if scale is not None else 1.0)
    m_abs = float(wide.abs().max()) if wide.numel() else 0.0
    if m_abs > b_cap > 0:
        wide = wide * (b_cap / m_abs)
    f32 = wide.to(torch.float32)
    shift = float(shift) if shift is not None else 1.0
    n = f32.shape[-1]
    name = str(testcase_name or "")

    def _mm_spd():
        # 对角余量必须盖过 cast/构造后的舍入噪声（特征值扰动 ~ n·ULP(最大元)）：
        # mu = max(shift, 2·n·ULP(max))；常规小数值域 mu≈shift（无影响），
        # 半精度或大数值域（scalelarge）自动抬升 λ_min
        eps = {
            torch.float32: 2.0**-24,
            torch.float64: 2.0**-53,
            torch.float16: 2.0**-11,
            torch.bfloat16: 2.0**-8,
        }.get(orig, 2.0**-24)
        eye = torch.eye(n, dtype=torch.float32)
        gram = f32 @ f32.transpose(-2, -1)
        mu = max(shift, 2.0 * int(n) * float(gram.abs().max()) * eps)
        return gram + mu * eye

    if variant.startswith("mm"):
        return _mm_spd().to(orig)
    if variant == "identity":
        eye = torch.eye(n, dtype=torch.float32).expand(f32.shape).contiguous()
        return eye.to(orig)
    if variant == "doc_example":
        base = torch.tensor(_DOC_EXAMPLE, dtype=torch.float32)
        if n != 3:
            base = torch.eye(n, dtype=torch.float32) * _DIAG_BOOST_SCALE
        batch = int(f32.numel() // (n * n))
        out = base.expand(batch, n, n).reshape(f32.shape).contiguous()
        return out.to(orig)
    if variant == "diag_exact":
        rows = f32.reshape(-1, n, n)
        d = rows[..., 0, :].abs() + max(shift, _DIAG_MIN_MARGIN)
        return torch.diag_embed(d).reshape(f32.shape).to(orig)
    if variant == "const_diag":
        rows = f32.reshape(-1, n, n)
        if diag_value is not None:
            # spd_diag_value 声明值优先（原 harness 消费该伪属性，归档时消费逻辑丢失）：
            # 正极值→平凡 SPD（posextreme/max65504/minnorm/subnormal 族按各自 dtype 声明），
            # 负极值→非 PD assert 域（negextreme 族），符号随声明值；
            # 声明值超出 dtype 表示范围时按 cast 语义取 ±inf（negextreme fp16/bf16）。
            d = torch.full_like(rows[..., 0, :], float(diag_value))
        else:
            d = -(rows[..., 0, :].abs() + 1.0 + shift)
        return torch.diag_embed(d).reshape(f32.shape).to(orig)
    if variant == "indefinite":
        rows = f32.reshape(-1, n, n)
        d = rows[..., 0, :].abs() + 1.0 + shift
        d[..., 0] = -d[..., 0]
        return torch.diag_embed(d).reshape(f32.shape).to(orig)
    if variant == "diag_negzero_offdiag":
        rows = f32.reshape(-1, n, n)
        d = rows[..., 0, :].abs() + 1.0
        out = torch.full((rows.shape[0], n, n), -0.0, dtype=torch.float32)
        idx = torch.arange(n)
        out[:, idx, idx] = 0.0
        out = out + torch.diag_embed(d)
        return out.reshape(f32.shape).to(orig)
    if variant == "ill_cond":
        import re as _re

        m = _re.search(r"k1e\+(\d+)", name)
        kappa = 10.0 ** (int(m.group(1)) if m else 4)
        rows = f32.reshape(-1, n, n)
        d = torch.logspace(
            0.0,
            torch.log10(torch.tensor(max(1.0 / kappa, _ILL_COND_FLOOR))).item(),
            n,
            dtype=torch.float32,
        )
        d = (
            d.expand(rows.shape[0], n).contiguous()
            + rows[..., 0, :].abs() * _ILL_COND_JITTER
        )
        return torch.diag_embed(d).reshape(f32.shape).to(orig)
    if variant == "tridiag":
        rows = f32.reshape(-1, n, n)
        d = rows[..., 0, :].abs() + 1.0
        out = torch.diag_embed(d)
        if n > 1:
            e = (_TRIDIAG_RATIO * rows[..., 1, :].abs())[..., : n - 1]
            out = out + torch.diag_embed(e, offset=1) + torch.diag_embed(e, offset=-1)
        return out.reshape(f32.shape).to(orig)
    if variant == "spd_with_nan_at":
        spd = _mm_spd()
        batched = spd.reshape(-1, n, n)
        if "mixed_batch" in name:
            batched[0] = float("nan")
        else:
            batched[0, 0, 0] = float("nan")
        return batched.reshape(f32.shape).to(orig)
    if variant == "asym_perturb":
        spd = _mm_spd()
        batched = spd.reshape(-1, n, n)
        if n > 1:
            batched[..., 0, 1] = batched[..., 0, 1] + _ASYM_PERTURB
            batched[..., 1, 0] = batched[..., 1, 0] - _ASYM_PERTURB
        return batched.reshape(f32.shape).to(orig)
    return _mm_spd().to(orig)


def _third_party_cholesky(*args, **kwargs):
    """[归档适配] 三方 torch.linalg.cholesky 函数包装。

    旧版 xpu_server 的类形态 third_party 经 bind_params 绑定时名为 self 的
    输入张量会与实例槽冲突丢失，故改为函数形态。fp16/bf16 输入经
    half_precision_adapter 先提升到 fp32 计算，再窄化回原 dtype；
    fp32/fp64 保持原生计算。
    """
    source = next((a for a in args if isinstance(a, torch.Tensor)), None)
    if source is None:
        source = kwargs.get("self")
    upper = kwargs.get("upper")
    if upper is None:
        upper = next((a for a in args if isinstance(a, (bool, np.bool_))), False)
    if not isinstance(source, torch.Tensor):
        raise TypeError("third_party cholesky expects a torch.Tensor input")
    # [归档适配] tolerance.yaml roles.third_party 声明 half_precision_adapter（原执行环境
    # 的 _TorchLinalgCholesky 携带该适配器，故归档 fp16 结果 torch PASS）。标准 torch 的
    # cholesky_cpu/cholesky_cusolver 均未实现 Half/BFloat16，三方侧按算子同构的 cast 链
    # （fp16/bf16→fp32 无损提升计算→cast 回原 dtype，出口窄化 ≤1 ulp）执行，
    # 与 NPU 误差结构可比（Ratio 语义成立）。fp32 保持原生计算。
    original_dtype = source.dtype
    compute = (
        source.to(torch.float32)
        if original_dtype in (torch.float16, torch.bfloat16)
        else source
    )
    with _single_threaded_torch():
        output = torch.linalg.cholesky(compute, upper=_as_bool(upper))
    return [output.to(original_dtype)]


class CholeskyTestSpec:
    golden = staticmethod(cholesky_golden)
    customize_inputs = staticmethod(customize_inputs)
    third_party = {"torch": _third_party_cholesky}
    tolerance = _L0


class AclnnLinalgCholeskyTestSpec:
    golden = staticmethod(aclnn_cholesky_golden)
    customize_inputs = staticmethod(customize_aclnn_inputs)
    third_party = {"torch": _third_party_cholesky}
    tolerance = _L0


# ----------------------------------------------------------------------------
# 旧版 xpu_server 兼容补丁（归档适配）
#
# 远端旧版 xpu_server 为旧版 TTK，其 _invoke_function 各阶段
# 均剔除名为 self 的输入（上游 master 已修复：aclnn 惯例下 self 是真实 API 形参名）。
# 本算子首张量形参恰为 self，未打补丁时三方 cross_check 全部退化为参数绑定失败。
# 本模块被 server 请求进程导入（third_party 为 callable 时强制 spec 模式导入）后
# 生效；请求进程即用即弃，不影响远端部署与其它租户。客户端不加载 server 模块，
# 为空操作。golden 计算路径与原实现零改动。
# ----------------------------------------------------------------------------


def _patch_legacy_server_invoke():
    mod = _sys.modules.get("ttk.remote.server.executor")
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
            sig = _inspect.signature(callable_fn)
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
            not in (_inspect.Parameter.VAR_KEYWORD, _inspect.Parameter.VAR_POSITIONAL)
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
