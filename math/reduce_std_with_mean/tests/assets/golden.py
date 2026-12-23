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

"""ReduceStdWithMean Kernel/GEIR 参考实现（TTK TestSpec，``__spec__`` 显式注册）。

数学公式（与 README 一致）：
  invert=false : y = sqrt( sum((x-mean)^2, dim) / max(0, N - correction) )
  invert=true  : y = 1 / sqrt( sum((x-mean)^2, dim) / N + epsilon )
  其中 N = prod(shape[d] for d in dim)

边界语义（与 NPU kernel 对齐）：
  N==0                       → NaN（空张量归约）
  denom<=0 & invert=false    → ss 为 NaN → NaN; ss==0 → NaN(0/0); ss>0 → +Inf
  var==0 & eps==0 & invert=true → +Inf

精度策略（[FR-16] 修正）：FP16/BF16 → 升 FP32 计算；FP32 → 升 FP64 计算（消除大 N 累加精度损失）；
最后回写输入原始 dtype。customize_inputs 仅在输入无特殊值时替换 mean。
third_party 对 FP16/BF16 按 kernel 的 FP32 累加口径计算后回写原 dtype，用于 cross_check 对照。
"""

import numpy as np
import torch

__spec__ = {
    "reduce_std_with_mean": "ReduceStdWithMeanTestSpec",
    # [FR-15] 显式注册 aclnn 通路（aclnnStdMeanCorrection 经 L0 调用本算子）
    "aclnnStdMeanCorrection": "AclnnStdMeanCorrectionTestSpec",
    # aclnnBatchNormStats 经 L0 调用本算子（ReduceVar 求 var，再 Add eps + Pow）
    "aclnnBatchNormStats": "AclnnBatchNormStatsTestSpec",
}


def _normalize_dims(dim, ndim):
    """归一化归约轴：空/None → 全轴；负数索引 wrap；去重 + 排序。"""
    if dim is None:
        return list(range(ndim))
    if isinstance(dim, int):
        dim = [dim]
    dim = list(dim)
    if len(dim) == 0:
        return list(range(ndim))
    norm = []
    seen = set()
    for d in dim:
        nd = d + ndim if d < 0 else d
        if 0 <= nd < ndim and nd not in seen:
            seen.add(nd)
            norm.append(nd)
    return sorted(norm)


def _is_bf16_np(arr):
    """判断 numpy 数组是否为 bfloat16（ml_dtypes 表示为 kind='V', itemsize=2, name 含 'bfloat16'）。"""
    return (
        arr.dtype.kind == "V"
        and arr.dtype.itemsize == 2
        and "bfloat16" in arr.dtype.name
    )


def _np_to_torch(arr):
    """numpy → torch.Tensor，处理 FP32 / FP16 / BF16(ml_dtypes)。

    BF16 的 numpy 表示（ml_dtypes.bfloat16）无法直接 ``torch.from_numpy``，
    需经 int16 视图转换。0 维标量直接转换以保持 0 维形状。
    """
    if isinstance(arr, torch.Tensor):
        return arr
    if _is_bf16_np(arr):
        np_i16 = arr.view(np.int16)
        return torch.from_numpy(np_i16).view(torch.bfloat16)
    if arr.ndim == 0:
        return torch.from_numpy(arr)
    return torch.from_numpy(np.ascontiguousarray(arr))


def _torch_to_np_bf16(t_bf16):
    """torch.bfloat16 → numpy bfloat16（ml_dtypes），经 int16 视图转换。"""
    np_i16 = t_bf16.view(torch.int16).numpy()
    try:
        from ml_dtypes import bfloat16 as bf16_np_dtype
    except ImportError:
        raise RuntimeError("ml_dtypes is required for bfloat16 support")
    return np_i16.view(np.dtype(bf16_np_dtype))


def _torch_to_np_like(t, ref_np_dtype):
    """torch.Tensor → numpy.ndarray，按参考 numpy dtype 转换。"""
    if ref_np_dtype.kind == "V" and ref_np_dtype.itemsize == 2:
        return _torch_to_np_bf16(t)
    return t.numpy()


def _has_special_values(*tensors):
    """检测输入张量是否含特殊值（±inf / NaN / -0.0），兼容 numpy / torch。

    特殊值边界用例（-0.0 / -inf 覆盖）依赖原始输入构造边界行为，customize_inputs
    不应重算 mean 覆盖这些精心构造的值；随机均匀数据实际不会产生这些值。
    """
    for t in tensors:
        if isinstance(t, torch.Tensor):
            if not bool(torch.isfinite(t).all()):
                return True
            zeros = t[t == 0]
            if zeros.numel() and bool(torch.signbit(zeros).any()):
                return True
        elif isinstance(t, np.ndarray) and t.size:
            if not bool(np.isfinite(t).all()):
                return True
            zeros = t[t == 0]
            if zeros.size and bool(np.signbit(zeros).any()):
                return True
    return False


def _compute_std_core(x_t, mean_t, dims, keepdim, invert, epsilon, correction):
    """在给定 torch dtype 下完成 std/invstd 计算（不做 dtype 转换）。

    返回与 ``x_t`` 同 dtype 的输出张量。
    """
    mean_t = mean_t.expand_as(x_t)
    ndim = x_t.dim()
    if len(dims) == 0:
        dims = list(range(ndim))

    diff = x_t - mean_t
    sq = diff * diff

    # torch.sum 必须显式传 dim 参数（仅传 keepdim 在 PyTorch 中非法）
    ss = torch.sum(sq, dim=dims, keepdim=keepdim)
    N = 1
    for a in dims:
        N *= x_t.shape[a]

    if N == 0:
        out = torch.full_like(ss, float("nan"))
    elif invert:
        var = ss / float(N) + float(epsilon)
        out = torch.where(
            var == 0.0,
            torch.full_like(var, float("inf")),
            1.0 / torch.sqrt(var),
        )
    else:
        denom = N - correction
        if denom <= 0:
            out = torch.where(
                torch.isnan(ss) | (ss == 0.0),
                torch.full_like(ss, float("nan")),
                torch.full_like(ss, float("inf")),
            )
        else:
            out = torch.sqrt(ss / float(denom))
    return out


class ReduceStdWithMeanTestSpec:
    """ReduceStdWithMean kernel/GEIR 流程测试规范。

    golden 精度策略：FP16/BF16 升 FP32 计算，FP32 升 FP64 计算（消除大 N 累加精度损失），回写原 dtype。
    ThirdPartyImpl：FP16/BF16 升 FP32 计算后回写原 dtype（对齐 kernel 累加精度），FP32 原生计算。
    """

    def golden(
        x,
        mean,
        dim=None,
        unbiased=True,
        keepdim=False,
        invert=False,
        epsilon=0.001,
        correction=1,
        **kwargs,
    ):
        """CPU golden（kernel/GEIR 流程，入参为 numpy.ndarray）。

        Parameters
        ----------
        x, mean : numpy.ndarray — 输入张量（FP32/FP16/BF16），参数名与 def.cpp 一致。
        dim : list[int] | None — 归约轴，空列表/None 表示全轴。
        unbiased : bool — legacy 字段，correction 优先。
        keepdim : bool
        invert : bool
        epsilon : float
        correction : int — 0=总体, 1=样本；invert=false 时生效。
        """
        # correction 优先于 unbiased
        if correction is None:
            correction = 1 if unbiased else 0

        # 1) numpy → torch，记录原始 numpy / torch dtype
        orig_np_dtype = x.dtype
        x_t = _np_to_torch(x)
        mean_t = _np_to_torch(mean)
        orig_torch_dtype = x_t.dtype

        # 2) 升精度：FP16/BF16 → FP32；FP32 → FP64（[FR-16] 消除大 N 累加精度损失）
        if orig_torch_dtype in (torch.float16, torch.bfloat16):
            x_t = x_t.to(torch.float32)
            mean_t = mean_t.to(torch.float32)
        elif orig_torch_dtype == torch.float32:
            x_t = x_t.to(torch.float64)
            mean_t = mean_t.to(torch.float64)

        # 3) 全部计算在升精度后的 dtype（FP32 或 FP64）下完成
        dims = _normalize_dims(dim, x_t.dim())
        out_fp32 = _compute_std_core(
            x_t, mean_t, dims, keepdim, invert, epsilon, correction
        )

        # 4) 回写原始 dtype
        out_t = out_fp32.to(orig_torch_dtype)
        return [_torch_to_np_like(out_t, orig_np_dtype)]

    def customize_inputs(x, mean, dim=None, **kwargs):
        """计算 x 沿 dim 的真实均值并广播到 x 形状，替换随机 mean。

        保证 (x-mean) 数值合理，避免 FP16 方差溢出；mean dtype 与 x 一致。
        [FR-16] 设计说明：仅当输入不含特殊值时替换。特殊值用例和调用方
        显式构造的极端 mean 不会被覆盖，保留对算子处理任意 mean 输入的验证能力。
        """
        if _has_special_values(x, mean):
            return (x, mean)
        orig_np_dtype = x.dtype
        x_t = _np_to_torch(x)

        # 在 FP32 下计算均值（精度安全）
        x_fp32 = x_t.to(torch.float32)
        dims = _normalize_dims(dim, x_fp32.dim())
        if len(dims) == 0:
            dims = list(range(x_fp32.dim()))

        # torch.mean 必须显式传 dim 参数（仅传 keepdim 在 PyTorch 中非法）
        mean_val = torch.mean(x_fp32, dim=dims, keepdim=True)
        mean_t = mean_val.expand_as(x_fp32).to(x_t.dtype)

        mean_np = _torch_to_np_like(mean_t, orig_np_dtype)
        return (x, mean_np)

    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }

    class ThirdPartyImpl:
        """三方标杆实现：FP16/BF16 升 FP32 计算后回写原 dtype，FP32 原生计算，用于 cross_check 对照。

        参数绑定：attrs → __init__，inputs → __call__。
        """

        def __init__(
            self,
            *,
            dim=None,
            unbiased=True,
            keepdim=False,
            invert=False,
            epsilon=0.001,
            correction=1,
            **kwargs,
        ):
            self.dim = dim
            self.unbiased = unbiased
            self.keepdim = keepdim
            self.invert = invert
            self.epsilon = epsilon
            self.correction = (
                correction if correction is not None else (1 if unbiased else 0)
            )

        def __call__(self, x, mean, **kwargs):
            """x, mean 为 torch.Tensor（由 numpy 转来），FP16/BF16 升 FP32 计算后回写原 dtype。"""
            orig_dtype = x.dtype
            if orig_dtype in (torch.float16, torch.bfloat16):
                x = x.to(torch.float32)
                mean = mean.to(torch.float32)
            dims = _normalize_dims(self.dim, x.dim())
            out = _compute_std_core(
                x,
                mean,
                dims,
                self.keepdim,
                self.invert,
                self.epsilon,
                self.correction,
            )
            out = out.to(orig_dtype)
            return [out]

    third_party = {"torch": ThirdPartyImpl}


class AclnnStdMeanCorrectionTestSpec:
    """aclnnStdMeanCorrection aclnn 通路参考实现。

    签名按 aclnnStdMeanCorrectionGetWorkspaceSize：
      (self, dim, correction, keepdim, stdOut, meanOut) → (std, mean)
    L2 侧 meanOut 也会输出，golden 需同时给出两个结果。
    """

    def golden(
        self, dim=None, correction=1, keepdim=False, stdOut=None, meanOut=None, **kwargs
    ):
        """aclnn golden（入参为 torch.Tensor，经 TTK aclnn 通路分发；stdOut/meanOut 为输出槽，golden 忽略）。"""
        import torch

        x_t = self.to(torch.float32)
        d = _normalize_dims(dim, x_t.dim())
        if len(d) == 0:
            d = list(range(x_t.dim()))

        std, mean = torch.std_mean(x_t, dim=d, correction=correction, keepdim=keepdim)
        return [std, mean]

    def customize_inputs(
        self, dim=None, correction=1, keepdim=False, stdOut=None, meanOut=None, **kwargs
    ):
        # 签名须与 aclnnStdMeanCorrection API 参数计划一致（TTK 以未绑定类属性按位置传参）；
        # 返回 None 表示不做输入定制（原地写法约定）。
        return None

    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }

    class ThirdPartyImpl:
        """三方标杆实现：torch 原生 dtype 直算（不做升精度），用于 cross_check 对照。

        参数绑定：attrs（dim/correction/keepdim）→ __init__；输入张量与输出槽
        → __call__ 按名绑定（TTK XPU 服务端按名绑定，self 须为真实形参，实例槽
        改用 _impl；stdOut/meanOut 为输出槽，三方侧无输出张量，忽略）。
        cross_check 声明而无三方输出时 TTK 判 GOLDEN_FAILURE，故须注册。
        """

        def __init__(
            self,
            *,
            dim=None,
            correction=1,
            keepdim=False,
            **kwargs,
        ):
            self.dim = dim
            self.correction = correction
            self.keepdim = keepdim

        def __call__(_impl, self, stdOut=None, meanOut=None, **kwargs):
            del stdOut, meanOut
            d = _normalize_dims(_impl.dim, self.dim())
            if len(d) == 0:
                d = list(range(self.dim()))
            std, mean = torch.std_mean(
                self, dim=d, correction=_impl.correction, keepdim=_impl.keepdim
            )
            return [std, mean]

    third_party = {"torch": ThirdPartyImpl}


class AclnnBatchNormStatsTestSpec:
    """aclnnBatchNormStats aclnn 通路参考实现。

    签名按 aclnnBatchNormStatsGetWorkspaceSize：
      (input, eps, mean, invstd) → (mean, invstd)
    其中：
      mean   = mean(input)  沿除 channel(dim=1) 外的所有轴
      invstd = 1 / sqrt(var(input) + eps)，var 为总体方差（correction=0）
    """

    def golden(input, eps, mean=None, invstd=None, **kwargs):
        """aclnn golden（入参为 torch.Tensor，mean/invstd 为输出槽，golden 忽略）。

        混合精度策略（与 [FR-16] 一致，对框架 Promote 幂等）：
        - 输入 fp16/bf16 → 升 fp32 计算（本算子内部亦按 fp32 计算）；
        - 输入 fp32/fp64 → 保持原精度：cross_check 下框架已按 DTYPE_PROMOTE_MAP
          升一档喂入（fp32→fp64），golden 不二次干预；close 等模式下进入的
          即原始 dtype；
        - 输出不做回写转换：close 模式下即接口输出 dtype fp32；cross_check 下
          保持 promote 后的计算精度（fp64），比对层统一 promote。
        """
        if input.dtype in (torch.float16, torch.bfloat16):
            input = input.to(torch.float32)
        dims = [d for d in range(input.dim()) if d != 1]

        var, mean_out = torch.var_mean(input, dim=dims, correction=0)
        invstd_out = 1.0 / torch.sqrt(var + float(eps))
        return [mean_out, invstd_out]

    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }

    class ThirdPartyImpl:
        """三方标杆实现：与 NPU 实现同构的混合精度路径，用于 cross_check 对照。

        本算子输出契约固定 fp32、内部按 fp32 计算，故标杆亦将输入升 fp32 计算、
        输出 fp32（而非输入原生 dtype）——否则标杆会携带被测实现不会有的输出
        舍入误差，使比值判据被人为放松。fp32 输入时与原生 dtype 重合。
        注意：比值判据要求标杆与 golden 的计算实现不同（XPU/GPU server 天然
        满足；若三方端与 golden 同为 CPU torch，b≡g 会使判据退化）。

        参数绑定：attrs（eps）→ __init__；输入张量与输出槽 → __call__ 按名绑定
        （TTK XPU 服务端按名绑定，input 须为真实形参，实例槽改用 _impl；
        mean/invstd 为输出槽，三方侧无输出张量，忽略）。
        cross_check 声明而无三方输出时 TTK 判 GOLDEN_FAILURE，故须注册。
        """

        def __init__(self, *, eps=None, **kwargs):
            self.eps = eps

        def __call__(_impl, input, mean=None, invstd=None, **kwargs):
            del mean, invstd
            x_t = input.to(torch.float32)
            dims = [d for d in range(x_t.dim()) if d != 1]
            var, mean_out = torch.var_mean(x_t, dim=dims, correction=0)
            invstd_out = 1.0 / torch.sqrt(var + float(_impl.eps))
            return [mean_out, invstd_out]

    third_party = {"torch": ThirdPartyImpl}
