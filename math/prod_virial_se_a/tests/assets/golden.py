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

"""prod_virial_se_a 多通路测试规范（Kernel/GEIR + E2E TF）

通路说明:
  - Kernel/GEIR: golden 收 numpy.ndarray；third_party 收 torch.Tensor
    （XPU server 的 torch provider 侧执行）
  - E2E TF（api_name = npu_device.gen_npu_ops.prod_virial_se_a）: golden 收 tf.Tensor/numpy；
    third_party 由 XPU server 侧执行（provider "tf"）

注册名:
  - Kernel/GEIR: "prod_virial_se_a"（CSV op_name）与 "ProdVirialSeA"（GE 类型名）
  - E2E TF: "npu_device.gen_npu_ops.prod_virial_se_a"（CSV api_name）

计算精度语义:
  - golden 按收到的输入 dtype 确定计算精度（float16 输入按 float32 计算，其余保持
    输入精度），内部以 float64 累加后返回计算精度，不做输出 dtype 回投。
  - Kernel/GEIR golden: 优先调用 DeepMD-kit TF op（op_module.prod_virial_se_a，CPU）；
    该框架不可用时回退到独立的 NumPy float64 累加参考实现（CPU），输出保持计算精度。
  - E2E TF golden: 独立的 NumPy float64 累加参考实现（CPU），不依赖被测 TF 插件与
    DeepMD-kit；输入张量转为 numpy 后计算，避免被调度到被测设备。
  - 乘法顺序为 (net * rij) * in，中间累加在 float64 域进行，最后一次性转换到计算
    精度；非有限因子按 IEEE 语义传播；非法邻居（j_idx < 0 或 j_idx >= nall）贡献为 0。
  - third_party（三方比对来源，与 golden 实现相互独立）:
      * Kernel/GEIR: 纯 Torch 独立实现（float64 域计算逐项乘积、按帧最大项量级做
        2 的幂次安全缩放后在 float32 域累加、排序分段确定性归约），结果量化到算子
        输出 dtype；不调用 golden 的参考实现。
      * E2E TF: DeepMD-kit TF op（XPU server 侧执行）；框架不可用时抛出 ImportError。
  - 非法邻居（j_idx < 0 或 j_idx >= nall）贡献为 0，索引裁剪在计算框架侧完成。

比对模式按各 Spec.tolerance 声明（float16/float32 为 standard="cross_check"，
float64 为 standard="isclose"）。
"""

__spec__ = {
    "prod_virial_se_a": "ProdVirialSeATestSpec",
    "ProdVirialSeA": "ProdVirialSeATestSpec",
    "npu_device.gen_npu_ops.prod_virial_se_a": "ProdVirialSeATfE2eSpec",
}

import numpy as np

COORD_DIM = 3
DESCRPT_PER_NEI = 4
VIRIAL_ELEM_NUM = 9
# 安全缩放目标指数：float32 累加域中保留充足增长余量
ACCUM_SAFE_EXP = 60


def _try_import_deepmd():
    """返回 (op_module, tf) 或 (None, None)。"""
    try:
        from deepmd.env import op_module, tf

        return op_module, tf
    except ImportError:
        try:
            from deepmd.tf.env import op_module, tf

            return op_module, tf
        except ImportError:
            return None, None


def _tf_compute(net_deriv_t, in_deriv_t, rij_t, nlist_t, natoms_t, n_a_sel, n_r_sel):
    """DeepMD-kit TF op 计算核心 — TF Tensor -> list。

    nlist 值 >= nall 的邻居在 TF 侧置为 -1（无效邻居跳过语义）。
    """
    op_module, tf = _try_import_deepmd()
    if op_module is None:
        raise ImportError("deepmd-kit is required for _tf_compute (DeepMD TF op path)")

    nall_t = natoms_t[1]
    nlist_safe = tf.where(nlist_t >= nall_t, tf.zeros_like(nlist_t) - 1, nlist_t)

    virial_t, atom_virial_t = op_module.prod_virial_se_a(
        net_deriv_t,
        in_deriv_t,
        rij_t,
        nlist_safe,
        natoms_t,
        n_a_sel=n_a_sel,
        n_r_sel=n_r_sel,
    )

    # symbolic -> eager 转换（DeepMD TF op 返回 symbolic tensor 时需 session run）
    try:
        virial_t.numpy()
        atom_virial_t.numpy()
    except (AttributeError, NotImplementedError):
        with tf.compat.v1.Session() as sess:
            virial_t, atom_virial_t = sess.run([virial_t, atom_virial_t])

    return [virial_t, atom_virial_t]


def _to_np(x):
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _virial_reference_independent(
    net_np, in_np, rij_np, nlist_np, nall, n_a_sel, n_r_sel
):
    """Golden 回退参考实现（NumPy float64 内部累加）。

    按收到 dtype 确定计算精度（float16 输入按 float32，其余保持输入精度）；
    内部在 float64 域按 (net * rij) * in 累加，最后一次性转换到计算精度返回。
    """
    calc_dtype = np.float32 if net_np.dtype == np.float16 else net_np.dtype
    nnei = int(n_a_sel) + int(n_r_sel)
    ndescrpt = nnei * DESCRPT_PER_NEI
    nframes = int(net_np.shape[0])
    nloc = int(net_np.shape[1]) // ndescrpt

    virial = np.zeros((nframes, VIRIAL_ELEM_NUM), dtype=calc_dtype)
    atom_virial = np.zeros((nframes, int(nall) * VIRIAL_ELEM_NUM), dtype=calc_dtype)
    if nframes == 0 or nloc == 0 or nnei == 0:
        return virial, atom_virial

    net = np.asarray(net_np, dtype=np.float64).reshape(
        nframes, nloc, nnei, DESCRPT_PER_NEI
    )
    ind = np.asarray(in_np, dtype=np.float64).reshape(
        nframes, nloc, nnei, DESCRPT_PER_NEI, COORD_DIM
    )
    rij = np.asarray(rij_np, dtype=np.float64).reshape(nframes, nloc, nnei, COORD_DIM)
    jidx = np.asarray(nlist_np, dtype=np.int64).reshape(nframes, nloc, nnei)
    valid = (jidx >= 0) & (jidx < int(nall))

    tmp = np.zeros((nframes, nloc, nnei, COORD_DIM, COORD_DIM), dtype=np.float64)
    with np.errstate(all="ignore"):
        for mu in range(DESCRPT_PER_NEI):
            tmp += (net[..., mu, None, None] * rij[..., None, :]) * ind[
                ..., mu, :, None
            ]
        tmp = np.where(valid[..., None, None], tmp, 0.0)
        virial = tmp.sum(axis=(1, 2)).reshape(nframes, VIRIAL_ELEM_NUM)
        atom_full = np.zeros((nframes, int(nall), VIRIAL_ELEM_NUM), dtype=np.float64)
        if np.any(valid):
            frame_idx = np.broadcast_to(
                np.arange(nframes)[:, None, None], (nframes, nloc, nnei)
            )[valid]
            np.add.at(
                atom_full,
                (frame_idx, jidx[valid]),
                tmp[valid].reshape(-1, VIRIAL_ELEM_NUM),
            )
        atom_virial = atom_full.reshape(nframes, int(nall) * VIRIAL_ELEM_NUM)
    with np.errstate(all="ignore"):
        return virial.astype(calc_dtype, copy=False), atom_virial.astype(
            calc_dtype, copy=False
        )


def _torch_segment_sum(seg, vals, num_seg):
    """确定性的分段求和：按 seg 排序后分段归约，再按唯一索引写回。"""
    import torch

    if seg.numel() == 0:
        return vals.new_zeros((num_seg, vals.shape[-1]))
    order = torch.argsort(seg, stable=True)
    seg_sorted = seg[order]
    vals_sorted = vals[order]
    uniq, counts = torch.unique_consecutive(seg_sorted, return_counts=True)
    sums = torch.segment_reduce(vals_sorted, "sum", lengths=counts, axis=0)
    out = vals.new_zeros((num_seg, vals.shape[-1]))
    out[uniq] = sums
    return out


class ProdVirialSeATestSpec:
    """Kernel / GEIR 流程 — golden 收 numpy.ndarray，third_party 收 torch.Tensor

    输入 (from def.cpp):
      net_deriv: (nframes, nloc*nnei*4) float32/float16
      in_deriv:  (nframes, nloc*nnei*4*3) float32/float16
      rij:       (nframes, nloc*nnei*3) float32/float16
      nlist:     (nframes, nloc*nnei) int32
      natoms:    (2+ntypes,) int32

    属性 (REQUIRED):
      n_a_sel: int
      n_r_sel: int

    输出:
      virial:      (nframes, 9) float32/float16
      atom_virial: (nframes, nall*9) float32/float16
    """

    def golden(net_deriv, in_deriv, rij, nlist, natoms, *, n_a_sel, n_r_sel, **kwargs):
        """CPU Golden — 接收 numpy.ndarray，返回 list[numpy.ndarray]。

        优先调用 DeepMD-kit TF op（CPU）；DeepMD-kit 不可用时使用独立 NumPy
        float64 累加参考实现。输出保持计算精度。
        """
        op_module, tf = _try_import_deepmd()
        nall = int(natoms[1])
        if op_module is None:
            virial, atom_virial = _virial_reference_independent(
                net_deriv, in_deriv, rij, nlist, nall, n_a_sel, n_r_sel
            )
            return [virial, atom_virial]

        dtype = net_deriv.dtype
        calc_dtype = np.float32 if dtype == np.float16 else dtype
        tf_dtype = tf.float32 if calc_dtype == np.float32 else tf.float64

        net_deriv_t = tf.cast(tf.convert_to_tensor(net_deriv), tf_dtype)
        in_deriv_t = tf.cast(tf.convert_to_tensor(in_deriv), tf_dtype)
        rij_t = tf.cast(tf.convert_to_tensor(rij), tf_dtype)
        nlist_t = tf.constant(nlist, dtype=tf.int32)
        natoms_t = tf.constant(natoms, dtype=tf.int32)

        results = _tf_compute(
            net_deriv_t,
            in_deriv_t,
            rij_t,
            nlist_t,
            natoms_t,
            n_a_sel=n_a_sel,
            n_r_sel=n_r_sel,
        )

        return [np.asarray(r) for r in results]

    class ThirdPartyImpl:
        """GPU 三方标杆 — 纯 Torch 独立实现（不依赖 TensorFlow / DeepMD-kit）。

        参数绑定契约：
          __init__(**kwargs): 接收全部输入+属性，完成输入转换与预处理。
            TTK 对类形态每次调用都会重新实例化，预处理耗时计入性能统计口径。
          __call__(): 执行核心计算（计入性能统计）。

        数学语义：逐项计算 (net * rij) * in（float64 域求值），按帧最大项量级做
        2 的幂次安全缩放后在 float32 域累加并按邻居索引做确定性分段散射，再还原
        量纲并量化到算子输出 dtype；非有限因子按 IEEE 语义传播。
        非法邻居（j_idx < 0 或 j_idx >= nall）贡献为 0。
        """

        def __init__(self, **kwargs):
            import torch

            self._torch = torch
            self.n_a_sel = int(kwargs["n_a_sel"])
            self.n_r_sel = int(kwargs["n_r_sel"])

            natoms_t = self._to_torch(kwargs["natoms"])
            self._nall = int(natoms_t.reshape(-1)[1])
            nnei = self.n_a_sel + self.n_r_sel

            net = self._to_torch(kwargs["net_deriv"])
            ind = self._to_torch(kwargs["in_deriv"])
            rij_t = self._to_torch(kwargs["rij"])
            jidx = self._to_torch(kwargs["nlist"]).to(torch.int64)

            self._out_dtype = net.dtype
            calc = torch.float64
            nloc = net.shape[1] // (nnei * DESCRPT_PER_NEI)
            self._nloc = nloc
            self._net = net.to(calc).reshape(net.shape[0], nloc, nnei, DESCRPT_PER_NEI)
            self._ind = ind.to(calc).reshape(
                ind.shape[0], nloc, nnei, DESCRPT_PER_NEI, COORD_DIM
            )
            self._rij = rij_t.to(calc).reshape(rij_t.shape[0], nloc, nnei, COORD_DIM)
            self._jidx = jidx.reshape(jidx.shape[0], nloc, nnei)
            self._nnei = nnei

        @staticmethod
        def _to_torch(x):
            import torch

            if isinstance(x, torch.Tensor):
                return x
            if hasattr(x, "numpy"):
                x = x.numpy()
            return torch.as_tensor(np.ascontiguousarray(np.asarray(x)))

        def __call__(self, net_deriv, in_deriv, rij, nlist, natoms, **kwargs):
            torch = self._torch
            net, ind, rij_t, jidx = self._net, self._ind, self._rij, self._jidx
            nframes = net.shape[0]
            nall = self._nall
            nnei = self._nnei

            if net.numel() == 0 or nnei == 0:
                return [
                    torch.zeros((nframes, VIRIAL_ELEM_NUM), dtype=self._out_dtype),
                    torch.zeros(
                        (nframes, nall * VIRIAL_ELEM_NUM), dtype=self._out_dtype
                    ),
                ]
            valid = (jidx >= 0) & (jidx < nall)
            valid2 = valid[..., None, None]

            def _term_mu(mu):
                base = net[..., mu, None] * rij_t
                return base[:, :, :, None, :] * ind[..., mu, :][:, :, :, :, None]

            with torch.no_grad():
                max_abs = torch.zeros(nframes, dtype=torch.float64, device=net.device)
                for mu in range(DESCRPT_PER_NEI):
                    term = _term_mu(mu)
                    masked_abs = torch.where(valid2, term.abs(), torch.zeros_like(term))
                    max_abs = torch.maximum(
                        max_abs, masked_abs.reshape(nframes, -1).amax(dim=1)
                    )
                _, exp = torch.frexp(max_abs)
                shift = torch.where(
                    max_abs > 0,
                    (exp - ACCUM_SAFE_EXP).clamp(min=0),
                    torch.zeros_like(exp),
                ).to(torch.int64)
                scale = torch.ldexp(
                    torch.ones(nframes, dtype=torch.float64, device=net.device),
                    (-shift).to(torch.int32),
                )
                tmp = torch.zeros(
                    (nframes, self._nloc, nnei, VIRIAL_ELEM_NUM),
                    dtype=torch.float32,
                    device=net.device,
                )
                for mu in range(DESCRPT_PER_NEI):
                    term = _term_mu(mu) * scale[:, None, None, None, None]
                    term = torch.where(valid2, term, torch.zeros_like(term))
                    tmp = tmp + term.reshape(
                        nframes, self._nloc, nnei, VIRIAL_ELEM_NUM
                    ).to(torch.float32)
            virial = tmp.sum(dim=(1, 2)).reshape(nframes, VIRIAL_ELEM_NUM)
            tmp9 = tmp.reshape(nframes, self._nloc * nnei, VIRIAL_ELEM_NUM)
            safe = torch.where(valid, jidx, torch.full_like(jidx, nall))
            num_seg = nall + 1
            frame_off = (
                torch.arange(nframes, dtype=torch.int64, device=tmp.device)[:, None]
                * num_seg
            )
            seg = (safe.reshape(nframes, self._nloc * nnei) + frame_off).reshape(-1)
            summed = _torch_segment_sum(
                seg, tmp9.reshape(-1, VIRIAL_ELEM_NUM), nframes * num_seg
            )
            atom_virial = (
                summed.reshape(nframes, num_seg, VIRIAL_ELEM_NUM)[:, :nall, :]
                .reshape(nframes, nall * VIRIAL_ELEM_NUM)
                .contiguous()
            )
            virial = torch.ldexp(
                virial.to(torch.float64), shift[:, None].to(torch.int32)
            )
            atom_virial = torch.ldexp(
                atom_virial.to(torch.float64), shift[:, None].to(torch.int32)
            )
            return [virial.to(self._out_dtype), atom_virial.to(self._out_dtype)]

    third_party = {
        "torch": ThirdPartyImpl,
    }

    tolerance = {
        "float32": {"standard": "cross_check"},
        "float16": {"standard": "cross_check"},
        "float64": {"standard": "isclose"},
    }


class ProdVirialSeATfE2eSpec:
    """E2E TF 通路（api_name = npu_device.gen_npu_ops.prod_virial_se_a）测试规范。

    - golden：独立的 NumPy float64 累加参考实现（CPU，独立于被测 TF 插件与
      DeepMD-kit），计算精度跟随收到输入的 dtype（float16 按 float32 计算），
      乘法顺序为 (net * rij) * in，输出保持计算精度。
    - third_party["tf"]：cross_check 竞品，XPU server 侧执行，
      调 DeepMD-kit TF op；DeepMD-kit 缺失时抛 ImportError。
    """

    def golden(
        net_deriv, in_deriv, rij, nlist, natoms, n_a_sel, n_r_sel, name=None, **kwargs
    ):
        """E2E TF Golden — 独立 NumPy float64 累加参考实现，CPU 计算。

        入参为 tf.Tensor 或 numpy，统一落 Host 后按 numpy 值在 CPU 计算。
        计算精度跟随收到输入的 dtype（float16 按 float32 计算），输出保持计算精度。
        """
        net_np = _to_np(net_deriv)
        in_np = _to_np(in_deriv)
        rij_np = _to_np(rij)
        nlist_np = _to_np(nlist)
        natoms_np = _to_np(natoms)
        nall = int(natoms_np[1])

        virial, atom_virial = _virial_reference_independent(
            net_np, in_np, rij_np, nlist_np, nall, n_a_sel, n_r_sel
        )
        return [virial, atom_virial]

    class TfE2eThirdPartyImpl:
        """E2E cross_check 竞品（XPU server 侧，provider "tf"）。

        参数绑定契约：__init__(**kwargs) 接收全部输入+属性并预处理；
        __call__() 完成核心计算。TTK 对类形态每次调用都会重新实例化，预处理耗时
        计入性能统计口径。

        调 DeepMD-kit TF op；DeepMD-kit 缺失时抛 ImportError。
        """

        def __init__(self, **kwargs):
            self.n_a_sel = int(kwargs["n_a_sel"])
            self.n_r_sel = int(kwargs["n_r_sel"])

            net_np = _to_np(kwargs["net_deriv"])
            in_np = _to_np(kwargs["in_deriv"])
            rij_np = _to_np(kwargs["rij"])
            nlist_np = _to_np(kwargs["nlist"])
            natoms_np = _to_np(kwargs["natoms"])

            self._orig_dtype = net_np.dtype
            self._nall = int(natoms_np[1])

            self._op_module, self._tf = _try_import_deepmd()
            if self._op_module is None:
                raise ImportError(
                    "deepmd-kit is required for E2E third_party (DeepMD TF op path)"
                )

            # DeepMD op type constraint 仅 float32/float64，float16 提升为 float32
            calc_dtype = (
                np.float32 if self._orig_dtype == np.float16 else self._orig_dtype
            )
            tf_dtype = (
                self._tf.float32 if calc_dtype == np.float32 else self._tf.float64
            )
            self._net_t = self._tf.cast(self._tf.convert_to_tensor(net_np), tf_dtype)
            self._in_t = self._tf.cast(self._tf.convert_to_tensor(in_np), tf_dtype)
            self._rij_t = self._tf.cast(self._tf.convert_to_tensor(rij_np), tf_dtype)
            self._nlist_t = self._tf.constant(nlist_np, dtype=self._tf.int32)
            self._natoms_t = self._tf.constant(natoms_np, dtype=self._tf.int32)

        def __call__(self, **kwargs):
            results = _tf_compute(
                self._net_t,
                self._in_t,
                self._rij_t,
                self._nlist_t,
                self._natoms_t,
                n_a_sel=self.n_a_sel,
                n_r_sel=self.n_r_sel,
            )
            return [np.asarray(r).astype(self._orig_dtype) for r in results]

    third_party = {
        "tf": TfE2eThirdPartyImpl,
    }

    tolerance = {
        "float32": {"standard": "cross_check"},
        "float16": {"standard": "cross_check"},
        "float64": {"standard": "isclose"},
    }
