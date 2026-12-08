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

import numpy as np

__golden__ = {
    "kernel": {"prod_force_se_a": "prod_force_se_a_golden"},
}

__spec__ = {
    "tf.raw_ops.ProdForceSeA": "ProdForceSeATfE2eTestSpec",
    "npu_device.npu_device.gen_npu_ops.prod_force_se_a": "ProdForceSeATfE2eTestSpec",
}

COORD_DIM = 3
DESCRPT_PER_NEIGHBOR = 4


def prod_force_se_a_golden(
    net_deriv, in_deriv, nlist, natoms, *, n_a_sel, n_r_sel, **kwargs
):
    """
    Golden function for prod_force_se_a.
    All the parameters (names and order) follow SE doc prototype definition without outputs.
    All the input Tensors are numpy.ndarray.

    Uses DeepMD-kit TensorFlow op_module.prod_force_se_a as the reference implementation,
    matching the competitor (DeepMD-kit) behavior exactly.

    Competitor interface:
        op_module.prod_force_se_a(net_deriv, in_deriv, nlist, natoms,
                                  n_a_sel=N, n_r_sel=N)
        Source: deepmd-kit source/op/tf/prod_force_multi_device.cc
        Kernel: deepmd-kit source/lib/src/prod_force.cc :: prod_force_a_cpu

    Args:
        net_deriv: np.ndarray, shape (nframes, nloc*nnei*4), dtype float32/float16
        in_deriv:  np.ndarray, shape (nframes, nloc*nnei*4*3), dtype float32/float16
        nlist:     np.ndarray, shape (nframes, nloc*nnei), dtype int32
        natoms:    np.ndarray, shape (2+ntypes,), dtype int32
        n_a_sel:   int, A type neighbor selection count (REQUIRED_ATTR)
        n_r_sel:   int, R type neighbor selection count (REQUIRED_ATTR)
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        atom_force: np.ndarray, shape (nframes, nall, 3), dtype same as input
    """
    from deepmd.tf.env import op_module, tf

    dtype = net_deriv.dtype
    # Competitor TF op supports float32/float64; float16 input requires precision promotion
    calc_dtype = np.float32 if dtype == np.float16 else dtype
    tf_dtype = tf.float32 if calc_dtype == np.float32 else tf.float64

    # Preprocess nlist: clip values >= nall to -1 (invalid neighbor marker)
    # DeepMD TF op does not check j_idx >= nall, causing out-of-bounds writes
    # that crash the golden process. Replace with -1 so the op safely skips them.
    nall = int(natoms[1])
    nlist_safe = nlist.copy()
    nlist_safe[nlist_safe >= nall] = -1

    net_deriv_t = tf.constant(net_deriv.astype(calc_dtype), dtype=tf_dtype)
    in_deriv_t = tf.constant(in_deriv.astype(calc_dtype), dtype=tf_dtype)
    nlist_t = tf.constant(nlist_safe, dtype=tf.int32)
    natoms_t = tf.constant(natoms, dtype=tf.int32)

    # Call DeepMD-kit ProdForceSeA TF op
    # Registration name "ProdForceSeA", Python call name prod_force_se_a
    force_t = op_module.prod_force_se_a(
        net_deriv_t,
        in_deriv_t,
        nlist_t,
        natoms_t,
        n_a_sel=n_a_sel,
        n_r_sel=n_r_sel,
    )

    # Execute computation (compatible with TF 1.x and 2.x)
    # DeepMD op returns SymbolicTensor even in TF2 eager mode, need Session to evaluate
    try:
        force = force_t.numpy()
    except AttributeError:
        with tf.compat.v1.Session() as sess:
            force = sess.run(force_t)

    # DeepMD TF op outputs shape (nframes, nall*3), reshape to (nframes, nall, 3)
    nframes = net_deriv.shape[0]
    force = force.reshape(nframes, nall, 3)

    return force.astype(dtype)


def _try_import_deepmd():
    """Return (op_module, tf) or (None, None)."""
    try:
        from deepmd.tf.env import op_module, tf

        return op_module, tf
    except ImportError:
        try:
            from deepmd.env import op_module, tf

            return op_module, tf
        except ImportError:
            return None, None


def _eval(t):
    """Evaluate a TF tensor to numpy (eager and graph compatible)."""
    try:
        return t.numpy()
    except AttributeError:
        import tensorflow as tf

        with tf.compat.v1.Session() as sess:
            return sess.run(t)


def _to_np(x):
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _force_pure_tf(net_np, in_np, nlist_np, nall, n_a_sel, n_r_sel, calc_dtype):
    """Pure TensorFlow vectorized reference on CPU, shape (nframes, nall, 3).

    Semantics match the NPU SIMT kernel:
      center atom:  force[k][i][d] -= sum_a net_deriv[k][i][a] * in_deriv[k][i][a][d]
      neighbor:     force[k][j][d] += sum_{aa in [4j, 4j+4)} net_deriv[k][i][aa] * in_deriv[k][i][aa][d]
    where j = nlist[k][i][j], skipped when j < 0 or j >= nall.
    """
    import tensorflow as tf

    nnei = int(n_a_sel) + int(n_r_sel)
    if nnei <= 0:
        raise ValueError(f"nnei = n_a_sel + n_r_sel must be > 0, got {nnei}")
    ndescrpt = nnei * DESCRPT_PER_NEIGHBOR
    if net_np.ndim != 2 or net_np.shape[1] % ndescrpt != 0:
        raise ValueError(
            f"net_deriv.shape must be (nframes, nloc * {ndescrpt}) for "
            f"nnei={nnei}, got {net_np.shape}"
        )
    nframes = net_np.shape[0]
    nloc = net_np.shape[1] // ndescrpt
    if not 0 <= nloc <= nall:
        raise ValueError(
            f"nloc={nloc} derived from net_deriv must satisfy 0 <= nloc <= nall={nall}"
        )

    with tf.device("/CPU:0"):
        net = tf.reshape(
            tf.constant(net_np.astype(calc_dtype)), (nframes, nloc, ndescrpt)
        )
        ind = tf.reshape(
            tf.constant(in_np.astype(calc_dtype)), (nframes, nloc, ndescrpt, COORD_DIM)
        )
        prod = net[..., None] * ind

        center = -tf.reduce_sum(prod, axis=2)

        contrib = tf.reduce_sum(
            tf.reshape(prod, (nframes, nloc, nnei, DESCRPT_PER_NEIGHBOR, COORD_DIM)),
            axis=3,
        )
        contrib = tf.reshape(contrib, (nframes, nloc * nnei, COORD_DIM))

        jidx = tf.reshape(
            tf.constant(nlist_np.astype(np.int64)), (nframes, nloc * nnei)
        )
        valid = (jidx >= 0) & (jidx < nall)
        safe = tf.where(
            valid, jidx, tf.fill(tf.shape(jidx), tf.constant(nall, dtype=tf.int64))
        )
        num_seg = nall + 1
        frame_off = tf.range(nframes, dtype=tf.int64)[:, None] * num_seg
        seg = tf.reshape(safe + frame_off, (-1,))
        summed = tf.math.unsorted_segment_sum(
            tf.reshape(contrib, (-1, COORD_DIM)), seg, nframes * num_seg
        )
        neighbor_force = tf.reshape(summed, (nframes, num_seg, COORD_DIM))[:, :nall, :]

        out_tf_dtype = tf.float64 if calc_dtype == np.float64 else tf.float32
        pad = tf.zeros((nframes, nall - nloc, COORD_DIM), dtype=out_tf_dtype)
        force = neighbor_force + tf.concat([center, pad], axis=1)
        return _eval(force)


class ProdForceSeATfE2eTestSpec:
    """E2E TF spec for the npu_device plugin-op api_name.

    golden: pure TF vectorized implementation on CPU with float64 precision
    (an independent high-precision reference for cross_check).
    third_party["tf"]: cross_check competitor on the XPU server, preferring
    the DeepMD-kit TF op and falling back to a pure TF fp32 implementation.
    """

    @staticmethod
    def golden(
        net_deriv, in_deriv, nlist, natoms, n_a_sel, n_r_sel, name=None, **kwargs
    ):
        net_np = _to_np(net_deriv)
        in_np = _to_np(in_deriv)
        nlist_np = _to_np(nlist)
        natoms_np = _to_np(natoms)
        nall = int(natoms_np[1])
        force = _force_pure_tf(
            net_np, in_np, nlist_np, nall, n_a_sel, n_r_sel, np.float64
        )
        return [force]

    class TfE2eThirdPartyImpl:
        """E2E cross_check competitor executed on the XPU server (provider "tf").

        Follows the repo binding contract: __init__ only consumes attributes
        (n_a_sel/n_r_sel), while the input tensors are consumed in __call__.
        """

        def __init__(self, n_a_sel, n_r_sel, **kwargs):
            self.n_a_sel = int(n_a_sel)
            self.n_r_sel = int(n_r_sel)

        def __call__(self, net_deriv, in_deriv, nlist, natoms, **kwargs):
            net_np = _to_np(net_deriv)
            in_np = _to_np(in_deriv)
            nlist_np = _to_np(nlist)
            natoms_np = _to_np(natoms)
            nall = int(natoms_np[1])
            nlist_safe = nlist_np.copy()
            nlist_safe[nlist_safe >= nall] = -1

            op_module, tf = _try_import_deepmd()
            if op_module is not None:
                force_t = op_module.prod_force_se_a(
                    tf.constant(net_np, dtype=tf.float32),
                    tf.constant(in_np, dtype=tf.float32),
                    tf.constant(nlist_safe, dtype=tf.int32),
                    tf.constant(natoms_np, dtype=tf.int32),
                    n_a_sel=self.n_a_sel,
                    n_r_sel=self.n_r_sel,
                )
                force = _eval(force_t)
                return [np.asarray(force).reshape(net_np.shape[0], nall, COORD_DIM)]
            force = _force_pure_tf(
                net_np,
                in_np,
                nlist_np,
                nall,
                self.n_a_sel,
                self.n_r_sel,
                np.float32,
            )
            return [force]

    third_party = {"tf": TfE2eThirdPartyImpl}

    tolerance = {"float32": {"standard": "cross_check", "level": "L1"}}
