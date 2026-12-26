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
    """Vectorized CPU reference, shape (nframes, nall, 3).

    Semantics match the NPU SIMT kernel:
      center atom:  force[k][i][d] -= sum_a net_deriv[k][i][a] * in_deriv[k][i][a][d]
      neighbor:     force[k][j][d] += sum_{aa in [4j, 4j+4)} net_deriv[k][i][aa] * in_deriv[k][i][aa][d]
    where j = nlist[k][i][j], skipped when j < 0 or j >= nall.

    Implemented with chunked NumPy + np.add.at instead of TensorFlow
    unsorted_segment_sum: keeps float64 precision while bounding temporary
    memory and avoiding the multi-minute TF scatter on large shapes.
    """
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

    out_dtype = np.dtype(calc_dtype)
    force = np.zeros((nframes, nall, COORD_DIM), dtype=out_dtype)
    if nloc == 0:
        return force

    # Keep each chunk's prod tensor around 4M elements (64 MB in float64).
    chunk_atoms = max(1, 4_000_000 // max(1, ndescrpt * COORD_DIM))
    in_atom_stride = ndescrpt * COORD_DIM
    for frame in range(nframes):
        for start in range(0, nloc, chunk_atoms):
            end = min(nloc, start + chunk_atoms)
            atoms = end - start
            net_chunk = np.asarray(
                net_np[frame, start * ndescrpt : end * ndescrpt], dtype=out_dtype
            ).reshape(atoms, nnei, DESCRPT_PER_NEIGHBOR)
            ind_chunk = np.asarray(
                in_np[frame, start * in_atom_stride : end * in_atom_stride],
                dtype=out_dtype,
            ).reshape(atoms, nnei, DESCRPT_PER_NEIGHBOR, COORD_DIM)
            prod = net_chunk[..., None] * ind_chunk

            center = -np.sum(prod, axis=(1, 2), dtype=out_dtype)
            force[frame, start:end] += center

            contrib = np.sum(prod, axis=2, dtype=out_dtype)
            jidx = np.asarray(nlist_np[frame, start * nnei : end * nnei]).reshape(
                atoms, nnei
            )
            valid = (jidx >= 0) & (jidx < nall)
            if np.any(valid):
                seg = jidx[valid].astype(np.int64, copy=False)
                weights = contrib[valid]
                for d in range(COORD_DIM):
                    np.add.at(force[frame, :, d], seg, weights[:, d])
    return force


class ProdForceSeATfE2eTestSpec:
    """E2E TF spec for the npu_device plugin-op api_name.

    golden: chunked NumPy vectorized implementation on CPU with float64 precision
    (an independent high-precision reference for cross_check).
    third_party["tf"]: cross_check competitor on the XPU server, preferring
    the DeepMD-kit TF op and falling back to a pure NumPy fp32 implementation.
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
