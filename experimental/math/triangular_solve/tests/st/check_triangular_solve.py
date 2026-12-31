# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise ACLNN and the direct zero-width TriangularSolve kernel path."""

import ctypes as c
import itertools
import math
import os
from contextlib import ExitStack

import torch
import torch_npu  # noqa: F401

ptr = c.c_void_p
i64 = c.c_int64
u64 = c.c_uint64
base = c.CDLL("libnnopbase.so")
api = c.CDLL(
    os.path.join(os.environ["ASCEND_CUSTOM_OPP_PATH"], "op_api/lib/libcust_opapi.so")
)
base.aclCreateTensor.argtypes = [ptr, u64, c.c_int, ptr, i64, c.c_int, ptr, u64, ptr]
base.aclCreateTensor.restype = ptr
base.aclDestroyTensor.argtypes = [ptr]
api.aclnnTriangularSolveGetWorkspaceSize.argtypes = [
    ptr,
    ptr,
    c.c_bool,
    c.c_bool,
    c.c_bool,
    ptr,
    ptr,
    ptr,
    ptr,
]
api.aclnnTriangularSolve.argtypes = [ptr, u64, ptr, ptr]

acl = c.CDLL("libascendcl.so")
acl.aclCreateTensorDesc.argtypes = [c.c_int, c.c_int, ptr, c.c_int]
acl.aclCreateTensorDesc.restype = ptr
acl.aclDestroyTensorDesc.argtypes = [ptr]
acl.aclDestroyTensorDesc.restype = None
acl.aclCreateDataBuffer.argtypes = [ptr, c.c_size_t]
acl.aclCreateDataBuffer.restype = ptr
acl.aclDestroyDataBuffer.argtypes = [ptr]
compiler = c.CDLL("libacl_op_compiler.so")
compiler.aclopCompileAndExecute.argtypes = [
    c.c_char_p,
    c.c_int,
    ptr,
    ptr,
    c.c_int,
    ptr,
    ptr,
    ptr,
    c.c_int,
    c.c_int,
    ptr,
    ptr,
]


def check_zero_width_direct(dtype, batch_a, batch_b, n, copy):
    # ACLNN handles an empty RHS with ViewCopy. Submit the operator directly
    # to exercise the stream key, including its rank-one omitted-output slot.
    batch = torch.broadcast_shapes(batch_a, batch_b)
    a_shape = (*batch_a, n, n)
    m_shape = (*batch, n, n) if copy else (1,)
    shapes = (a_shape, (*batch_b, n, 0), (*batch, n, 0), m_shape)
    # Back both matrices with enough space to catch a doubled BF16 transfer
    # without corrupting a neighboring allocation. Only expose the logical sizes.
    elements = math.prod(batch) * n * n
    a = torch.arange(math.prod(a_shape)).remainder(251).to(dtype).view(a_shape)
    src = torch.full((2 * a.numel(),), -1, dtype=dtype)
    src[: a.numel()].copy_(a.flatten())
    expected = torch.full((2 * elements,), -2, dtype=dtype)
    dst = expected.npu()
    if copy:
        expected[:elements].view(m_shape).copy_(a.expand(m_shape))
    empty = torch.zeros((2, 16), dtype=dtype, device="npu")
    storage = (src.npu(), empty[0], empty[1], dst)
    code = 27 if dtype == torch.bfloat16 else 0
    with ExitStack() as cleanup:
        descs, buffers = [], []
        for shape, tensor in zip(shapes, storage):
            dims = (i64 * len(shape))(*shape)
            desc = acl.aclCreateTensorDesc(code, len(shape), dims, 2)
            assert desc
            cleanup.callback(acl.aclDestroyTensorDesc, desc)
            buf = acl.aclCreateDataBuffer(
                tensor.data_ptr(), math.prod(shape) * tensor.element_size()
            )
            assert buf
            cleanup.callback(acl.aclDestroyDataBuffer, buf)
            descs.append(desc)
            buffers.append(buf)
        pair = ptr * 2
        status = compiler.aclopCompileAndExecute(
            b"TriangularSolve",
            2,
            pair(*descs[:2]),
            pair(*buffers[:2]),
            2,
            pair(*descs[2:]),
            pair(*buffers[2:]),
            None,
            1,
            0,
            None,
            torch.npu.current_stream().npu_stream,
        )
        assert status == 0, (status, dtype, shapes)
        torch.npu.synchronize()
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
    assert torch.count_nonzero(empty.cpu()) == 0


def descriptor(t, fmt):
    if t is None:
        return None
    dims = (i64 * t.ndim)(*t.shape)
    stride = (i64 * t.ndim)(*t.stride())
    dtype = 27 if t.dtype == torch.bfloat16 else 0
    storage = (i64 * t.ndim)(*(t.shape if t.is_contiguous() else t.mT.shape))
    return base.aclCreateTensor(
        dims, t.ndim, dtype, stride, 0, fmt, storage, t.ndim, t.data_ptr()
    )


def check(
    dtype, batch_a, batch_b, n, k, upper, transpose, unit, copy, fmt=2, strided=False
):
    a = torch.randn((*batch_a, n, n)).mul_(0.025).to(dtype)
    a.diagonal(dim1=-2, dim2=-1).fill_(2)
    b = torch.randn((*batch_b, n, k)).to(dtype)
    ref = torch.linalg.solve_triangular(
        (a.mT if transpose else a).float(),
        b.float(),
        upper=upper != transpose,
        unitriangular=unit,
    )
    x = torch.empty(ref.shape, dtype=dtype, device="npu")
    m = torch.empty((*ref.shape[:-1], n), dtype=dtype, device="npu") if copy else None
    tensors = (b.npu(), a.npu(), x, m)
    if strided:
        tensors = tuple(
            t.mT.contiguous().mT if t is not None else None for t in tensors
        )
        x, m = tensors[2:]
    tb, ta, tx, tm = handles = [descriptor(t, fmt) for t in tensors]
    size, executor = u64(), ptr()
    status = api.aclnnTriangularSolveGetWorkspaceSize(
        tb, ta, upper, transpose, unit, tx, tm, c.byref(size), c.byref(executor)
    )
    assert status == 0, (status, dtype, n, k)
    workspace = torch.empty(size.value, dtype=torch.uint8, device="npu")
    status = api.aclnnTriangularSolve(
        workspace.data_ptr(), size, executor, torch.npu.current_stream().npu_stream
    )
    assert status == 0, status
    tol = 0.005 if dtype == torch.bfloat16 else 1.0e-4
    torch.testing.assert_close(x.cpu().float(), ref, rtol=tol, atol=tol)
    if copy:
        torch.testing.assert_close(m.cpu(), a.expand(m.shape), rtol=0, atol=0)
    for handle in handles:
        if handle:
            base.aclDestroyTensor(handle)


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    for dtype in (torch.float32, torch.bfloat16):
        count = 0
        # A zero-width RHS still expands the original matrix across batches.
        for copy in (False, True):
            for left, right, n in [((), (), 32), ((), (3,), 9), ((2, 1), (1, 3), 9)]:
                check_zero_width_direct(dtype, left, right, n, copy)
                check(dtype, left, right, n, 0, False, False, False, copy)
                count += 2
        for n, k in [
            (16, 1),
            (32, 40),
            (32, 41),
            (37, 53),
            (64, 128),
            (128, 65),
            (129, 7),
            (191, 127),
            (256, 129),
        ]:
            for upper, trans, unit in itertools.product([False, True], repeat=3):
                check(dtype, (), (), n, k, upper, trans, unit, upper or unit)
                count += 1
        for rank in range(3, 9):
            batch = (2,) * (rank - 2)
            check(dtype, batch, batch, 64, 128, False, False, True, True)
            check(dtype, batch, batch, 33, 17, True, True, False, False)
            count += 2
        # Exercise ring wraparound, uneven per-core counts and both output modes.
        for copy in (False, True):
            check(dtype, (571,), (571,), 64, 128, False, False, True, copy)
            count += 1
        # Multiple RHS panels share one returned matrix. Check odd final
        # slabs in both traversal directions with repeated jobs per core.
        for upper, trans in itertools.product([False, True], repeat=2):
            check(dtype, (31,), (31,), 135, 131, upper, trans, False, True)
            count += 1
        check(dtype, (200,), (200,), 64, 128, False, False, True, True)
        check(dtype, (8,), (8,), 64, 128, False, False, True, False)
        check(dtype, (2, 1), (3,), 64, 128, False, False, True, True)
        check(dtype, (1, 3), (2, 1), 23, 5, False, True, False, False)
        check(dtype, (3,), (3,), 64, 128, False, False, True, True, strided=True)
        check(dtype, (9,), (9,), 129, 67, True, True, False, True, strided=True)
        count += 6
        # Shared input matrices use a zero batch stride. Exercise both
        # inputs, the full-panel pipeline, odd tails and transposed slabs.
        for left, right in [((), (2, 2, 2, 2, 2, 2)), ((59,), (1,))]:
            for unit in (False, True):
                check(dtype, left, right, 64, 128, False, False, unit, True)
                check(dtype, left, right, 16, 55, False, False, unit, False)
                count += 2
            check(dtype, left, right, 137, 131, True, True, False, True)
            check(dtype, left, right, 41, 77, False, True, True, False)
            count += 2
        # Exercise repeated panel loads with odd sizes and aligned coefficient blocks.
        check(dtype, (117,), (117,), 79, 69, True, True, False, True)
        check(dtype, (127,), (127,), 32, 43, False, False, False, True)
        check(dtype, (129,), (129,), 32, 77, False, False, True, False)
        count += 3
        # Interleaved singleton axes, different ranks and ring-buffer wraparound.
        for left, right in [((2, 1, 2, 1, 2, 1), (1, 2, 1, 2, 1, 2)), ((7, 1), (9,))]:
            for unit in (False, True):
                check(dtype, left, right, 64, 128, False, False, unit, True)
                check(dtype, right, left, 48, 77, True, False, unit, False)
                check(dtype, left, right, 131, 139, True, True, unit, True)
                count += 3
        check(dtype, (285,), (285,), 64, 128, False, False, False, True)
        check(dtype, (5, 1), (7,), 32, 31, False, False, False, True, strided=True)
        count += 2
        for size in (16, 32):
            for unit in (False, True):
                check(dtype, (117,), (117,), size, size, False, False, unit, True)
                check(dtype, (1,), (57,), size, size, False, False, unit, False)
                count += 2
        # Dense panel scheduling at a single wave and across multiple waves.
        for batches in (1, 28, 29, 56, 57, 113):
            check(dtype, (batches,), (batches,), 64, 64, False, False, True, True)
            check(dtype, (batches,), (batches,), 128, 127, True, False, False, True)
            count += 2
        # Small paired jobs, odd leftovers, and both sides of the single-wave limit.
        for batches in (2, 14, 16, 32, 63, 64, 112, 114, 342):
            for unit in (False, True):
                check(dtype, (batches,), (batches,), 16, 16, False, False, unit, unit)
                count += 1
        # Odd prologues of one to three rows under forward and reverse traversal.
        for n in (1, 2, 3, 38, 39):
            for trans in (False, True):
                check(dtype, (2,), (), n, 65, False, trans, False, True)
                count += 1
        # Check each change in coefficient slab size and both substitution orders.
        for n in (257, 383, 384, 385, 511, 512):
            for trans in (False, True):
                check(dtype, (2, 1), (3,), n, 67, n % 2 == 0, trans, n % 3 == 0, True)
                count += 1
        # Full-width waves on both sides of the cutoff, including the
        # reverse and transposed coefficient strides and all four DMA slots.
        for upper, trans, unit in itertools.product([False, True], repeat=3):
            check(dtype, (28,), (28,), 64, 128, upper, trans, unit, False)
            check(dtype, (29,), (), 64, 128, upper, trans, unit, True)
            check(dtype, (17, 1), (1, 15), 64, 128, upper, trans, unit, True)
            count += 3
        for n in (4, 8, 12, 24, 56, 124):
            for upper, trans in itertools.product([False, True], repeat=2):
                check(dtype, (113,), (1,), n, 77, upper, trans, False, True)
                count += 1
        # Packed coefficient transfers and short register groups, including
        # two panels per matrix with a short final panel.
        for n in (3, 17, 37, 62, 95, 127):
            for upper, trans in itertools.product([False, True], repeat=2):
                check(dtype, (59,), (59,), n, 81, upper, trans, upper, True)
                check(dtype, (1,), (3,), n, 64, upper, trans, not upper, False)
                count += 2
        # Reuse both slots with negated coefficients and original diagonals.
        for n in (32, 64):
            for upper, unit in itertools.product([False, True], repeat=2):
                check(dtype, (171,), (1,), n, 57, upper, False, unit, True)
                count += 1
        # Constant-size transfers, both output modes, and the first batch
        # requiring another wave. The two-panel jobs only copy A once.
        for n, k in [(16, 16), (32, 32), (32, 64), (64, 64), (64, 128), (128, 128)]:
            limit = 112 if n == 16 else (28 if k == 128 else 56)
            for upper, unit, copy in itertools.product([False, True], repeat=3):
                for batches in (limit, limit + 1):
                    check(dtype, (batches,), (batches,), n, k, upper, False, unit, copy)
                    count += 1
            check(dtype, (1,), (limit,), n, k, False, False, True, True)
            check(dtype, (limit,), (1,), n, k, True, False, False, False)
            count += 2
        # Dense slots must decode each broadcast input independently, even
        # when a panel count above two breaks the shift-based batch mapping.
        for n, k in [(17, 129), (32, 64), (64, 192), (127, 257), (128, 193)]:
            for upper, trans in itertools.product([False, True], repeat=2):
                check(dtype, (7, 1), (1, 9), n, k, upper, trans, True, True)
                check(dtype, (1, 3), (2, 1), n, k, upper, trans, False, False)
                count += 2
        for n, k in [(1, 513), (37, 255), (64, 256), (128, 257)]:
            check(dtype, (), (61,), n, k, False, False, True, True)
            check(dtype, (61,), (), n, k, True, True, False, False)
            count += 2
        # Cover all leading group sizes with both diagonal modes and a
        # second RHS panel. Order 97 crosses the scratch-space cutoff.
        for n in (5, 6, 7, 93, 94, 95, 97):
            for unit in (False, True):
                check(dtype, (29,), (29,), n, 79, False, False, unit, True)
                count += 1
        for batches in (28, 29, 55, 56, 57):
            for copy in (False, True):
                check(dtype, (batches,), (batches,), 64, 128, False, False, False, copy)
                count += 1
        # Multi-panel rows, including cross-core panel boundaries and
        # the first batch that benefits from a double-width panel.
        for k in (256, 384, 512):
            limit = 56 // (k // 64)
            for upper, trans, unit in itertools.product([False, True], repeat=3):
                check(dtype, (limit,), (limit,), 64, k, upper, trans, unit, False)
                check(dtype, (limit + 1,), (1,), 64, k, upper, trans, unit, True)
                check(dtype, (), (131,), 64, k, upper, trans, unit, False)
                check(dtype, (7, 1), (3,), 64, k, upper, trans, unit, True)
                count += 4
            check(
                dtype,
                (2, 1, 2, 1, 2, 1),
                (1, 2, 1, 2, 1, 2),
                64,
                k,
                False,
                True,
                True,
                True,
            )
            count += 1
        # Padded last vectors on a multi-wave job, including one valid
        # lane, exact DMA block sizes and the switch to an odd panel count.
        for k in (65, 71, 72, 79, 80, 111, 127, 129, 193, 239, 255, 257, 351, 511):
            for upper, trans in itertools.product([False, True], repeat=2):
                check(dtype, (11, 1), (1, 19), 64, k, upper, trans, True, True)
                check(dtype, (113,), (1,), 64, k, upper, trans, False, False)
                count += 2
        # NCL, NCHW, NHWC, NCDHW and NDHWC with matching ranks.
        for rank, fmt in [(3, 47), (4, 0), (4, 1), (5, 30), (5, 27)]:
            batch = (2,) * (rank - 2)
            check(dtype, batch, batch, 64, 128, False, False, True, True, fmt)
            count += 1
        if dtype == torch.float32:
            for upper, trans, unit in itertools.product([False, True], repeat=3):
                check(dtype, (), (2,), 513, 3, upper, trans, unit, True)
                count += 1
        print(dtype, count, "passed")
