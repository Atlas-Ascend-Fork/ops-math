#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import ctypes as C

import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import (
    AclDataType,
    AclFormat,
    AclTensor,
    nnopbase,
)

ORDER_NONE = 0
ORDER_VALUE = 1
OUTPUT_VALUES = 0
OUTPUT_INDICES = 1
OUTPUT_BOTH = 2
INDICES_TORCH_DTYPE = {3: torch.int32, 9: torch.int64}


def _bits_view(t):
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    return t.contiguous().view(torch.int16)


def _to_rows(t, dim, k, rows):
    t = t.detach().transpose(dim, -1)
    if t.numel() == 0:
        return t.reshape(rows, k)
    return t.reshape(-1, k)


def _from_rows(t, dim, out_shape):
    dims = [s for i, s in enumerate(out_shape) if i != dim]
    v = torch.movedim(t.reshape(dims + [out_shape[dim]]), -1, dim)
    out = torch.empty(v.shape, dtype=t.dtype)
    out.copy_(v)
    return out


def _canonical_valid(vals, idx, valid, largest):
    vals = vals.clone()
    idx = idx.clone()
    for vr in valid.sum(dim=1).unique().tolist():
        if vr <= 1:
            continue
        ridx = (valid.sum(dim=1) == vr).nonzero().squeeze(1)
        s, si = torch.sort(vals[ridx, :vr], dim=-1, descending=largest)
        vals[ridx, :vr] = s
        idx[ridx, :vr] = torch.gather(idx[ridx, :vr], -1, si)
    return vals, idx


def select_topk_ref(x, k, dim, largest, offset, value_fill, index_fill):
    n = x.shape[dim]
    y = x.detach().transpose(dim, -1).reshape(-1, n)
    rows = y.shape[0]
    vals = torch.full((rows, k), float(value_fill), dtype=x.dtype)
    idx = torch.full((rows, k), int(index_fill), dtype=torch.int64)
    valid = torch.zeros(rows, k, dtype=torch.bool)
    kk = min(k, n)
    if kk > 0:
        tv, ti = torch.topk(y, kk, dim=-1, largest=largest, sorted=True)
        vals[:, :kk] = tv
        idx[:, :kk] = ti + offset
        valid[:, :kk] = True
    vals, idx = _canonical_valid(vals, idx, valid, largest)
    return vals, idx, valid


def _sorted_valid(vals, valid, largest):
    vals = vals.clone()
    counts = valid.sum(dim=1)
    for vr in counts.unique().tolist():
        if vr <= 1:
            continue
        ridx = (counts == vr).nonzero().squeeze(1)
        seg, _ = torch.sort(vals[ridx, :vr], dim=-1, descending=largest)
        vals[ridx, :vr] = seg
    return vals


def _dup_index(idx_rows, valid):
    counts = valid.sum(dim=1)
    for vr in counts.unique().tolist():
        if vr <= 1:
            continue
        ridx = (counts == vr).nonzero().squeeze(1)
        seg, _ = torch.sort(idx_rows[ridx, :vr], dim=-1)
        if not bool(torch.all(seg[:, 1:] != seg[:, :-1])):
            return True
    return False


def _value_sorted(values, valid, largest):
    for vr in valid.sum(dim=1).unique().tolist():
        if vr <= 1:
            continue
        ridx = (valid.sum(dim=1) == vr).nonzero().squeeze(1)
        d = torch.diff(values[ridx, :vr], dim=-1)
        if largest and not bool(torch.all(d <= 0)):
            return False
        if not largest and not bool(torch.all(d >= 0)):
            return False
    return True


@register("function_aclnnSelectTopK")
class SelectTopKReference(BaseApi):
    def __call__(self, input_data, with_output=False):
        p = dict(input_data.kwargs)
        x = p["self"]
        dim = int(p["dim"]) % x.ndim
        k = int(p["k"])
        largest = bool(p["largest"])
        offset = int(p.get("indicesOffset", 0))
        omode = int(p.get("outputMode", OUTPUT_BOTH))
        itype = int(p.get("indicesType", 9))
        value_fill = float(p.get("valueFill", 0.0))
        index_fill = int(p.get("indexFill", -1))

        vals, _, _ = select_topk_ref(x, k, dim, largest, offset, value_fill, index_fill)
        out_shape = list(x.shape)
        out_shape[dim] = k
        vals = _from_rows(vals, dim, out_shape)
        idx = torch.zeros(out_shape, dtype=INDICES_TORCH_DTYPE.get(itype, torch.int64))

        if omode == OUTPUT_VALUES:
            return (vals,)
        if omode == OUTPUT_INDICES:
            return (idx,)
        return vals, idx


@register("pyaclnn_aclnnSelectTopK")
class SelectTopKExecutor(AclnnBaseApi):
    aclnn_symbol = "aclnnSelectTopK"

    def init_by_input_data(self, input_data):
        p = input_data.kwargs
        self.cpu_input = p["self"].detach().cpu()
        self.dim = int(p["dim"]) % self.cpu_input.ndim
        self.k = int(p["k"])
        self.largest = bool(p["largest"])
        self.omode = int(p["outputMode"])
        self.order = int(p["order"])
        self.offset = int(p["indicesOffset"])
        self.itype = int(p["indicesType"])
        self.index_fill = int(p["indexFill"])
        self.value_fill = float(p["valueFill"])

        ordered = input_data.model_copy(
            update={
                "args": [],
                "kwargs": {name: p[name] for name in ("self", "k", "dim", "largest")},
            }
        )
        args, packages = super().init_by_input_data(ordered)
        pos = 4
        args[pos:pos] = [
            C.c_int(self.itype),
            C.c_int64(self.order),
            C.c_int64(self.offset),
            C.c_int64(self.omode),
        ]
        pos += 4
        self._keepalive = []
        args[pos:pos] = [
            C.POINTER(AclTensor)(),
            C.POINTER(AclTensor)(),
        ]
        pos += 2
        scalar = nnopbase.create_acl_scalar(self.value_fill, AclDataType.ACL_FLOAT)
        self._keepalive.append(scalar)
        args[pos:pos] = [scalar, C.c_int64(self.index_fill)]
        pos += 2
        if len(packages) == 1:
            if self.omode == OUTPUT_VALUES:
                args.append(C.POINTER(AclTensor)())
            elif self.omode == OUTPUT_INDICES:
                args.insert(pos, C.POINTER(AclTensor)())
        return args, packages

    @classmethod
    def get_cpp_func_signature_type(cls):
        return (
            "aclnnStatus aclnnSelectTopKGetWorkspaceSize(const aclTensor *self, int64_t k, int64_t dim, "
            "bool largest, int indicesType, int64_t order, int64_t indicesOffset, int64_t outputMode, "
            "const aclTensor *begin, const aclTensor *end, const aclScalar *valueFill, int64_t indexFill, "
            "aclTensor *values, aclTensor *indices, uint64_t *workspaceSize, aclOpExecutor **executor)"
        )

    def get_format(self, input_data, index=None, name=None):
        return AclFormat.ACL_FORMAT_ND

    def after_call(self, output_packages):
        outputs = super().after_call(output_packages)
        if self.omode == OUTPUT_VALUES:
            values, indices = outputs[0], None
        elif self.omode == OUTPUT_INDICES:
            values, indices = None, outputs[0]
        else:
            values, indices = outputs[0], outputs[1]

        x = self.cpu_input
        n = x.shape[self.dim]
        rows = 1
        for i, s in enumerate(x.shape):
            if i != self.dim:
                rows *= s
        vals, _, valid = select_topk_ref(
            x,
            self.k,
            self.dim,
            self.largest,
            self.offset,
            self.value_fill,
            self.index_fill,
        )

        if indices is not None:
            idx = indices.detach().cpu()
            expect_dtype = INDICES_TORCH_DTYPE.get(self.itype, torch.int64)
            assert idx.dtype == expect_dtype, "indices dtype %s != %s" % (
                idx.dtype,
                expect_dtype,
            )
            idx64 = _to_rows(idx.to(torch.int64), self.dim, self.k, rows)
            fill_pos = ~valid
            if fill_pos.numel():
                assert bool(torch.all(idx64[fill_pos] == self.index_fill)), (
                    "fill index mismatch"
                )
            if valid.numel() and bool(valid.any()):
                orig = idx64[valid] - self.offset
                assert bool(torch.all((orig >= 0) & (orig < n))), (
                    "index out of axis range"
                )
                assert not _dup_index(idx64, valid), "duplicate index in topk result"
                xf = x.transpose(self.dim, -1).reshape(-1, n)
                gidx = (idx64 - self.offset).masked_fill(~valid, 0).clamp(0, n - 1)
                gathered = torch.gather(xf, -1, gidx)
                if values is not None:
                    vrows = _to_rows(
                        _bits_view(values.detach().cpu()), self.dim, self.k, rows
                    )
                    assert torch.equal(vrows[valid], _bits_view(gathered)[valid]), (
                        "value/index pairing mismatch"
                    )
                else:
                    if self.order == ORDER_NONE:
                        gathered = _sorted_valid(gathered, valid, self.largest)
                    assert torch.equal(
                        _bits_view(gathered)[valid], _bits_view(vals)[valid]
                    ), "index selection mismatch vs reference"

        if values is not None:
            vrows = _to_rows(values.detach().cpu(), self.dim, self.k, rows)
            if self.order == ORDER_NONE:
                vrows, _ = _canonical_valid(
                    vrows,
                    torch.zeros_like(vrows, dtype=torch.int64),
                    valid,
                    self.largest,
                )
            assert torch.equal(_bits_view(vrows), _bits_view(vals)), (
                "selection mismatch vs reference"
            )
            if self.order == ORDER_VALUE:
                assert _value_sorted(vrows, valid, self.largest), (
                    "ORDER_VALUE result not sorted"
                )

        out_shape = list(x.shape)
        out_shape[self.dim] = self.k
        cmp_vals = _from_rows(vals, self.dim, out_shape)
        cmp_idx = torch.zeros(
            out_shape, dtype=INDICES_TORCH_DTYPE.get(self.itype, torch.int64)
        )
        if self.omode == OUTPUT_VALUES:
            return (cmp_vals,)
        if self.omode == OUTPUT_INDICES:
            return (cmp_idx,)
        return cmp_vals, cmp_idx
