#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import logging

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi


def prepare_groups(args):
    # ATK uses a zero-length placeholder for an omitted optional tensor.
    index = args["groupIdxOptional"]
    if index is None or index.numel() == 0:
        args["groupIdxOptional"] = None
        return

    rows = args["gradY"].shape[0]
    groups = index.numel()
    # Integer boundaries also produce empty groups when rows < groups.
    ends = torch.arange(1, groups + 1, dtype=torch.int64) * rows // groups
    if args["groupIdxType"] == 1:
        ends = torch.diff(ends, prepend=ends.new_zeros(1))
    args["groupIdxOptional"] = ends.to(index)


def grouped_sum(args, dtype):
    grad = args["gradY"].to(device="cpu", dtype=dtype)
    index = args["groupIdxOptional"]
    if index is None:
        return grad.sum(dim=1)

    sizes = index.cpu().long()
    if args["groupIdxType"] == 0:
        sizes = torch.diff(sizes, prepend=sizes.new_zeros(1))
    return torch.stack([group.sum(dim=0) for group in grad.split(sizes.tolist())])


def errors(value, golden):
    delta = (value.to(golden.dtype) - golden).abs()
    relative = delta / (golden.abs() + 1e-7)
    return torch.stack((relative.max(), relative.mean(), delta.square().mean().sqrt()))


def check_l1(actual, golden, benchmark, case_id):
    if actual.shape != golden.shape or actual.dtype != benchmark.dtype:
        raise AssertionError(f"Unexpected output {actual.shape}, {actual.dtype}")
    if not all(torch.isfinite(x).all() for x in (actual, golden, benchmark)):
        raise AssertionError("Non-finite output in L1 comparison")
    npu = errors(actual, golden)
    cpu = errors(benchmark, golden)
    # An exact CPU benchmark permits only an exact device result.
    ratio = torch.where((npu == 0) & (cpu == 0), 1.0, npu / cpu)
    if not torch.all(ratio <= ratio.new_tensor([5, 1.5, 1.5])):
        raise AssertionError(f"L1 MARE/MERE/RMSE ratios: {ratio.tolist()}")
    logging.info("ATK_PRECISION id=%s L1 ratios=%s", case_id, ratio.tolist())


@register("function_grouped_bias_add_grad_v2")
class GroupedBiasAddGradV2Reference(BaseApi):
    def __call__(self, input_data: InputDataset, with_output=False):
        args = input_data.kwargs
        prepare_groups(args)
        return grouped_sum(args, torch.float64).to(args["gradY"].dtype)


@register("aclnn_grouped_bias_add_grad_v2")
class GroupedBiasAddGradV2Aclnn(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        args = input_data.kwargs
        prepare_groups(args)
        # Compute both CPU references from the actual ACLNN inputs.
        cpu_args = {k: v.cpu() if torch.is_tensor(v) else v for k, v in args.items()}
        self.golden = grouped_sum(cpu_args, torch.float64)
        self.benchmark = grouped_sum(cpu_args, torch.float32).to(args["gradY"].dtype)
        inputs, outputs = super().init_by_input_data(input_data)
        if args["groupIdxOptional"] is None:
            # ATK caches ctypes signatures. Keep a typed null aclTensor pointer.
            inputs[1] = type(inputs[0].tensor)()
        return inputs, outputs

    def after_call(self, output_packages):
        actual = output_packages[0].pytensor.cpu()
        check_l1(actual, self.golden, self.benchmark, self.task_result.case_config.id)
        return [actual]
