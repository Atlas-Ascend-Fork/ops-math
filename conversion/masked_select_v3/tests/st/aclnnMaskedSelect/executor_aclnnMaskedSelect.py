#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import copy
import ctypes
import math
from functools import lru_cache

import torch

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult

from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset


@register("ascend_method_torch_masked_select")
class FunctionMaskedSelectApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(FunctionMaskedSelectApi, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.change_flag = None

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x_self = input_data.kwargs["self"]
        mask = input_data.kwargs["mask"]
        output = torch.masked_select(x_self, mask)

        return output


@lru_cache(maxsize=1)
def _shape_api():
    """Bind the CANN shape query once per ATK worker on Linux."""
    from atk.tasks.backends.lib_interface.acl_wrapper import nnopbase

    try:
        get_shape = nnopbase.aclGetViewShape
    except AttributeError:
        get_shape = nnopbase.bind_function(
            "aclGetViewShape",
            [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)),
                ctypes.POINTER(ctypes.c_uint64),
            ],
            ctypes.c_int,
        )
    delete_array = ctypes.CDLL("libstdc++.so.6")._ZdaPv
    delete_array.argtypes = [ctypes.c_void_p]
    delete_array.restype = None
    return get_shape, delete_array


def _view_shape(package, capacity):
    get_shape, delete_array = _shape_api()
    dims = ctypes.POINTER(ctypes.c_int64)()
    rank = ctypes.c_uint64()
    try:
        status = get_shape(package.tensor, ctypes.byref(dims), ctypes.byref(rank))
        if getattr(status, "value", status) != 0:
            raise RuntimeError(f"aclGetViewShape failed with status {status}")
        if rank.value != 1 or not dims:
            raise RuntimeError(
                f"Invalid MaskedSelect output descriptor, rank={rank.value}"
            )
        valid_len = int(dims[0])
        if not 0 <= valid_len <= capacity:
            raise RuntimeError(
                f"Invalid MaskedSelect output length {valid_len}, capacity={capacity}"
            )
        return valid_len
    finally:
        if dims:
            delete_array(dims)


@register("aclnn_masked_select_dynamic_output")
class MaskedSelectAclnnApi(AclnnBaseApi):
    """Adapt ACLNN capacity output to ATK's logical-output model."""

    def __init__(self, task_result: TaskResult, backend):
        super().__init__(task_result, backend)
        self._logical_output_info = copy.deepcopy(task_result.output_info_list)
        self._capacity = 0

    def init_by_input_data(self, input_data: InputDataset):
        x_self = input_data.kwargs["self"]
        mask = input_data.kwargs["mask"]
        broadcast_shape = torch.broadcast_shapes(x_self.shape, mask.shape)
        self._capacity = math.prod(broadcast_shape)

        output_info = copy.deepcopy(self._logical_output_info)
        if len(output_info) != 1:
            raise ValueError("MaskedSelect expects exactly one output")
        output_info[0].shape = [self._capacity]
        self.task_result.output_info_list = output_info
        return super().init_by_input_data(input_data)

    def after_call(self, output_packages):
        if len(output_packages) != 1:
            raise AssertionError("MaskedSelect expects exactly one output package")
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.synchronize()

        valid_len = _view_shape(output_packages[0], self._capacity)
        try:
            output = super().after_call(output_packages)
        finally:
            self.task_result.output_info_list = copy.deepcopy(self._logical_output_info)
        return [output[0][:valid_len]]
