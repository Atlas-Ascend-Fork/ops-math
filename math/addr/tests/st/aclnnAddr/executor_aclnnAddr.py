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
import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


@register("execute_aclnnAddr")
class AddrApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x_self = input_data.kwargs["self"]
        # if 2147483649 in x_self.shape:
        #     return torch.tensor([0])
        x_vec1 = input_data.kwargs["vec1"]
        x_vec2 = input_data.kwargs["vec2"]
        beta = input_data.kwargs["betaOptional"]
        alpha = input_data.kwargs["alphaOptional"]

        dtype_priority = {
            torch.float64: 8,
            torch.float32: 7,
            torch.bfloat16: 6,
            torch.float16: 5,
            torch.int64: 4,
            torch.int32: 3,
            torch.int16: 2,
            torch.int8: 1,
            torch.uint8: 0,
            torch.bool: -1,
        }
        dtypes = [x_self.dtype, x_vec1.dtype, x_vec2.dtype]
        if torch.uint8 in dtypes and torch.int8 in dtypes:
            dtypes = [x_self.dtype, x_vec1.dtype, x_vec2.dtype, torch.int16]
        if torch.float16 in dtypes and torch.bfloat16 in dtypes:
            dtypes = [x_self.dtype, x_vec1.dtype, x_vec2.dtype, torch.float32]
        hightDtype = max(dtypes, key=lambda x: dtype_priority[x])

        _self = x_self.to(dtype=hightDtype)
        vec1 = x_vec1.to(dtype=hightDtype)
        vec2 = x_vec2.to(dtype=hightDtype)
        alphaTensor = torch.tensor(alpha, dtype=hightDtype)
        betaTensor = torch.tensor(beta, dtype=hightDtype)

        vec1 = torch.unsqueeze(vec1, 1)
        vec2 = torch.unsqueeze(vec2, 0)
        if hightDtype == torch.bool:
            c_result = torch.logical_or(
                torch.logical_and(torch.logical_and(vec1, vec2), alphaTensor),
                torch.logical_and(x_self, betaTensor),
            )
            c_result = c_result.to(torch.int8).to(torch.bool)
        else:
            c_result = torch.add(
                torch.mul(torch.mul(vec1, vec2), alphaTensor),
                torch.mul(_self, betaTensor),
            )
        return c_result


@register("pyaclnn_addr")
class AclnnAddrApi(AclnnBaseApi):
    def get_format(self, input_data: InputDataset, index=None, name=None):
        """
        :param input_data: 参数列表
        :param index: 参数位置
        :param name: 参数名字
        :return:
        format at this index or name
        """
        if input_data.kwargs.get("format"):
            if input_data.kwargs["format"] == "NCHW":
                return AclFormat.ACL_FORMAT_NCHW
            if input_data.kwargs["format"] == "NCL":
                return AclFormat.ACL_FORMAT_NCL

        return AclFormat.ACL_FORMAT_ND

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnAddrGetWorkspaceSize(const aclTensor *self, const aclTensor *vec1, const aclTensor *vec2, const aclScalar *betaOptional, const aclScalar *alphaOptional, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)"


@register("execute_aclnnAddr_abnormal")
class AddrApiAbnormal(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        _self = input_data.kwargs["self"]
        return _self
