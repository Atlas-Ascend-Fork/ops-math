#!/usr/bin/env python3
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
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


@register("function_aclnn_reduce_log_sum")
class AclnnReduceLogSum(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # if self.device == "cpu":
        # 类型映射表
        # type_map = {
        #     0: torch.float32,
        #     1: torch.float16,
        #     2: torch.int8,
        #     3: torch.int32,
        #     4: torch.uint8,
        #     6: torch.int16,
        #     9: torch.int64,
        #     11: torch.float64,
        #     12: torch.bool,
        #     16: torch.complex64,
        #     17: torch.complex128,
        #     27: torch.bfloat16
        # }

        # 从JSON配置获取参数
        data = input_data.kwargs["data"]
        axes = input_data.kwargs["axes"]
        keepdims = input_data.kwargs["keepdims"]
        noop_with_empty_axes = input_data.kwargs["noopWithEmptyAxes"]

        # 空轴不做任何操作（匹配ONNX标准行为）
        if len(axes) == 0 and noop_with_empty_axes:
            return data.clone()

        data_dtype = data.dtype

        # 标准 ReduceLogSum = log(sum(x))
        sum_result = torch.sum(data, dim=axes, keepdim=keepdims)

        output = torch.log(sum_result).to(data_dtype)
        return output

    def get_format(self, input_data: InputDataset, index=None, name=None):
        """
        :param input_data: 参数列表
        :param index: 参数位置
        :param name: 参数名字
        :return:
        format at this index or name
        """
        if self.task_result.case_config.id == 1400:
            return AclFormat.ACL_FORMAT_FRACTAL_NZ
        else:
            return AclFormat.ACL_FORMAT_ND
