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

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


@register("executor_aclnnGcd")
class aclnnGcdExecutor(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        return super().init_by_input_data(input_data)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # 获取两个输入张量
        x1 = input_data.kwargs["self"]
        x2 = input_data.kwargs["other"]

        # 确保输入是整数类型（gcd 只对整数有意义）
        if x1.dtype not in (torch.int16, torch.int32, torch.int64):
            x1 = x1.to(x2.dtype)
        if (
            self.task_result.case_config.expected_error_msg == "161002"
            and x1.dtype not in (torch.int16, torch.int32, torch.int64)
        ):
            x1 = x1.to(torch.int64)
            x2 = x2.to(torch.int64)

        # 执行 gcd 操作（逐元素最大公约数）
        result = torch.gcd(x1, x2)

        return result

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnGcdGetWorkspaceSize(const aclTensor *input1, const aclTensor *input2, aclTensor *output, uint64_t *workspaceSize, aclOpExecutor **executor)"
