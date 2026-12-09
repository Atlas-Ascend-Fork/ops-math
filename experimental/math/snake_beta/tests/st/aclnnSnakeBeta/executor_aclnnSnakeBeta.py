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
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


@register("execute_aclnn_snake_beta")
class SnakeBetaApi(BaseApi):
    """SnakeBeta golden：y = x + inv_beta[c] * sin(alpha[c] * x)^2。

    fp16 输入上转 fp32 计算，输出单次舍入到 fp16（理想单次舍入参考）。
    cpu 后端返回 golden；NPU 后端由框架按 aclnn_name=SnakeBeta 自动调用 aclnn 接口，
    此处必须返回 None，否则会在 NPU 侧把 golden 当成算子结果造成假通过。
    """

    def __init__(self, task_result: TaskResult):
        super(SnakeBetaApi, self).__init__(task_result)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.device == "cpu":
            x = input_data.kwargs["x"]
            alpha = input_data.kwargs["alpha"]
            inv_beta = input_data.kwargs["inv_beta"]
            xf = x.float()
            y = xf + inv_beta.float().view(1, -1, 1) * torch.sin(
                alpha.float().view(1, -1, 1) * xf
            ).pow(2)
            return y.to(x.dtype)
        return None
