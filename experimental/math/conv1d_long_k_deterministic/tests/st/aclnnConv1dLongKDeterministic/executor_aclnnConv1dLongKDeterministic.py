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


def _reference(x, weight, pad):
    t, c_in = x.shape
    w_rows, c_out = weight.shape
    taps = w_rows // c_in
    # Extra (taps - 1) rows on the right so every tap window exists (see golden.py).
    xp = torch.nn.functional.pad(x.float(), (0, 0, pad, pad + taps - 1))
    acc = torch.zeros((t, c_out), dtype=torch.float32, device=x.device)
    for tap in range(taps):
        acc += xp[tap : tap + t] @ weight[tap * c_in : (tap + 1) * c_in].float()
    return acc


@register("execute_aclnn_conv1d_longk_deterministic")
class Conv1dLongKDeterministicApi(BaseApi):
    """Conv1dLongKDeterministic golden：fp16 输入上转 fp32，按 tap 递增序逐 tap GEMM 累加 -> fp32 累加器。
    cpu 后端返回 golden；NPU 后端由框架按 aclnn_name=Conv1dLongKDeterministic 自动调用 aclnn 接口。
    """

    def __init__(self, task_result: TaskResult):
        super(Conv1dLongKDeterministicApi, self).__init__(task_result)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.device == "cpu":
            x = input_data.kwargs["x"]
            w = input_data.kwargs["weight"]
            pad = input_data.kwargs.get("pad", 0)
            return _reference(x, w, pad)
        return None
