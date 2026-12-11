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


def generate_pd_by_eigenvalues(shape, min_eigenvalue=0.1):
    """ """
    torch.manual_seed(1234)
    n = shape[-1]
    batch_shape = shape[:-2]
    random_matrix = torch.randn(*batch_shape, n, n)
    Q, _ = torch.linalg.qr(random_matrix)  #
    eigenvalues = torch.rand(*batch_shape, n) + min_eigenvalue
    A = torch.matmul(Q, eigenvalues.unsqueeze(-1) * Q.transpose(-2, -1))
    return A


@register("execute_aclnn_linalg_cholesky")
class FunctionApi(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        shape = input_data.kwargs["self"].shape
        dtype = input_data.kwargs["self"].dtype
        A = generate_pd_by_eigenvalues(shape, min_eigenvalue=0.1)
        if 2147483649 in input_data.kwargs["self"].shape:
            return
        if dtype == torch.bfloat16:
            input_data.kwargs["self"] = A.to(torch.bfloat16)
        else:
            input_data.kwargs["self"] = A

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if 2147483649 in input_data.kwargs["self"].shape:
            return torch.zeros(input_data.kwargs["self"].shape).to(
                input_data.kwargs["self"].dtype
            ), torch.zeros(input_data.kwargs["self"].shape).to(
                input_data.kwargs["self"].dtype
            )
        if self.device == "npu":
            device = f"{self.device}:{self.device_id}"
        else:
            device = "cpu"

        x_self = input_data.kwargs["self"].to(device)
        x_upper = input_data.kwargs["upper"]
        if x_self.dtype == torch.bfloat16:
            out = torch.linalg.cholesky(x_self.to(torch.float32), upper=x_upper).to(
                torch.bfloat16
            )
        else:
            out = torch.linalg.cholesky(x_self, upper=x_upper)
        return out
