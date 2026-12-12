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

from atk.common.log import Logger
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.function_api import FunctionApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat

logging = Logger().get_logger()

try:
    import torch_npu  # noqa: F401
except Exception:
    logging.warning("import torch_npu failed!!!")


@register("segsum")
class SegsumApi(FunctionApi):
    def get_format(self, input_data: InputDataset, index=None, name=None):
        return AclFormat.ACL_FORMAT_ND

    def init_by_input_data(self, input_data: InputDataset):
        input_data.kwargs.pop("format", None)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        def calc_seg_cumulative_exp(src_tensor):
            seq_len = src_tensor.size(-1)
            expanded = torch.unsqueeze(src_tensor, -1)
            expanded = expanded.expand(*expanded.shape[:-1], seq_len)
            strict_lower = torch.tril(
                torch.ones(seq_len, seq_len, device=expanded.device, dtype=bool),
                diagonal=-1,
            )
            expanded = expanded.masked_fill(~strict_lower, 0)
            cumulative = torch.cumsum(expanded, dim=-2)
            lower_incl = torch.tril(
                torch.ones(seq_len, seq_len, device=expanded.device, dtype=bool),
                diagonal=0,
            )
            cumulative = cumulative.masked_fill(~lower_incl, -torch.inf)
            return torch.exp(cumulative)

        origin_dtype = input_data.kwargs["input"].dtype
        input = input_data.kwargs["input"]
        if input.dtype in (torch.float16, torch.bfloat16):
            # 累加宽度跟内核: fp16/bf16 抬到 fp32 计算, 结束后窄回原 dtype(与 golden 一致, 不分设备)
            output = calc_seg_cumulative_exp(input.to(torch.float32)).to(origin_dtype)
        else:
            output = calc_seg_cumulative_exp(input)
        return output
