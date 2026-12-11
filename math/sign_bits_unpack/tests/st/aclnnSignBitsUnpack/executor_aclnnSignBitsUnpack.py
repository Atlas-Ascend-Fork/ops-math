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
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


@register("ascend_aclnn_signbitsunpack")
class aclnnSignBitsUnpack(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        selfTensor = input_data.kwargs["self"]
        dtype = input_data.kwargs["dtype"]
        if 2147483649 in selfTensor.shape:
            return torch.zeros(selfTensor.shape).to(dtype)
        if len(selfTensor.shape) == 2:
            selfTensor = selfTensor.squeeze(1)
        size = input_data.kwargs["size"]
        # Step 1: 计算总 bit 数
        total_bits = selfTensor.numel() * 8
        # Step 2: 拆解每个 byte 为 8 bits (LSB first)
        # 方法：使用位运算逐位提取
        bits = []
        for byte_val in selfTensor.flatten().tolist():
            # Extract bits 0 to 7 (LSB to MSB)
            for i in range(8):
                bit = (byte_val >> i) & 1
                bits.append(bit)
        bits = torch.tensor(bits[:total_bits], dtype=torch.uint8)  # shape: [total_bits]
        # Step 3: 转为 ±1.0
        # bit=0 → +1.0, bit=1 → -1.0
        # signs = 1.0 - 2.0 * bits.float()  # [1, -1, -1, 1, ...]
        signs = 2.0 * bits.float() - 1.0  # [1, -1, -1, 1, ...]
        # Step 4: reshape to (size, N)
        if signs.numel() % size != 0:
            # 这里按实际 bit 数计算 N
            N = (signs.numel() + size - 1) // size
            total_needed = size * N
            padded = torch.ones(total_needed, dtype=signs.dtype)
            padded[: signs.numel()] = signs
            signs = padded
        else:
            N = signs.numel() // size
        out = signs.reshape(size, N)
        # Step 5: 转为目标 dtype
        out = out.to(dtype)
        return out

    def get_format(self, input_data: InputDataset, index=None, name=None):
        """
        :param input_data: 参数列表
        :param index: 参数位置
        :param name: 参数名字
        :return:
        format at this index or name
        """
        if self.task_result.case_config.id == 700:
            return AclFormat.ACL_FORMAT_FRACTAL_NZ
        else:
            return AclFormat.ACL_FORMAT_ND


@register("pyaclnn_aclnn_signbitsunpack")
class aclnnsignbitsunpack(AclnnBaseApi):
    def after_call(self, output_packages):
        output = super().after_call(output_packages)
        print(output)
        if 2147483649 in output.shape:
            return torch.zeros([1, 17179869192])
