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


@register("excutor_aclnnSignBit")
class aclnnRsqrt(BaseApi):
    import torch

    def torch_signbit(slef, x: torch.Tensor) -> torch.Tensor:
        """
        - 对实数（float）：返回 1 当 x < 0（包括 -0.0），否则 0
        - 对有符号整数（int）：同上，基于符号判断
        - 对无符号整数（uint）：因恒大于等于 0，signbit 恒为 0
        - 对复数：分别返回实部和虚部的 signbit
        """
        # 判断是否为复数
        if x.is_complex():
            real_part = x.real  # ✅ 不加括号
            imag_part = x.imag  # ✅ 不加括号

            signbit_real = (torch.sign(real_part) < 0).to(torch.float32)
            signbit_imag = (torch.sign(imag_part) < 0).to(torch.float32)

            return signbit_real and signbit_imag

        # 判断是否为无符号整数类型
        if x.dtype in (torch.uint8, torch.uint16, torch.uint32, torch.uint64):
            # 无符号整数永远 ≥ 0，所以 signbit = 0
            return torch.zeros_like(x)
        else:
            sign = torch.sign(x)
            return sign < 0

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input = input_data.kwargs["self"]
        output = self.torch_signbit(input)
        return output

    def get_format(self, input_data: InputDataset, index=None, name=None):
        """
        :param input_data: 参数列表
        :param index: 参数位置
        :param name: 参数名字
        :return:
        format at this index or name
        """
        from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat

        if self.task_result.case_config.id == 9200:
            return AclFormat.ACL_FORMAT_FRACTAL_NZ
        else:
            return AclFormat.ACL_FORMAT_ND
