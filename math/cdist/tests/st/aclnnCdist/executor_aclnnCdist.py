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
import math
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
import numpy as np
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr, AclFormat


@register("function_aclnnCdist")
class aclnnCdistExecutor(BaseApi):
    def tensor_pow(self, tensor, power):
        """
        模拟 TBE 的 tensor_pow 函数（通过 log + exp 实现幂运算）
        注意：输入 tensor 必须为正数（因为 log 定义域要求），原 TBE 代码中 diff 已取绝对值，因此满足条件

        Args:
            tensor (torch.Tensor): 输入张量（需为正数）
            power (float): 幂次

        Returns:
            torch.Tensor: 计算结果 tensor^power
        """
        # 模拟 TBE 的 vlog（逐元素对数）和 vmuls（逐元素乘）、vexp（逐元素指数）
        log_value = torch.log(tensor)

        mul_value = torch.mul(log_value, power)

        ret = torch.exp(mul_value)
        return ret

    def cdist_p_norm(self, x1, x2, p, axis=-1):
        """
        模拟原 TBE 代码的 p-范数距离计算逻辑

        Args:
            x1 (torch.Tensor): 输入张量1
            x2 (torch.Tensor): 输入张量2（形状需与x1广播兼容）
            p (float): 范数阶数（p>0，且不能为0）
            axis (int): 求和的轴（对应原代码 axis["value"]）

        Returns:
            torch.Tensor: p-范数距离计算结果
        """
        dtype = x1.dtype
        x1 = x1.to(torch.float32)
        x2 = x2.to(torch.float32)
        if math.isinf(p) or p == float("inf"):
            p = -1.0

        x1 = torch.unsqueeze(x1, -2)
        x2 = torch.unsqueeze(x2, -3)
        if math.isclose(p, 0.0):
            # p=0: 统计 x1 == x2 的维度数
            elements = torch.where(
                x1 == x1,
                torch.tensor(0.0, dtype=x1.dtype),
                torch.tensor(1.0, dtype=x1.dtype),
            )
            res = torch.sum(elements, dim=-1)
        else:
            diff = x1 - x2
            diff_abs = torch.abs(diff)
            if math.isclose(p, -1):  # TBE 中 p=-1 表示无穷范数
                res = torch.max(diff_abs, dim=-1)[0]
            elif math.isclose(p, 1):
                res = torch.sum(diff_abs, dim=-1)
            elif math.isclose(p, 2):
                pow_x = diff_abs * diff_abs
                sum_pow = torch.sum(pow_x, dim=-1)
                res = torch.sqrt(sum_pow)
            else:
                p_r = 1.0 / p
                elements = self.tensor_pow(diff_abs, p)
                summation = torch.sum(elements, dim=axis, keepdim=False)
                res = self.tensor_pow(summation, p_r)

        return res.to(dtype)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x1 = input_data.kwargs["x1"]
        x2 = input_data.kwargs["x2"]
        p_value = input_data.kwargs["pValue"]
        comput_mode = input_data.kwargs["computeMode"]
        compute_mode_dict = {
            2: "use_mm_for_euclid_dist",
            1: "use_mm_for_euclid_dist_if_necessary",
            0: "donot_use_mm_for_euclid_dist",
        }
        # 特殊值测试，最后一维为0时走torch.cdist标杆，其余场景走手写标杆
        if x1.size(-1) == 0:
            output = torch.cdist(
                x1, x2, p=p_value, compute_mode=compute_mode_dict[comput_mode]
            )
        else:
            if p_value == float("inf"):
                p_value = -1
            output = self.cdist_p_norm(x1, x2, p_value)
        return output


@register("pyaclnn_aclnnCdist")
class pyaclnnCdist(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        """参数处理流同步报错问题"""
        torch.npu.synchronize()
        return super().init_by_input_data(input_data)

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnCdistGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2, float p, int64_t compute_mode, aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)"


@register("function_aclnnCdist_abnormal")
class aclnnCdistExecutorAbnormal(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x1 = input_data.kwargs["x1"]
        x2 = input_data.kwargs["x2"]
        p_value = input_data.kwargs["pValue"]
        comput_mode = input_data.kwargs["computeMode"]
        compute_mode_dict = {
            2: "use_mm_for_euclid_dist",
            1: "use_mm_for_euclid_dist_if_necessary",
            0: "donot_use_mm_for_euclid_dist",
        }

        # 异常值测试规避：不支持的数据类型
        if input_data.kwargs["x1"].dtype not in [torch.float16, torch.float32]:
            x1 = x1.to(torch.float16)
            x2 = x2.to(torch.float16)
        if input_data.kwargs["x2"].dtype not in [torch.float16, torch.float32]:
            x1 = x1.to(torch.float16)
            x2 = x2.to(torch.float16)

        # 异常值测试规避：不支持的维度
        if len(input_data.kwargs["x1"].shape) not in range(2, 9):
            x1 = x2
        if len(input_data.kwargs["x2"].shape) not in range(2, 9):
            x2 = x1

        # 异常值规避测试：p值为负数或nan
        if p_value < 0 or np.isnan(p_value):
            p_value = 1

        # 异常值测试规避：x1和x2的尾轴不一致
        if (
            list(input_data.kwargs["x1"].shape)[-1]
            != list(input_data.kwargs["x2"].shape)[-1]
        ):
            x2 = x1

        output = None
        if self.device == "npu":
            output = torch.cdist(
                x1, x2, p=p_value, compute_mode=compute_mode_dict[comput_mode]
            )
        else:
            if x1.dtype == torch.float16 or x2.dtype == torch.float16:
                output = torch.cdist(
                    x1.to(torch.float32),
                    x2.to(torch.float32),
                    p=p_value,
                    compute_mode=compute_mode_dict[comput_mode],
                ).to(torch.float16)
            else:
                output = torch.cdist(
                    x1, x2, p=p_value, compute_mode=compute_mode_dict[comput_mode]
                )
        return output


@register("pyaclnn_aclnnCdist_abnormal")
class pyaclnnCdistAbnormal(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        input_args, output_packages = super().init_by_input_data(input_data)
        case_id = self.task_result.case_config.id
        # 输入x1是空指针，161001
        if case_id == 0:
            input_args[0] = TensorPtr()
        # 输入x2是空指针，161001
        elif case_id == 1:
            input_args[1] = TensorPtr()
        # 输出out是空指针，161001
        elif case_id == 2:
            input_args[-1] = TensorPtr()
        # x1和x2数据类型不一致，161002
        elif case_id == 5:
            x1_tensor_new = input_data.kwargs["x1"].to(torch.float32)
            x2_tensor_new = input_data.kwargs["x2"].to(torch.float16)
            input_args[0] = self.backend.torch_tensor_to_acl(
                x1_tensor_new, AclFormat.ACL_FORMAT_ND
            )
            input_args[1] = self.backend.torch_tensor_to_acl(
                x2_tensor_new, AclFormat.ACL_FORMAT_ND
            )
        # out数据类型不支持
        elif case_id == 14:
            out_tensor = torch.randint(
                low=0, high=10, size=input_data.kwargs["x1"].shape, dtype=torch.int32
            )
            input_args[-1] = self.backend.torch_tensor_to_acl(
                out_tensor, AclFormat.ACL_FORMAT_ND
            )
        # out的维度不支持
        elif case_id == 15:
            out_tensor = torch.randint(
                low=0, high=10, size=[1], dtype=input_data.kwargs["x1"].dtype
            )
            input_args[-1] = self.backend.torch_tensor_to_acl(
                out_tensor, AclFormat.ACL_FORMAT_ND
            )
        elif case_id == 16:
            out_tensor = torch.randint(
                low=0,
                high=10,
                size=[1, 2, 3, 4, 5, 6, 7, 8, 9],
                dtype=input_data.kwargs["x1"].dtype,
            )
            input_args[-1] = self.backend.torch_tensor_to_acl(
                out_tensor, AclFormat.ACL_FORMAT_ND
            )
        # out和x数据类型不一致
        elif case_id == 17:
            x1_tensor_new = input_data.kwargs["x1"].to(torch.float32)
            x2_tensor_new = input_data.kwargs["x2"].to(torch.float32)
            input_args[0] = self.backend.torch_tensor_to_acl(
                x1_tensor_new, AclFormat.ACL_FORMAT_ND
            )
            input_args[1] = self.backend.torch_tensor_to_acl(
                x2_tensor_new, AclFormat.ACL_FORMAT_ND
            )
            out_tensor = torch.randint(
                low=0, high=10, size=input_data.kwargs["x1"].shape, dtype=torch.float16
            )
            input_args[-1] = self.backend.torch_tensor_to_acl(
                out_tensor, AclFormat.ACL_FORMAT_ND
            )
        return input_args, output_packages

    # 异常值不支持的format测试
    def get_format(self, input_data: InputDataset, index=None, name=None):
        if self.task_result.case_config.id == 3:
            return AclFormat.ACL_FORMAT_FRACTAL_Z
        return AclFormat.ACL_FORMAT_ND
