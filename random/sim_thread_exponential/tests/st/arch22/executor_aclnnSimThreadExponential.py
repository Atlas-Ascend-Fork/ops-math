#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch
import numpy as np

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.dataset.base_dataset import OpsDataset

PHILOX_W32_0 = np.uint32(2654435769)  # 0x9E3779B9
PHILOX_W32_1 = np.uint32(3144134277)  # 0xBB67AE85
PHILOX_M4x32_0 = np.uint64(3528531795)  # 0xD2511F53
PHILOX_M4x32_1 = np.uint64(3449720151)  # 0xCD9E8D57
CURAND_2POW32_INV = np.array(2.3283064e-10, dtype=np.float32)


def rand_Philox4x32_10_npu_numpy(ctr, key):
    block_size = ctr.shape[1]
    key0 = np.full(block_size, key[0], dtype=np.uint32)
    key1 = np.full(block_size, key[1], dtype=np.uint32)

    tensor0 = np.full(block_size, PHILOX_M4x32_0, dtype=np.uint64)
    product0 = tensor0 * (ctr[0, :].astype(np.uint64))  # [block_size,]
    hi0 = (product0 >> 32).astype(np.uint32)  # [block_size,]
    lo0 = product0.astype(np.uint32)  # [block_size,]

    tensor1 = np.full(block_size, PHILOX_M4x32_1, dtype=np.uint64)
    product1 = tensor1 * (ctr[2, :].astype(np.uint64))  # [block_size,]
    hi1 = (product1 >> 32).astype(np.uint32)  # [block_size,]
    lo1 = product1.astype(np.uint32)  # [block_size,]

    # 原地更新
    ctr[0, :] = hi1 ^ ctr[1, :] ^ key0
    ctr[1, :] = lo1
    ctr[2, :] = hi0 ^ ctr[3, :] ^ key1
    ctr[3, :] = lo0
    return ctr


def uniform_func_npu_numpy(rand, start, end):
    range = end - start
    value = rand * range + start  # [unroll_factor, block_size]
    value[value == end] = start
    return value


def uniform_func(rand, start, end):
    range = end - start
    value = rand * range + start
    return start if value == end else value


# 亲和npu的写法
def random_func_npu_numpy(
    unroll_factor, block_num, block_size, seed, offset, numel, rounded_size, step
):
    aa = int((rounded_size + step - 1) / step)
    ori_tensor = []
    for i in range(aa):
        ori_tensor.append([])
    # print(ori_tensor)
    key = [np.uint32(seed), np.uint32(seed >> 32)]  # x y
    # host处理STATE和offset, 传STATE和offset_t
    STATE = 0
    STATE += offset & np.uint64(3)
    offset_t = np.uint64(offset) // np.uint64(4)
    if STATE > 3:
        offset_t += 1
        STATE -= 4

    for i in range(block_num):
        ctr_tensor = np.zeros((unroll_factor, block_size), dtype=np.uint32)
        x_tensor = np.zeros((unroll_factor, block_size), dtype=np.uint32)

        # 当i_tensor值域超int32_max, 不能直接用int32类型的Add Mul指令
        block_num_tensor = np.zeros(block_size).astype(np.uint32) + np.uint32(
            i
        )  # [block_size,]
        arange_tensor = np.arange(block_size).astype(np.uint32)  # [block_size,]
        i_tensor = block_num_tensor * block_size + arange_tensor  # [block_size,]

        nlo0 = i_tensor  # [block_size,]
        nhi0 = i_tensor >> 32  # [block_size,]
        ctr_tensor[2, :] = ctr_tensor[2, :] + nlo0
        nhi0 = nhi0 + ((ctr_tensor[2, :] < nlo0).astype(np.uint32))
        ctr_tensor[3, :] = ctr_tensor[3, :] + nhi0

        nlo1 = np.full(block_size, offset_t, dtype=np.uint64)
        nhi1 = (nlo1 >> 32).astype(np.uint32)  # [block_size,]
        nlo1 = nlo1.astype(np.uint32)  # [block_size,]
        ctr_tensor[0, :] = ctr_tensor[0, :] + nlo1
        nhi1 = nhi1 + ((ctr_tensor[0, :] < nlo1).astype(np.uint32))
        ctr_tensor[1, :] = ctr_tensor[1, :] + nhi1
        ctr_tensor[2, :] = ctr_tensor[2, :] + (nhi1 > ctr_tensor[1, :]).astype(
            np.uint32
        )
        # nhi1 > ctr[1] 且 ctr[2] == 0 ctr[3]才+1
        ctr_tensor[3, :] = ctr_tensor[3, :] + (nhi1 > ctr_tensor[1, :]).astype(
            np.uint32
        ) * (ctr_tensor[2, :] == 0).astype(np.uint32)

        ctr_tmp = ctr_tensor.copy()
        key_tmp = key.copy()
        for idx in range(9):
            ctr_tmp = rand_Philox4x32_10_npu_numpy(ctr_tmp, key_tmp)
            key_tmp[0] += PHILOX_W32_0
            key_tmp[1] += PHILOX_W32_1
        ctr_tmp = rand_Philox4x32_10_npu_numpy(ctr_tmp, key_tmp)

        idx11 = -1
        for linear_index in range(i, rounded_size, step):
            idx11 += 1
            tmp = ctr_tmp.copy()

            ctr_tensor[0, :] = ctr_tensor[0, :] + 1
            ctr_tensor[1, :] = ctr_tensor[1, :] + (ctr_tensor[0, :] == 0).astype(
                np.uint32
            )
            # ctr[0] == 0 且 ctr[1] == 0 ctr[2]才+1
            ctr_tensor[2, :] = ctr_tensor[2, :] + (ctr_tensor[0, :] == 0).astype(
                np.uint32
            ) * (ctr_tensor[1, :] == 0).astype(np.uint32)
            # ctr[0] == 0 且 ctr[1] == 0 且 ctr[2] == 0 ctr[3]才+1
            ctr_tensor[3, :] = ctr_tensor[3, :] + (ctr_tensor[0, :] == 0).astype(
                np.uint32
            ) * (ctr_tensor[1, :] == 0).astype(np.uint32) * (
                ctr_tensor[2, :] == 0
            ).astype(np.uint32)

            ctr_tmp = ctr_tensor.copy()
            key_tmp = key.copy()
            for idx in range(9):
                ctr_tmp = rand_Philox4x32_10_npu_numpy(ctr_tmp, key_tmp)
                key_tmp[0] += PHILOX_W32_0
                key_tmp[1] += PHILOX_W32_1
            ctr_tmp = rand_Philox4x32_10_npu_numpy(ctr_tmp, key_tmp)
            output = ctr_tmp.copy()

            if STATE == 2:
                x_tensor[0, :] = tmp[2, :]
                x_tensor[1, :] = tmp[3, :]
                x_tensor[2, :] = output[0, :]
                x_tensor[3, :] = output[1, :]
            elif STATE == 3:
                x_tensor[0, :] = tmp[3, :]
                x_tensor[1, :] = output[0, :]
                x_tensor[2, :] = output[1, :]
                x_tensor[3, :] = output[2, :]
            else:  # STATE == 1 and else
                x_tensor[0, :] = tmp[0, :]
                x_tensor[1, :] = tmp[1, :]
                x_tensor[2, :] = tmp[2, :]
                x_tensor[3, :] = tmp[3, :]

            rand_val = x_tensor.astype(np.float32) * CURAND_2POW32_INV + (
                CURAND_2POW32_INV / 2.0
            ).astype(np.float32)  # [unroll_factor, block_size]
            uniform_val = uniform_func_npu_numpy(rand_val, 0, 1)
            ori_tensor[idx11].append(uniform_val)

    ll = []
    for i in range(aa):
        lt = np.concatenate(ori_tensor[i], axis=-1).reshape(
            -1
        )  # [unroll_factor, block_num, block_size]
        ll.append(lt)
    ret = np.concatenate(ll)

    return ret[:numel]  # 返回shape大小的数据量


block_size = 256
default_block_size = block_size
unroll_factor = 4
thread_per_processor = 2048
stream_processor_count = 78
default_block_num = thread_per_processor / default_block_size * stream_processor_count


def run_golden_exponential(seed, offset, count, lambd, input_dtype):
    block_num = min(
        np.uint32((count + block_size - 1) / block_size), np.uint32(default_block_num)
    )
    increment = np.uint64(
        ((count - 1) / (block_size * block_num * unroll_factor) + 1) * unroll_factor
    )
    increment = (np.uint64((increment + 3) / 4)) * 4
    offset = np.uint64(offset)
    step = block_size * block_num * unroll_factor
    rounded_size = np.int32((int((count - 1) / step) + 1) * step)

    res = random_func_npu_numpy(
        unroll_factor, block_num, block_size, seed, offset, count, rounded_size, step
    )
    res[res == 0.0] = 1.0

    ddtype = torch.float32
    eps = np.array(torch.finfo(ddtype).eps / 2, dtype=np.float32)
    mask = res >= (np.array(1, dtype=np.float32) - eps).astype(np.float32)
    res = (np.log(res)).astype(np.float32)
    res[mask] = (-1 * eps).astype(np.float32)
    res = res * -1
    res = res.astype(np.float32) / np.array(lambd, dtype=np.float32)
    res = res.astype(np.float32)

    res_torch = torch.from_numpy(res)
    print("input_dtype = ", input_dtype)
    res_torch = res_torch.to(input_dtype)

    return res_torch


@register("ascend_aclnn_sim_thread_exponential")
class MethodAclnnSimThreadExponentialApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(MethodAclnnSimThreadExponentialApi, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.change_flag = None

    def init_by_input_data(self, input_data: InputDataset):
        if (
            input_data.kwargs["selfRef"].dtype == torch.float16
            or input_data.kwargs["selfRef"].dtype == torch.bfloat16
        ):
            input_data.kwargs["selfRef"] = input_data.kwargs["selfRef"].to(
                torch.float32
            )

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # 获取yaml中所需参数
        self.Tensor = input_data.kwargs["selfRef"]
        self.Tensor_dtype = input_data.kwargs["selfRef"].dtype
        self.count = input_data.kwargs["count"]
        self.lambd = input_data.kwargs["lambd"]
        self.seed = input_data.kwargs["seed"]
        self.offset = input_data.kwargs["offset"]

        input_dtype = torch.float32
        if self.Tensor_dtype == torch.float16:
            input_dtype = torch.float16
        elif self.Tensor_dtype == torch.bfloat16:
            input_dtype = torch.bfloat16

        print("golden input_dtype = ", input_dtype)
        if self.device == "cpu":
            x = run_golden_exponential(
                self.seed, self.offset, self.count, self.lambd, input_dtype
            )
        elif self.device == "npu":
            import torch_npu

            generator1 = torch.Generator(device="npu")
            generator1.manual_seed(self.seed)
            x = torch_npu.npu_sim_exponential_(
                self.Tensor, lambd=self.lambd, generator=generator1
            )
        elif self.device == "gpu":
            generator1 = torch.Generator(device="cuda")
            generator1.manual_seed(self.seed)
            x = self.Tensor.expnpu_sim_exponential_onential_(
                lambd=self.lambd, generator=generator1
            )

        return x

    def get_format(self, input_data: InputDataset, index=None, name=None):
        """
        :param input_data: 参数列表
        :param index: 参数位置
        :param name: 参数名字
        :return:
        format at this index or name
        """
        from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat

        if self.task_result.case_config.id == 21000:
            return AclFormat.ACL_FORMAT_FRACTAL_NZ
        else:
            return AclFormat.ACL_FORMAT_ND


@register("aclnn_sim_thread_exponential")
class SimThreadExponentialAclnnApi(AclnnBaseApi):
    def __call__(self):
        super().__call__()

    def init_by_input_data(self, input_data: InputDataset):
        if (
            input_data.kwargs["selfRef"].dtype == torch.float16
            or input_data.kwargs["selfRef"].dtype == torch.bfloat16
        ):
            input_data.kwargs["selfRef"] = input_data.kwargs["selfRef"].to(
                torch.float32
            )

        input_args, output_packages = super().init_by_input_data(input_data)
        input_args.pop()
        output_packages[:] = [input_args[0]]

        return input_args, output_packages

    def after_call(self, output_packages):
        return super().after_call(output_packages)
