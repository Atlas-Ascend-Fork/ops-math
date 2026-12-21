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
"""aclnnSilentCheckV2 — ATK executor（Ascend910B / arch22）.

用例集: atk_aclnnSilentCheckV2.json

运行:
    atk node --backend npu --devices 0 node --backend cpu task --task accuracy \\
        -c atk_aclnnSilentCheckV2.json \\
        -p executor_aclnnSilentCheckV2.py

aclnn C API 参数顺序 (aclnnSilentCheckV2GetWorkspaceSize):
    val, max, avgRef, inputGradRef, stepRef,
    dstSize, dstStride, dstOffset,
    cThreshL1, cThreshL2, beta1, npuAsdDetect,
    result, workspaceSize, executor

说明:
    - dstSize / dstStride / dstOffset 在 JSON 中是 int64 tensor 占位（ATK 输入 schema 不含
      aclIntArray 类型），executor 按 inputGradRef 的实际 shape 派生连续布局
      (dstSize=shape, dstStride=contiguous_strides, dstOffset=[0]) 并替换为 aclIntArray*。
    - avgRef / inputGradRef / stepRef 为原地更新引用，result 为 int32[1] 输出。
      golden 返回 (avgRef, inputGradRef, stepRef, result)，executor 弹出框架追加的 4 个
      输出参数，并把 output_packages 指回对应输入 tensor 的 AclTensorStruct。
    - 用例统一令 val == avgRef == max，避免 avgRef 输入本身差异干扰。

语义依据 docs/aclnnSilentCheckV2.md 及 910B 实测校准:
    1. result 编码: 0=正常, 1=L1 故障, 2=L2 故障（910B 实测确认）;
    2. step==0 时内核只做初始化：result 恒为 0（不触发 L1/L2），
       avgRef = (1-beta1) * max，stepRef = 1，inputGradRef 不变；
    3. step>0 时阈值基准 markov = avgRef / (1-beta1)^step，
       val 超过基准*cThreshL1/L2 分别输出 L1/L2，inputGradRef 不变，
       avgRef = beta1 * avgRef + (1-beta1) * max，stepRef += 1；
       npuAsdDetect==3 同样更新 avgRef/stepRef，不做特判；
    4. 触发用例使用小于 1 的 cThreshL1/cThreshL2，依赖阈值按乘法生效且校验仅要求
       0 < cThreshL2 < cThreshL1（与 wrapper 一致）；
    5. 避免 npuAsdDetect==2（L1 分支会触发断点续训/中止流程）以及负数 stepRef；
       910B 实测 npuAsdDetect==3 触发 L1/L2 会导致 kernel 报错（stream sync 507018），
       故 case 7 仅在正常分支使用 npuAsdDetect==3。
"""

import ctypes
import math

import torch
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import Int64, nnopbase


RESULT_NORMAL = 0
RESULT_L1 = 1
RESULT_L2 = 2

# 每个 case 的确定性 tensor 取值；JSON 中的 range_values 仅作占位展示。
CASES = {
    0: {"val": 160.0, "avg": 160.0, "max": 160.0, "grad": 1.0, "step": 0},
    1: {"val": 10.0, "avg": 10.0, "max": 10.0, "grad": 0.5, "step": 0},
    2: {"val": 3.25, "avg": 3.25, "max": 3.25, "grad": 0.25, "step": 0},
    3: {"val": 160.0, "avg": 160.0, "max": 160.0, "grad": 1.0, "step": 0},
    4: {"val": 160.0, "avg": 160.0, "max": 160.0, "grad": 1.0, "step": 0},
    5: {"val": 2000.0, "avg": 2000.0, "max": 2000.0, "grad": 0.25, "step": 0},
    6: {"val": 160.0, "avg": 160.0, "max": 160.0, "grad": 1.0, "step": 2},
    7: {"val": 160.0, "avg": 160.0, "max": 160.0, "grad": 1.0, "step": 3},
    8: {"val": 160.0, "avg": 160.0, "max": 160.0, "grad": 1.0, "step": 1},
    9: {"val": 160.0, "avg": 160.0, "max": 160.0, "grad": 0.5, "step": 0},
}


def _const_like(ref, value):
    return torch.full(ref.shape, value, dtype=ref.dtype, device=ref.device)


def _values_like(ref, values):
    return torch.tensor(values, dtype=ref.dtype).reshape(ref.shape).to(ref.device)


def _make_int_array(values):
    vals = [int(v) for v in values]
    return nnopbase.aclCreateIntArray((Int64 * len(vals))(*vals), len(vals))


def _prepare_inputs(input_data: InputDataset, case_id: int):
    cfg = CASES[int(case_id)]
    p = input_data.kwargs
    p["val"] = _const_like(p["val"], cfg["val"])
    p["max"] = _const_like(p["max"], cfg["max"])
    p["avgRef"] = _const_like(p["avgRef"], cfg["avg"])
    p["inputGradRef"] = _const_like(p["inputGradRef"], cfg["grad"])
    p["stepRef"] = _const_like(p["stepRef"], cfg["step"])
    p["result"] = _const_like(p["result"], 0)


def _scalar(tensor):
    return float(tensor.detach().cpu().reshape(-1)[0].item())


def _contiguous_layout(shape):
    stride = []
    acc = 1
    for dim in reversed(shape):
        stride.append(acc)
        acc *= dim
    stride.reverse()
    return list(shape), stride, [0]


@register("function_aclnnSilentCheckV2")
class SilentCheckV2Reference(BaseApi):
    """CPU golden for aclnnSilentCheckV2."""

    def __init__(self, task_result: TaskResult):
        super(SilentCheckV2Reference, self).__init__(task_result)

    def init_by_input_data(self, input_data: InputDataset):
        _prepare_inputs(input_data, int(self.task_result.case_config.id))

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        p = input_data.kwargs
        avg_in = p["avgRef"].detach().cpu().clone()
        grad_in = p["inputGradRef"].detach().cpu().clone()
        step_in = p["stepRef"].detach().cpu().clone()

        val = _scalar(p["val"])
        max_val = _scalar(p["max"])
        avg = _scalar(avg_in)
        step = int(_scalar(step_in))
        thresh_l1 = float(p["cThreshL1"])
        thresh_l2 = float(p["cThreshL2"])
        beta1 = float(p["beta1"])

        if step == 0:
            # 910B 实测：step==0 只做初始化，不触发告警，旧 avgRef 不参与更新。
            code = RESULT_NORMAL
            new_avg = (1.0 - beta1) * max_val
        else:
            base = avg / ((1.0 - beta1) ** step)
            bad_value = math.isnan(val) or math.isinf(val)
            if bad_value or val > base * thresh_l1:
                code = RESULT_L1
            elif val > base * thresh_l2:
                code = RESULT_L2
            else:
                code = RESULT_NORMAL
            # 910B 实测：avgRef 的 EMA 更新用的是 max 输入，而非 val。
            new_avg = beta1 * avg + (1.0 - beta1) * max_val
        new_step = step + 1

        avg_out = _values_like(avg_in, [new_avg])
        grad_out = grad_in
        step_out = _values_like(step_in, [new_step])
        result_out = _values_like(p["result"].detach().cpu(), [code])
        return avg_out, grad_out, step_out, result_out


@register("aclnn_silent_check_v2")
class AclnnSilentCheckV2Api(AclnnBaseApi):
    """NPU aclnnSilentCheckV2 executor."""

    @classmethod
    def get_cpp_func_signature_type(cls):
        return (
            "aclnnStatus aclnnSilentCheckV2GetWorkspaceSize("
            "const aclTensor *val, const aclTensor *max, aclTensor *avgRef, "
            "aclTensor *inputGradRef, aclTensor *stepRef, aclIntArray *dstSize, "
            "aclIntArray *dstStride, aclIntArray *dstOffset, float cThreshL1, "
            "float cThreshL2, float beta1, int32_t npuAsdDetect, aclTensor *result, "
            "uint64_t *workspaceSize, aclOpExecutor **executor)"
        )

    def init_by_input_data(self, input_data: InputDataset):
        _prepare_inputs(input_data, int(self.task_result.case_config.id))
        input_args, output_packages = super().init_by_input_data(input_data)
        for _ in range(4):
            input_args.pop()
        p = input_data.kwargs
        grad_shape = [int(x) for x in p["inputGradRef"].shape]
        dst_size, dst_stride, dst_offset = _contiguous_layout(grad_shape)
        # 返回给 ATK 框架后，这三个 aclIntArray 会在任务结束时的 clean_device 中统一销毁。
        self._int_arrays = [
            _make_int_array(dst_size),
            _make_int_array(dst_stride),
            _make_int_array(dst_offset),
        ]
        input_args[5] = self._int_arrays[0]
        input_args[6] = self._int_arrays[1]
        input_args[7] = self._int_arrays[2]
        input_args[8] = ctypes.c_float(float(p["cThreshL1"]))
        input_args[9] = ctypes.c_float(float(p["cThreshL2"]))
        input_args[10] = ctypes.c_float(float(p["beta1"]))
        input_args[11] = ctypes.c_int32(int(p["npuAsdDetect"]))
        output_packages[:] = [
            input_args[2],  # avgRef
            input_args[3],  # inputGradRef
            input_args[4],  # stepRef
            input_args[12],  # result
        ]
        return input_args, output_packages

    def __call__(self):
        return super().__call__()

    def after_call(self, output_packages):
        return [self.acl_tensor_to_torch(p) for p in output_packages]
