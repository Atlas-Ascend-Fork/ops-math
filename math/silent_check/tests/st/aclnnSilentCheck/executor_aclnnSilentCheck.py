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
"""aclnnSilentCheck — ATK executor（Ascend910B / arch22）.

用例集: atk_aclnnSilentCheck.json

运行:
    atk node --backend npu --devices 0 node --backend cpu task --task accuracy \\
        -c atk_aclnnSilentCheck.json \\
        -p executor_aclnnSilentCheck.py

aclnn C API 参数顺序 (aclnnSilentCheckGetWorkspaceSize):
    val, inputGradRef, sfdaRef, stepRef,
    cMinSteps, cThreshL1, cCoeffL1, cThreshL2, cCoeffL2, npuAsdDetect,
    result, workspaceSize, executor

输入（除 result 外）均为 in-place/只读引用:
    - inputGradRef / sfdaRef / stepRef 被算子原地更新，aclnn 内部 ViewCopy 回写；
    - result 为 int32[1] 输出。
因此 golden 返回 (inputGradRef, sfdaRef, stepRef, result)，executor 弹出框架追加的 4 个
输出参数，并把 output_packages 指回对应输入 tensor 的 AclTensorStruct，调用后从原 buffer 读回。

语义依据 docs/aclnnSilentCheck.md、仓库 README 及 910B 实测校准:
    1. result 编码: 0=正常, 1=L1 故障, 2=L2 故障（910B 实测确认）;
    2. sfdaRef 更新: [val, min(min_val, val), max(max_val, val)], stepRef += 1；
       910B 实测 npuAsdDetect==3 且正常时同样会更新 sfdaRef/stepRef，不做特判；
    3. 跳变判据: step >= cMinSteps 时 |val - pre_val| / max(|pre_val|, 1) > cCoeff；
       本用例集所有 case 都令 pre_val == val（或跳变远小于阈值），不会触发该分支，
       以免依赖未公开的跳变公式细节;
    4. 用例避免 npuAsdDetect==2（会触发断点续训/中止流程）。
所有 tensor 真实取值由 CASES 按 case id 统一注入，CPU golden 与 NPU 算子使用同一份数据。
"""

import ctypes
import math

import torch
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


RESULT_NORMAL = 0
RESULT_L1 = 1
RESULT_L2 = 2

# 每个 case 的确定性 tensor 取值；JSON 中的 range_values 仅作占位展示。
CASES = {
    0: {"val": 160.0, "grad": 2.0, "sfda": [160.0, 160.0, 160.0], "step": 7},
    1: {"val": 10.0, "grad": 0.5, "sfda": [10.0, 10.0, 10.0], "step": 8},
    2: {"val": 3.25, "grad": 1.0, "sfda": [3.25, 3.25, 3.25], "step": 10},
    3: {"val": 200.0, "grad": 1.5, "sfda": [200.0, 200.0, 200.0], "step": 9},
    4: {"val": 2000.0, "grad": -1.0, "sfda": [2000.0, 2000.0, 2000.0], "step": 9},
    5: {"val": 2000.0, "grad": 0.25, "sfda": [2000.0, 2000.0, 2000.0], "step": 9},
    6: {"val": 100.0, "grad": 0.0, "sfda": [100.0, 100.0, 100.0], "step": 5},
    7: {"val": 1000.0, "grad": 0.0, "sfda": [1000.0, 1000.0, 1000.0], "step": 5},
    8: {"val": 160.0, "grad": 2.0, "sfda": [160.0, 160.0, 160.0], "step": 7},
    9: {"val": 350.0, "grad": 0.5, "sfda": [150.0, 100.0, 300.0], "step": 7},
}


def _const_like(ref, value):
    return torch.full(ref.shape, value, dtype=ref.dtype, device=ref.device)


def _values_like(ref, values):
    return torch.tensor(values, dtype=ref.dtype).reshape(ref.shape).to(ref.device)


def _prepare_inputs(input_data: InputDataset, case_id: int):
    cfg = CASES[int(case_id)]
    p = input_data.kwargs
    p["val"] = _const_like(p["val"], cfg["val"])
    p["inputGradRef"] = _const_like(p["inputGradRef"], cfg["grad"])
    p["sfdaRef"] = _values_like(p["sfdaRef"], cfg["sfda"])
    p["stepRef"] = _const_like(p["stepRef"], cfg["step"])
    p["result"] = _const_like(p["result"], 0)


def _scalar(tensor):
    return float(tensor.detach().cpu().reshape(-1)[0].item())


def _jump_exceeded(val, pre_val, coeff, step, c_min_steps):
    # 跳变判断仅在 step >= cMinSteps 时生效；本用例集不会触发该分支。
    if step < c_min_steps:
        return False
    if math.isnan(val) or math.isinf(val) or math.isnan(pre_val) or math.isinf(pre_val):
        return False
    delta = abs(val - pre_val)
    scale = max(abs(pre_val), 1.0)
    return delta / scale > coeff


@register("function_aclnnSilentCheck")
class SilentCheckReference(BaseApi):
    """CPU golden for aclnnSilentCheck."""

    def __init__(self, task_result: TaskResult):
        super(SilentCheckReference, self).__init__(task_result)

    def init_by_input_data(self, input_data: InputDataset):
        _prepare_inputs(input_data, int(self.task_result.case_config.id))

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        p = input_data.kwargs
        grad_in = p["inputGradRef"].detach().cpu().clone()
        sfda_in = p["sfdaRef"].detach().cpu().clone()
        step_in = p["stepRef"].detach().cpu().clone()

        val = _scalar(p["val"])
        c_min_steps = int(p["cMinSteps"])
        thresh_l1 = float(p["cThreshL1"])
        coeff_l1 = float(p["cCoeffL1"])
        thresh_l2 = float(p["cThreshL2"])
        coeff_l2 = float(p["cCoeffL2"])

        sfda = [float(x) for x in sfda_in.reshape(-1).tolist()]
        step = int(_scalar(step_in))
        pre_val, min_val, max_val = sfda[0], sfda[1], sfda[2]

        bad_value = math.isnan(val) or math.isinf(val)
        jump_l1 = _jump_exceeded(val, pre_val, coeff_l1, step, c_min_steps)
        jump_l2 = _jump_exceeded(val, pre_val, coeff_l2, step, c_min_steps)
        if bad_value or val > thresh_l1 or jump_l1:
            code = RESULT_L1
        elif val > thresh_l2 or jump_l2:
            code = RESULT_L2
        else:
            code = RESULT_NORMAL

        new_sfda = [val, min(min_val, val), max(max_val, val)]
        new_step = step + 1

        grad_out = grad_in
        sfda_out = _values_like(sfda_in, new_sfda)
        step_out = _values_like(step_in, [new_step])
        result_out = _values_like(p["result"].detach().cpu(), [code])
        return grad_out, sfda_out, step_out, result_out


@register("aclnn_silent_check")
class AclnnSilentCheckApi(AclnnBaseApi):
    """NPU aclnnSilentCheck executor."""

    @classmethod
    def get_cpp_func_signature_type(cls):
        return (
            "aclnnStatus aclnnSilentCheckGetWorkspaceSize("
            "const aclTensor *val, aclTensor *inputGradRef, aclTensor *sfdaRef, "
            "aclTensor *stepRef, const int32_t cMinSteps, const float cThreshL1, "
            "const float cCoeffL1, const float cThreshL2, const float cCoeffL2, "
            "const int32_t npuAsdDetect, aclTensor *result, uint64_t *workspaceSize, "
            "aclOpExecutor **executor)"
        )

    def init_by_input_data(self, input_data: InputDataset):
        _prepare_inputs(input_data, int(self.task_result.case_config.id))
        input_args, output_packages = super().init_by_input_data(input_data)
        for _ in range(4):
            input_args.pop()
        p = input_data.kwargs
        input_args[4] = ctypes.c_int32(int(p["cMinSteps"]))
        input_args[5] = ctypes.c_float(float(p["cThreshL1"]))
        input_args[6] = ctypes.c_float(float(p["cCoeffL1"]))
        input_args[7] = ctypes.c_float(float(p["cThreshL2"]))
        input_args[8] = ctypes.c_float(float(p["cCoeffL2"]))
        input_args[9] = ctypes.c_int32(int(p["npuAsdDetect"]))
        output_packages[:] = [
            input_args[1],  # inputGradRef
            input_args[2],  # sfdaRef
            input_args[3],  # stepRef
            input_args[10],  # result
        ]
        return input_args, output_packages

    def __call__(self):
        return super().__call__()

    def after_call(self, output_packages):
        return [self.acl_tensor_to_torch(p) for p in output_packages]
