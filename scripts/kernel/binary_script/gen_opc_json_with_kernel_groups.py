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
"""
拆模板分布式编译: 按 kernel 分组规格预先过滤 binary config.

由 build_binary_opc_gen_task.sh 调用. 输入为算子原始的 _binary.json, 按
"op=N-M" 规格只保留本机组负责的 kernel, 写入独立的 <name>_kg.json, 使后续
线程数与任务生成都只针对本机组, 不再为其他机组的 kernel 生成空任务.

规格格式为 "N-M": N 为拆分组数, M 为本机起始组号 (0 <= M < N).
kernel 以其在 op_list 中的下标 i 标识, 满足 i >= M 且 (i - M) % N == 0 的
kernel 归属于本组; 多个规格以逗号分隔, 取并集. 该规则与
build_binary_opc_gen_task.sh 中按 i 枚举任务时的过滤逻辑保持一致.

命令行: python gen_opc_json_with_kernel_groups.py <ori_json> <new_json> <specs>
"""

import json
import os
import sys

from binary_util.util import wr_json


def parse_spec(spec):
    """
    解析单个分组规格 "N-M", 返回 (N, M).

    N 为拆分组数(必须 >= 1), M 为起始组号(必须满足 0 <= M < N),
    格式或取值非法时直接抛出 ValueError, 避免错误规格被静默忽略.
    """
    parts = spec.split("-")
    if len(parts) != 2:
        raise ValueError(f"Invalid spec format: {spec}")
    step, start = int(parts[0]), int(parts[1])
    if step < 1 or start < 0 or start >= step:
        raise ValueError(f"Invalid spec values: {spec}")
    return step, start


def keep(index, step, start):
    """
    判断下标为 index 的 kernel 是否归属于规格 (step=N, start=M) 对应的机组:
    index >= M 且 (index - M) % N == 0.
    """
    return index >= start and (index - start) % step == 0


def main(ori_json, new_json, specs):
    """
    读取 ori_json, 按 specs 过滤 op_list 后写入 new_json.

    过滤后若一个 kernel 都不剩, 视为规格与配置不匹配, 抛出异常交由调用方报错退出,
    避免产出空配置导致后续合入时整算子缺失.
    """
    spec_list = [parse_spec(s) for s in specs.split(",") if s]
    if not spec_list:
        raise ValueError("No valid specs provided.")
    if not os.path.exists(ori_json):
        raise FileNotFoundError(f"Original JSON file not found: {ori_json}")
    with open(ori_json, "r") as f:
        binary_json = json.load(f)
    op_type = binary_json.get("op_type")
    op_list = binary_json.get("op_list", list())
    # 任一规格命中即保留(多规格取并集); 下标 idx 即 kernel 在原 op_list 中的顺序号
    new_op_list = [
        bin_info
        for idx, bin_info in enumerate(op_list)
        if any(keep(idx, step, start) for step, start in spec_list)
    ]
    print(
        f"[INFO] op:{op_type} Filtered {len(op_list)} kernels to "
        f"{len(new_op_list)} kernels based on specs: {specs}"
    )
    if not new_op_list:
        raise RuntimeError(f"No kernels left after filtering with specs: {specs}")
    binary_json["op_list"] = new_op_list
    # wr_json 签名为 (json_obj, json_file): 数据在前, 路径在后
    wr_json(binary_json, new_json)
    return True


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise RuntimeError(
            "Usage: python gen_opc_json_with_kernel_groups.py <ori_json> <new_json> <specs>"
        )
    main(sys.argv[1], sys.argv[2], sys.argv[3])
