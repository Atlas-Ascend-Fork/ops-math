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
import logging
import os
import re

# socVersion -> npuArch（均小写），与 gen_ci_cmd.py、local_check.sh 中的配置保持一致
SOC_TO_ARCH = {
    "ascend031": "dav_3004",
    "ascend035": "dav_3505",
    "ascend310b": "dav_3002",
    "ascend310p": "dav_2002",
    "ascend910_93": "dav_2201",
    "ascend950": "dav_3510",
    "ascend350": "dav_3510",
    "ascend910b": "dav_2201",
    "ascend910": "dav_1001",
    "kirinx90": "dav_3003",
    "kirin9030": "dav_3113",
    "mc62": "dav_5102",
    "ascend5162a": "dav_5162",
    "ascend960dt": "dav_9201",
    "ascend960pr": "dav_9202",
    "ascend630": "dav_5102",
    "ascend610lite": "dav_3102",
}

# npuArch（大写）-> socVersion 列表，由 SOC_TO_ARCH 反向推导，保持 socVersion 顺序
ARCH_TO_SOC_NAMES = {}
for _soc, _arch in SOC_TO_ARCH.items():
    ARCH_TO_SOC_NAMES.setdefault(_arch.upper(), []).append(_soc)


def should_skip_directory(dir_name):
    """
    判断是否应该跳过该目录
    """
    skip_dirs = {
        "build",
        "cmake",
        "common",
        "docs",
        "examples",
        "experimental",
        "scripts",
        "tests",
        "third_party",
    }
    return dir_name in skip_dirs


def parse_foreach_config(config_str):
    """
    解析 FOREACH_OPDEF 中的配置字符串
    """
    found_configs = []
    config_str_upper = config_str.upper()

    priority_checks = [
        ("A2", "ascend910b"),
        ("910_93", "ascend910_93"),
        ("A5", "ascend950"),
        ("910_55", "ascend910_55"),
        ("910B", "ascend910b"),
        ("910B_93", "ascend910_93"),
        ("910B_95", "ascend950"),
        ("950", "ascend950"),
        ("910", "ascend910"),
    ]

    for key, value in priority_checks:
        if key in config_str_upper and value not in found_configs:
            found_configs.append(value)

    return found_configs


def extract_static_map_configs(content):
    """
    从静态map中提取配置名称
    """
    configs = []

    map_patterns = [
        r"static\s+const\s+std::map<std::string[^>]*>\s+\w+\s*=\s*\{([^}]+)\}",
        r'\{"([a-zA-Z0-9_]+)"[^}]*\}',
    ]

    for pattern in map_patterns:
        matches = re.findall(pattern, content, re.DOTALL)
        for match in matches:
            config_matches = re.findall(r'"([a-zA-Z0-9_]+)"', match)
            configs.extend(config_matches)  # 直接追加，不判断重复
    return list(set(configs))  # 最终一次去重


def extract_set_ascend_config_calls(content):
    """
    提取 SetAscendConfig 调用中的配置名称
    """
    configs = []

    pattern1 = r'SetAscendConfig\([^,]+,\s*"([^"]+)"\)'
    pattern2 = r'SetAscendConfig\([^,]+,\s*"([^"]+)",\s*"([^"]+)"\)'

    matches1 = re.findall(pattern1, content)
    for match in matches1:
        if match not in configs:
            configs.append(match)

    matches2 = re.findall(pattern2, content)
    for match in matches2:
        version, dst_version = match
        if version not in configs:
            configs.append(version)
        if dst_version not in configs:
            configs.append(dst_version)

    return list(set(configs))


def extract_foreach_opdef_configs(content):
    """
    提取 FOREACH_OPDEF 相关格式的配置
    """
    configs = []

    pattern1 = r"FOREACH_OPDEF\(([^,]+),"
    matches1 = re.findall(pattern1, content)
    for match in matches1:
        config_str = match.strip()
        configs.extend(parse_foreach_config(config_str))

    pattern2 = r"FOREACH_OPDEF_END_([^(]+)\("
    matches2 = re.findall(pattern2, content)
    for match in matches2:
        config_str = match.strip()
        configs.extend(parse_foreach_config(config_str))

    return list(set(configs))


def extract_traditional_aicore_configs(content):
    """
    提取传统的 AICore 配置名称
    """
    configs = []

    traditional_patterns = [
        r'this->AICore\(\)\.AddConfig\("([a-zA-Z0-9_]+)"',
        r'\.AddConfig\("([a-zA-Z0-9_]+)"',
        r'AddConfig\("([a-zA-Z0-9_]+)"',
    ]

    for pattern in traditional_patterns:
        matches = re.findall(pattern, content)
        for match in matches:
            if match not in configs:
                configs.append(match)

    return configs


def extract_add_config_by_arch_configs(content):
    """
    提取 ArchConfigHelper::AddConfigByArch 中 NpuArch 对应的 SoC 名称
    """
    configs = []
    for match in re.finditer(r"AddConfigByArch", content):
        call_content = content[match.end() :].split(";", 1)[0]
        for arch in re.findall(r"\b(DAV_[0-9A-Za-z_]+)\b", call_content):
            for soc in ARCH_TO_SOC_NAMES.get(arch, []):
                if soc not in configs:
                    configs.append(soc)
    return configs


def extract_ai_core_configs(file_path):
    """
    从 _def.cpp 文件中提取 AICore 配置名称
    """
    configs = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # 方法1：匹配传统的 AICore 配置
        traditional_configs = extract_traditional_aicore_configs(content)
        if traditional_configs:
            configs.extend(traditional_configs)

        arch_configs = extract_add_config_by_arch_configs(content)
        if arch_configs:
            configs.extend(arch_configs)

        # 方法2：匹配 FOREACH_OPDEF 相关格式
        foreach_configs = extract_foreach_opdef_configs(content)
        if foreach_configs:
            configs.extend(foreach_configs)

        # 方法3：匹配静态map + SetAscendConfig 格式
        static_map_configs = extract_static_map_configs(content)
        set_ascend_configs = extract_set_ascend_config_calls(content)

        all_other_configs = list(set(static_map_configs + set_ascend_configs))
        if all_other_configs:
            configs.extend(all_other_configs)

        # 去重并返回
        return list(set(configs))

    except Exception as e:
        logging.error(f"读取文件 {file_path} 时出错: {e}")
        return []


# 拆模板分组字典：需要按 kernel 拆分到多台机器编译的大算子，对应 soc 下该算子的拆分组数。
# 分组数为初始经验值，需按实测编译耗时校准（scripts/ci/analyze_ops_time.py 输出的 ops_cost_<soc>.csv），
# 与 ops-nn / ops-transformer 的 group_op_dict 同机制。
group_op_dict = {
    "ascend350": {},
    "ascend910b": {},
    "ascend910_93": {},
    "ascend950": {},
    "ascend960dt": {},
    "ascend960pr": {},
}


def collect_ops_by_soc(repository_path, soc):
    """
    遍历仓内 *_def.cpp，返回在该 soc 上有 AICore 配置的算子名列表（排序去重）
    """
    init_oplist = []
    for root, dirs, files in os.walk(repository_path):
        # 过滤掉不需要的目录
        dirs[:] = [d for d in dirs if not should_skip_directory(d)]

        for file in files:
            if file.endswith("_def.cpp"):
                full_path = os.path.join(root, file)
                op_name = file.replace("_def.cpp", "")

                # 提取 AICore 配置
                ai_core_configs = extract_ai_core_configs(full_path)

                if soc in ai_core_configs:
                    init_oplist.append(op_name)

    return sorted(set(init_oplist))


def grouped(repository_path, soc, group_size):
    """
    生成拆模板编译任务行，行为风格与 ops-transformer / ops-nn 的 gen_ops_soc.py 对齐：
      - group_op_dict 中的大算子：拆为 op,N-i 形式的行（N=组数, i=组号, 取值 [0,N)），
        kernel 侧按 (kernel序号 - i) % N == 0 选取，多机行集合互斥且并集为全集
      - 其余算子：整算子一行
    行按 round-robin 分配到 group_size 个机器组
    """
    op_rows = []
    for op_name in collect_ops_by_soc(repository_path, soc):
        op_group_size = group_op_dict.get(soc, {}).get(op_name, 0)
        if op_group_size > 0:
            # 不按机器数截断：同算子多行落同一台机器时，由 kernel 生成侧
            # (build_binary_opc_gen_task.sh) 的多规格并集逻辑保证正确合并
            for i in range(op_group_size):
                op_rows.append(f"{op_name},{op_group_size}-{i}")
        else:
            op_rows.append(op_name)

    result = [[] for _ in range(group_size)]
    for idx, row in enumerate(op_rows):
        result[idx % group_size].append(row)

    return result


def main(repository_path, soc, group_size):
    return grouped(repository_path, soc, group_size)
