# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# PyPTO Pro AICore kernel（ascend950）接入：
#   1) require_pypto_pro：环境中没有pypto_pro时告警并跳过本算子
#   2) enable_pypto_kernel：configure阶段对op_kernel/cumprod.py做codegen，生成tiling/tilingkey
#      头文件，其目录经 pypto_include_tiling_gen() 注入tiling目标的include路径
# 注意 enable_pypto_kernel 必须在 add_all_modules_sources 之前调用
#
# tiling 的收集口径是 npuArch：下方 add_all_modules_sources 的 COMPUTE_UNIT ascend950 会映射为
# dav_3510，而 ascend350 同为 dav_3510，因此 ascend350 构建同样会命中 arch35 tiling 并编译
# cumprod_tiling.cpp。codegen 必须与之一致（按同一 arch 触发），否则会在 ascend350 等共享
# dav_3510 的构建里“编译了 tiling 却没有生成 CumprodTiling_tiling.h”，报 fatal error。
# 故此处按 arch 而非字面 soc 名触发 codegen。
get_npu_arch_by_soc_version("${ASCEND_COMPUTE_UNIT}" _CUMPROD_CUR_ARCH)
if(NOT _CUMPROD_CUR_ARCH)
    string(TOLOWER "${ASCEND_COMPUTE_UNIT}" _CUMPROD_CUR_ARCH)
endif()
if(_CUMPROD_CUR_ARCH STREQUAL "dav_3510")
    require_pypto_pro(cumprod)
    enable_pypto_kernel(cumprod)
endif()

add_all_modules_sources(OPTYPE cumprod ACLNNTYPE aclnn_exclude
                        COMPUTE_UNIT ascend950
                        TILING_DIR arch35)
