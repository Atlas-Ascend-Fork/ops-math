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
#   1) require_pypto_pro：ascend950环境中没有pypto_pro时告警并跳过本算子
#   2) enable_pypto_kernel：configure阶段对op_kernel/cumprod.py做codegen，生成tiling/tilingkey
#      头文件并force-include到tiling源文件
# 注意 enable_pypto_kernel 必须在 add_all_modules_sources 之前调用
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950")
    require_pypto_pro(cumprod)
    enable_pypto_kernel(cumprod)
endif()

add_all_modules_sources(OPTYPE cumprod ACLNNTYPE aclnn_exclude
                        COMPUTE_UNIT ascend950
                        TILING_DIR arch35)
