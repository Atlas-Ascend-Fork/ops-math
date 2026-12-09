# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 设置算子定义时支持的芯片类型。ops-math 用 ascend910b/ascend910_93 作为 COMPUTE_UNIT 名，
# 对应 tiling 目录 arch22（同仓惯例见 math/ 下 A2/A3 算子）。
set(SUPPORT_COMPUTE_UNIT "ascend910b" "ascend910_93")
set(SUPPORT_TILING_DIR "arch22" "arch22")
add_all_modules_sources(OPTYPE snake_beta ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE)

# tests/ut/op_host calls AscendC::GetSinMaxMinTmpSize directly (to assert the Sin scratch the kernel
# allocates equals the API maximum). That symbol lives in the static tiling_api archive, and the
# shared libophost_math_ut.so only carries it as a local symbol, so the UT executable has to link the
# archive itself (same form as math/fresnel_sin's error_manager link).
if(UT_TEST_ALL OR OP_HOST_UT)
    if(TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
        target_link_libraries(${OP_TILING_MODULE_NAME}_cases_obj PUBLIC tiling_api)
    endif()
endif()
