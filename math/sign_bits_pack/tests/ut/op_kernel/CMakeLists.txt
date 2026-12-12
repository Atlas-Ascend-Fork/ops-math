# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# SignBitsPack 无 op_kernel UT 源。本文件仅承载 tiling UT 的构建补充（同 hans_encode 先例）：
# op_host tiling UT（TilingParse 注册链直调用例）需经 base/registry/op_impl_space_registry_v2.h
# 访问 tiling_parse/compile_info_creator，其 include 需要 ${ASCEND_DIR}/pkg_inc 根路径，
# 而 add_optiling_ut_modules 的 cases_obj 默认不含该路径（common_obj 有）。
if (UT_TEST_ALL OR OP_HOST_UT)
    if (TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
        target_include_directories(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE ${ASCEND_DIR}/pkg_inc)
    endif()
endif()
