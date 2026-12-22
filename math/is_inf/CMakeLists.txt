# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_all_modules_sources(OPTYPE is_inf ACLNNTYPE aclnn_exclude)

add_kernel_sources(
    KERNEL_SRC is_inf_apt.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
    OPTIONS "-mllvm -cce-aicore-dcci-before-kernel-end=false"
)

add_kernel_sources(
    KERNEL_SRC is_inf_apt.cpp
    COMPUTE_UNITS mc62
    OPTIONS "--cce-no-dcache-flush"
)

if (UT_TEST_ALL OR OP_KERNEL_UT)
    set(is_inf_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host/is_inf_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host/is_inf_tiling_arch35.cpp
    )
    set(is_inf_ut_files
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/op_kernel/test_is_inf.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/op_kernel/test_is_inf_arch35.cpp
    )
    AddOpsTestCase(
        OP_NAME is_inf
        SOC_VERSION ascend910b
        OTHER_COMPILE_OPTIONS
            "-include${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/op_kernel/is_inf_ut_tiling.h"
        TILING_SRC_FILES ${is_inf_tiling_files}
        UT_SRC_FILES ${is_inf_ut_files})
endif()
