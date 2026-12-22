# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_all_modules_sources(OPTYPE coalesce_sparse ACLNNTYPE aclnn)

add_kernel_sources(
    KERNEL_SRC coalesce_sparse.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
    OPTIONS "-mllvm -cce-aicore-dcci-before-kernel-end=false"
)

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    set(coalesce_sparse_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host/coalesce_sparse_tiling.cpp)
    AddOpTestCase(coalesce_sparse "ascend950" "" "${coalesce_sparse_tiling_files}")
endif()

if(UT_TEST_ALL OR OP_HOST_UT)
    if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950" AND TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
        target_compile_definitions(${OP_TILING_MODULE_NAME}_cases_obj
            PRIVATE BUILD_SOC_VERSION=${ASCEND_COMPUTE_UNIT})
    endif()
endif()
