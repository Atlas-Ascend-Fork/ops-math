# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set(SUPPORT_COMPUTE_UNIT "dav_3510" "dav_9201" "dav_9202")
set(SUPPORT_TILING_DIR "arch35" "arch35" "arch35")
add_all_modules_sources(OPTYPE ragged_bin_count ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
                        TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE)

add_kernel_sources(
    KERNEL_SRC ragged_bin_count.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
)

if(TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
    target_include_directories(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE ${ASCEND_DIR}/pkg_inc)
endif()

if(ENABLE_TEST AND (UT_TEST_ALL OR OP_HOST_UT) AND
   (NOT ASCEND_OP_NAME OR "ragged_bin_count" IN_LIST ASCEND_OP_NAME))
    add_framework_ut_modules(${OP_FRAMEWORK_MODULE_NAME})
    target_sources(${OP_FRAMEWORK_MODULE_NAME}_cases_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/framework/test_ragged_bin_count_tf_plugin.cpp)
    target_include_directories(${OP_FRAMEWORK_MODULE_NAME}_cases_obj PRIVATE ${TF_PLUGIN_COMMON_INCLUDE})
endif()
