# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------

#设置算子定义时支持的芯片类型
set(SUPPORT_COMPUTE_UNIT "DAV_3510" "DAV_9201" "DAV_9202")
#设置每种芯片类型对应的tiling文件目录
set(SUPPORT_TILING_DIR "arch35" "arch35" "arch35")
#编译
add_all_modules_sources(OPTYPE stateless_bernoulli ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DEPENDENCIES random_common DISABLE_IN_OPP TRUE)

# The existing ACLNN tests live below op_host rather than tests/ut/op_api.
if(UT_TEST_ALL OR OP_API_UT)
    add_modules_ut_sources(UT_NAME ${OP_API_MODULE_NAME} MODE PRIVATE
        DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/op_host/op_api)
endif()

add_kernel_sources(
    KERNEL_SRC stateless_bernoulli.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
    AUTO_SYNC false
    OPTIONS "-mllvm -cce-aicore-dcci-before-kernel-end=false"
)
