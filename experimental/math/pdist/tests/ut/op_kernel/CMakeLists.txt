# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend910b")
    list(FIND ASCEND_OP_NAME "pdist" PDIST_OP_IDX)
    if ("${ASCEND_OP_NAME}" STREQUAL "" OR NOT PDIST_OP_IDX EQUAL -1)
        set(PDIST_UT_SOC "Ascend910B1")
        add_library(pdist_${PDIST_UT_SOC}_cases_obj OBJECT
            ${CMAKE_CURRENT_SOURCE_DIR}/pdist_kernel_ut_entry.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/test_pdist.cpp)
        target_compile_options(pdist_${PDIST_UT_SOC}_cases_obj
            PRIVATE -g -DPDIST_TILING_KEY_H -DUT_SOC_VERSION="${PDIST_UT_SOC}")
        target_include_directories(pdist_${PDIST_UT_SOC}_cases_obj
            PRIVATE
                ${GTEST_INCLUDE}
                ${ASCEND_DIR}/include
                ${ASCEND_DIR}/pkg_inc
                ${ASCEND_DIR}/include/base/context_builder
                ${PROJECT_SOURCE_DIR}/tests/ut/op_kernel
                ${PROJECT_SOURCE_DIR}/tests/ut/common
                ${OP_TILING_INCLUDE}
                ${dlog_MATH_INCLUDE_DIR}
                ${ASCEND_DIR}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/
                ${ASCEND_DIR}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/impl/basic_api/
                ${ASCEND_DIR}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/
                ${ASCEND_DIR}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/basic_api/)
        target_link_libraries(pdist_${PDIST_UT_SOC}_cases_obj
            PRIVATE $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
                    tikicpulib::${PDIST_UT_SOC} GTest::gtest)

        if (NOT TARGET ${OP_KERNEL_MODULE_NAME}_${PDIST_UT_SOC}_cases_obj)
            add_library(${OP_KERNEL_MODULE_NAME}_${PDIST_UT_SOC}_cases_obj OBJECT
                $<TARGET_OBJECTS:pdist_${PDIST_UT_SOC}_cases_obj>)
        else()
            target_sources(${OP_KERNEL_MODULE_NAME}_${PDIST_UT_SOC}_cases_obj
                PRIVATE $<TARGET_OBJECTS:pdist_${PDIST_UT_SOC}_cases_obj>)
        endif()
        target_link_libraries(${OP_KERNEL_MODULE_NAME}_${PDIST_UT_SOC}_cases_obj
            PRIVATE $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
                    $<TARGET_OBJECTS:pdist_${PDIST_UT_SOC}_cases_obj>)

        list(FIND fastOpTestSocVersions "${PDIST_UT_SOC}" PDIST_SOC_IDX)
        if (PDIST_SOC_IDX EQUAL -1)
            set(fastOpTestSocVersions ${fastOpTestSocVersions} ${PDIST_UT_SOC}
                CACHE STRING "fastOp Test SocVersions" FORCE)
        endif()
    endif()
endif()
