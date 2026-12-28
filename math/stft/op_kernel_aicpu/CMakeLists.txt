# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if(NEED_COMPILE_OPS AND NOT "stft" IN_LIST NEED_COMPILE_OPS)
    return()
endif()

if(NOT ENABLE_CUSTOM AND NOT AICPU_BUILTIN_PACKAGE_FORCE_ALL AND NOT "stft=ON" IN_LIST AICPU_BUILTIN_PACKAGE_MANIFEST)
    return()
endif()

set_property(GLOBAL APPEND PROPERTY AICPU_OPDEF_FILES ${CMAKE_CURRENT_SOURCE_DIR}/stft_aicpu_def.cpp)
if(NOT DISABLE_AICPU)
    if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
        add_aicpu_cust_kernel_modules(stft "${CMAKE_CURRENT_SOURCE_DIR}/stft_aicpu.cpp")
    elseif(ENABLE_CUSTOM)
        add_aicpu_kernel_modules()
        target_sources(${OPHOST_NAME}_aicpu_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/stft_aicpu.cpp)
    endif()
endif()
