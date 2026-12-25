# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 设置算子定义时支持的芯片类型
set(SUPPORT_COMPUTE_UNIT "ascend310p" "ascend910_93" "ascend910b" "dav_3510" "mc62" "dav_9201" "dav_9202" "kirinx90" "kirin9030" "ascend5162")
# 设置每种芯片类型对应的tiling文件目录，即采用op_host目录下哪个文件夹下的tiling文件编译
set(SUPPORT_TILING_DIR "arch22" "arch22" "arch22" "arch35" "arch35" "arch35" "arch35" "arch31" "arch31" "arch35")
add_all_modules_sources(OPTYPE strided_slice ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE HOSTCPU TRUE)

# framework UT 会编译 framework/npu_indexing_onnx_plugin.cpp, 其中 include
# op_graph/strided_slice_proto.h, 该头文件引用 common/inc/op_host 下的
# op_const_def_math.h; 在算子本地给 framework UT 目标加该路径。
if(TARGET ${OP_FRAMEWORK_MODULE_NAME}_cases_obj)
    target_include_directories(${OP_FRAMEWORK_MODULE_NAME}_cases_obj
        PRIVATE ${OPS_MATH_DIR}/common/inc/op_host)
endif()

get_npu_arch_by_soc_version("${ASCEND_COMPUTE_UNIT}" STRIDED_SLICE_UT_NPU_ARCH)
if("${STRIDED_SLICE_UT_NPU_ARCH}" STREQUAL "dav_3510" AND TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
    target_compile_definitions(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE BUILD_NPU_ARCH=${STRIDED_SLICE_UT_NPU_ARCH})
endif()

add_kernel_sources(
    KERNEL_SRC strided_slice_apt.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
    AUTO_SYNC false
    OPTIONS "-mllvm -cce-aicore-dcci-before-kernel-end=false"
)
