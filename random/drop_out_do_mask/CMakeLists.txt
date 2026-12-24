# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------

# 设置算子定义时支持的芯片类型
set(SUPPORT_COMPUTE_UNIT "ascend310p" "ascend910_93" "ascend910b" "DAV_3510" "DAV_9201" "DAV_9202")
# 设置每种芯片类型对应的 tiling 文件目录 (op_host 下的子目录名)
# A6 (DAV_9201/DAV_9202) tiling 改动量小，通过 IsDv121 架构隔离，与 A5 共用 arch35 目录
set(SUPPORT_TILING_DIR "arch22" "arch22" "arch22" "arch35" "arch35" "arch35")
# 编译配置
add_all_modules_sources(OPTYPE drop_out_do_mask ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DEPENDENCIES random_common
    DISABLE_IN_OPP TRUE)  # 关键：只用于子包构建

add_kernel_sources(
    KERNEL_SRC drop_out_do_mask_apt.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
    AUTO_SYNC false
    OPTIONS "-mllvm -cce-aicore-dcci-before-kernel-end=false"
)
