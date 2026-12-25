# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

set(SUPPORT_COMPUTE_UNIT "ascend310b" "ascend310p" "ascend910" "ascend910_93" "ascend910b" "kirin9030" "kirinx90" "dav_3510" "dav_9201" "dav_9202")
set(SUPPORT_TILING_DIR "arch22" "arch22" "arch22" "arch22" "arch22" "arch22" "arch22" "arch35" "arch35" "arch35")
add_all_modules_sources(OPTYPE diag_v2 ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DEPENDENCIES diag_flat)

add_kernel_sources(
    KERNEL_SRC diag_v2_apt.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
)

add_kernel_sources(
    KERNEL_SRC diag_v2.cpp
    COMPUTE_UNITS ascend310p ascend910 ascend910_93 ascend910b kirin9030 kirinx90
)
