# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# ASC tiling 按 arch 目录隔离：arch22 一份同时服务 910b/910_93/310p；
# 950（dav_3510）为 cannbotdsl 实现，不参与 tiling 目录配对，不编译 ASC tiling
# aclnn 的 L0/L2 在 op_api 下手写，DSL 只生成 tiling/binding
set(SUPPORT_COMPUTE_UNIT "ascend910b" "ascend310p")
set(SUPPORT_TILING_DIR "arch22" "arch22")
add_all_modules_sources(OPTYPE add_lora ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR})
