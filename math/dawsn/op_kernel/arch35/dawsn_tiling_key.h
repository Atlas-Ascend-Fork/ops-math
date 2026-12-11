/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DAWSN_TILING_KEY_H
#define DAWSN_TILING_KEY_H

// Dawsn 仅有 1 个 TilingKey：纯逐元素一元算子，dtype 差异通过 kernel 模板参数
// <T>（由构建系统按输入 dtype 生成的 DTYPE_X 宏实例化）在 VF 内部分发，
// 不以 TilingKey 区分（KERNEL-6：ASCENDC_TPL_ARGS_DECL 禁止声明算子运算 dtype，
// dtype 差异应整型编码；同仓惯例 spence 无 tiling_key、fresnel_sin 为空实现）。

#endif // DAWSN_TILING_KEY_H
