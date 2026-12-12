/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _SPACE_TO_BATCH_ND_TILING_KEY_H_
#define _SPACE_TO_BATCH_ND_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

constexpr int SPACE_TO_BATCH_ND_SIMT_KEY = 10;
constexpr int SPACE_TO_BATCH_ND_COLLAPSED_SIMT_KEY = 11;
constexpr int SPACE_TO_BATCH_ND_PACKED_SIMT_KEY = 12;
constexpr int SPACE_TO_BATCH_ND_SIMT_512_KEY = 13;
constexpr int SPACE_TO_BATCH_ND_STRIDED_DMA_KEY = 14;
constexpr int SPACE_TO_BATCH_ND_WIDTH_GATHER_KEY = 15;
constexpr int SPACE_TO_BATCH_ND_WIDTH_REUSE_KEY = 16;
constexpr uint32_t SPACE_TO_BATCH_ND_MAX_PACKET_BYTES = 16;

ASCENDC_TPL_ARGS_DECL(SpaceToBatchND, ASCENDC_TPL_UINT_DECL(tilingKey, 16, ASCENDC_TPL_UI_RANGE, 1, 1, 16), );

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(tilingKey, ASCENDC_TPL_UI_RANGE, 1, 1, 16), ), );

#endif
