/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file histogram_v2_tiling_common.h
 * \brief Common (arch-neutral) tiling declarations of HistogramV2.
 */
#ifndef MATH_HISTOGRAM_V2_TILING_COMMON_H
#define MATH_HISTOGRAM_V2_TILING_COMMON_H
#include "op_common/op_host/util/op_const_def.h"
#include "platform/platform_ascendc.h"
#include "op_host/tiling_base_class.h"

namespace optiling {

// Tiling data is declared per arch so that a package only registers the struct of its own
// generation: arch22 (MemBase) uses the macro-defined HistogramV2TilingData in
// arch22/histogram_v2_tiling_arch22.h; arch35 uses the pure-struct HistogramV2SimtTilingData (see
// op_kernel/arch35/histogram_v2_tiling_data.h) with a template-parameter tiling key (schId, see
// op_kernel/arch35/histogram_v2_tiling_key.h).

struct HistogramV2CompileInfo {
    int32_t totalCoreNum = 0;
    uint64_t ubSizePlatForm = 0;
    int64_t sysWorkspaceSize = 0;
    NpuArch npuArch = Ops::Base::DAV_2201;
};

class HistogramV2BaseClass : public Ops::Base::TilingBaseClass {
public:
    explicit HistogramV2BaseClass(gert::TilingContext* context) : Ops::Base::TilingBaseClass(context) {}

    void Reset(gert::TilingContext* context) override { TilingBaseClass::Reset(context); }

protected:
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus DoLibApiTiling() override;

    NpuArch npuArch = Ops::Base::DAV_2201;
};
} // namespace optiling
#endif // MATH_HISTOGRAM_V2_TILING_COMMON_H
