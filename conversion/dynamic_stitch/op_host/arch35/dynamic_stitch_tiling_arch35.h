/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_stitch_tiling_arch35.h
 * \brief
 */
#ifndef __DYNAMIC_STITCH_TILING_ARCH35_H__
#define __DYNAMIC_STITCH_TILING_ARCH35_H__

#include "op_common/op_host/util/op_const_def.h"
#include <vector>
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base_class.h"
#include "../../op_kernel/arch35/dynamic_stitch_tiling_def.h"
#include "platform/platform_info.h"
#include "platform/platform_ascendc.h"
#include "op_common/op_host/util/math_util.h"
#include "op_host/tiling_base_util.h"

namespace optiling {
struct DynamicStitchCompileInfo {
    uint64_t blockDim;
    uint64_t ubSize;
};

enum class SliceDivisorType : int64_t {
    SLICE_ONE = 1,
    SLICE_TWO = 2,
    SLICE_FOUR = 4,
    SLICE_EIGHT = 8,
    SLICE_SIXTEEN = 16
};

class DynamicStitchTilingClass : public Ops::Base::TilingBaseClass {
public:
    explicit DynamicStitchTilingClass(gert::TilingContext* context) : Ops::Base::TilingBaseClass(context) {}

    void Reset(gert::TilingContext* context) override { Ops::Base::TilingBaseClass::Reset(context); }

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override
    {
        auto platform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        return Ops::Base::IsRegbaseSocVersion(context_) || platform.GetCurNpuArch() == Ops::Base::DAV_9201 ||
               platform.GetCurNpuArch() == Ops::Base::DAV_9202;
    }
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

private:
    // Private method for check and get shape attrs info
    ge::graphStatus CheckAndGetParam();
    ge::graphStatus CheckAndGetIndiceInputList();
    ge::graphStatus CheckAndGetXInputList();
    ge::graphStatus CheckAndGetOutput();
    ge::graphStatus CheckAttr() const;
    ge::graphStatus CheckShapeAllNonNeg(const gert::Shape& shape) const;
    ge::graphStatus CheckAndGetSliceSize();

    // Private method for handle slice shape
    std::vector<int64_t> GetSliceShapeFromIndiceAndXShape(const gert::Shape& indiceShape,
                                                          const gert::Shape& xShape) const;
    bool IsTwoSliceShapeEqual(const std::vector<int64_t>& sliceShape1, const std::vector<int64_t>& sliceShape2) const;

    // Other private method for tiling
    void AssignDataToEachCore();
    void ClassifySliceType();
    void PrintTiling() const;
    bool IsBigSliceSize() const;

    ge::DataType dataType_ = ge::DT_UNDEFINED;
    int64_t clrBlockNum_{0};
    int64_t clrBlockWsSize_{0};
    int64_t clrTailBlockWsSize_{0};
    int64_t writeBackBlockNum_{0};
    int64_t writeBackBlockSize_{0};
    int64_t writeBackTailBlockSize_{0};
    int64_t usedCoreNum_{0};
    int64_t remCoreNum_{0}; // 商+1 的核数（totalTensorSum_ % usedCoreNum_）
    int64_t blockFactor_{0};
    int64_t tailBlockFactor_{0};
    int64_t maxIndex_{0};
    int64_t sliceSize_{0};
    std::vector<int64_t> sliceShape_;
    SliceDivisorType sliceType_ = SliceDivisorType::SLICE_ONE;
    int64_t indicesBufferSize_{0};
    int32_t ubFactor_{0};
    int64_t ubLoopTimes_{0};
    int32_t ubTailFactor_{0};
    int64_t totalTensorSum_{0};
    int64_t totalTensorCnt_{0};
    int64_t indicesStartOffset_[MAX_CORE_CONT] = {0};
    uint16_t tensorStartList_[MAX_CORE_CONT] = {0};
    uint16_t tensorEndList_[MAX_CORE_CONT] = {0};
    int64_t tensorStartOffsetList_[MAX_CORE_CONT] = {0};
    int64_t tensorEndOffsetList_[MAX_CORE_CONT] = {0};
    int64_t tensorCntList_[MAX_LIST_TENSOR_CNT] = {0};
    int64_t tensorCumsumList_[MAX_LIST_TENSOR_CNT + 1] = {0};
    DynamicStitchTilingData* tilingData_{nullptr};
};

} // namespace optiling

#endif // __DYNAMIC_STITCH_TILING_ARCH35_H__
