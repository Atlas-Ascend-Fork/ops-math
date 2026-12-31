/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REDUCE_ANY_TILING_ARCH35_H
#define REDUCE_ANY_TILING_ARCH35_H

#include <algorithm>
#include <string>
#include <utility>
#include <vector>
#include "atvoss/reduce/reduce_tiling.h"
#include "log/log.h"

namespace NsReduceAny {
// Validate, normalize, and deduplicate fallback axes per operator contract.
template <typename Scheduler>
inline ge::graphStatus DoTiling(gert::TilingContext* context, Ops::Base::ReduceOpInputParam& input,
                                Ops::Base::ReduceTilingKey& key, Scheduler schedule)
{
    const int64_t rank = input.shape.empty() ? 1 : static_cast<int64_t>(input.shape.size());
    std::vector<int64_t> uniqueAxes;
    uniqueAxes.reserve(input.axes.size());
    for (const auto rawAxis : input.axes) {
        if (rawAxis < -rank || rawAxis >= rank) {
            const std::string reason = "The reduction axis must be in [" + std::to_string(-rank) + ", " +
                                       std::to_string(rank - 1) + "].";
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "axes", std::to_string(rawAxis).c_str(),
                                                  reason.c_str());
            return ge::GRAPH_FAILED;
        }
        const int64_t axis = rawAxis < 0 ? rawAxis + rank : rawAxis;
        if (std::find(uniqueAxes.begin(), uniqueAxes.end(), axis) == uniqueAxes.end()) {
            uniqueAxes.push_back(axis);
        }
    }
    input.axes = std::move(uniqueAxes);
    const auto status = schedule(context, input, key);
    if (status == ge::GRAPH_FAILED) {
        const std::string reason = "stage=DoTiling callee=Tiling4ReduceOp failed; status=" +
                                   std::to_string(static_cast<int32_t>(status)) +
                                   ", inputRank=" + std::to_string(input.shape.size()) +
                                   ", axesCount=" + std::to_string(input.axes.size()) + ".";
        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{context->GetNodeName(), reason.c_str()}));
    }
    return status;
}

} // namespace NsReduceAny

#endif
