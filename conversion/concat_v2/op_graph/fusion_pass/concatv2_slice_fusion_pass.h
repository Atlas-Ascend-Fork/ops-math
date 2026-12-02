/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file concatv2_slice_fusion_pass.h
 * \brief ConcatV2 + 2-Slice bypass fusion pass
 */

#ifndef OPS_MATH_CONVERSION_CONCAT_V2_OP_GRAPH_FUSION_PASS_CONCATV2_SLICE_FUSION_PASS_H_
#define OPS_MATH_CONVERSION_CONCAT_V2_OP_GRAPH_FUSION_PASS_CONCATV2_SLICE_FUSION_PASS_H_

#include "ge/fusion/pass/fusion_base_pass.h"

namespace ops {
using namespace ge;
using namespace ge::fusion;

/**
 * @brief Remove the redundant ConcatV2 + 2-Slice "concat-then-split" structure.
 * @details Matches a ConcatV2 whose single output is consumed by exactly two Slice nodes
 *          that split the concatenated tensor back into the original inputs: one Slice
 *          with all-zero offsets taking the head (ConcatV2 input 0) and the other taking
 *          the tail (ConcatV2 input 1, offsets + size == concat output dims). On a hit
 *          all three nodes are deleted and each ConcatV2 data input is wired directly to
 *          the consumers of its corresponding Slice output.
 *          Migrated from the canndev built-in pass ASliceConcatV2FusionPass
 *          (concatv2_slice_fusion_pass.cc); guards and rewiring keep 1:1 parity.
 *          Route: graph_base_pass / FusionBasePass (ConcatV2 has a dynamic input, which
 *          pattern matching cannot express; deletion with pass-through edges is a local
 *          edge rewrite). Shape guards need the post-InferShape descs, matching the
 *          legacy BUILT_IN_GRAPH_PASS timing, so the fallback stage is kAfterInferShape.
 *          The class name equals the built-in pass name: on a GE runtime >= 9.0.0 the
 *          pass registers at kCompatibleInherited to take over the built-in
 *          ASliceConcatV2FusionPass; on runtimes where the built-in rule was taken
 *          offline (removed from the FE fusion list), the name is re-registered into
 *          the FE list by the STUB_REG_PASS entry in
 *          common/src/op_graph/fusion_pass_common.cpp. On older runtimes Run defers to
 *          the built-in pass.
 */
class __attribute__((visibility("default"))) ASliceConcatV2FusionPass : public FusionBasePass {
public:
    Status Run(GraphPtr& graph, CustomPassContext& passContext) override;
};

} // namespace ops

#endif // OPS_MATH_CONVERSION_CONCAT_V2_OP_GRAPH_FUSION_PASS_CONCATV2_SLICE_FUSION_PASS_H_
