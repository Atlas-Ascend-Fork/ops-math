/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Operator definition for Conv1dLongKDeterministic.
 *
 * A k-tap, stride-1, 1D convolution whose reduction length K = k * C_in is
 * large, computed with a **bitwise-deterministic** fp32 reduction:
 *
 *   acc[t, co] = sum_{tap=0..k-1} sum_{ci=0..C_in-1}
 *                  x[t + tap - pad, ci] * w[tap*C_in + ci, co]
 *
 * The output is the raw **fp32 accumulator** acc[T, C_out]. The bias + fp16
 * rounding is a small epilogue the caller composes, which
 * lets that epilogue stay in fp32 and round exactly once.
 *
 * Inputs:
 *   x       [T, C_in]        float16   (rows read out of range are zero)
 *   weight  [k*C_in, C_out]  float16   (tap-major)
 *   bias    [C_out]          float     (epilogue input; this kernel ignores it,
 *                                       but it is declared for the composed op)
 *
 * Output:
 *   acc     [T, C_out]       float32   (fp32 accumulator)
 *
 * Attributes:
 *   pad     int   (default 0)  symmetric zero padding on both sides
 *   bias_present bool (default true)  consumed by the composed epilogue
 *
 * Why "deterministic": the reduction K = taps*C_in runs as ``taps`` tap GEMMs
 * in strictly increasing tap order into one fp32 accumulator, with rows
 * partitioned so each output element has a single writer. The result is
 * bit-identical for any tiling, block size, or core count.
 */

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace ops {

class Conv1dLongKDeterministic : public OpDef {
public:
    explicit Conv1dLongKDeterministic(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bias")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("acc")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("pad").AttrType(OPTIONAL).Int(0);
        this->Attr("bias_present").AttrType(OPTIONAL).Bool(true);

        OpAICoreConfig aicConfig;
        aicConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false);
        this->AICore().AddConfig("ascend910b", aicConfig);
        this->AICore().AddConfig("ascend910_93", aicConfig);
    }
};

OP_ADD(Conv1dLongKDeterministic);

} // namespace ops

// InferShape lives in op_host/conv1d_long_k_deterministic_infershape.cpp and InferDataType lives in
// op_graph/conv1d_long_k_deterministic_graph_infer.cpp: op_graph is the mandated location for the
// graph-mode dtype inference (see docs/zh/develop/aicore_develop_guide.md and
// docs/zh/develop/graph_develop_guide.md); one registration each.
