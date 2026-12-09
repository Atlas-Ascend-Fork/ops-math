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
 * Operator definition for SnakeBeta.
 *
 * A periodic activation used in neural audio codecs (BigVGAN, SoundStream,
 * DAC, and VAE-based audio tokenizers):
 *
 *   y[b, c, t] = x[b, c, t] + inv_beta[c] * sin(alpha[c] * x[b, c, t])^2
 *
 * SnakeBeta parameterises the frequency as `alpha` and the amplitude as the
 * reciprocal of `beta` (so the learned parameter is `inv_beta = 1/beta`).
 *
 * Inputs:
 *   x         [B, C, T]   float16   (channel-major time series)
 *   alpha     [C]         float     (per-channel frequency, folded = exp(log_alpha))
 *   inv_beta  [C]         float     (per-channel 1/beta, folded = 1/(exp(log_beta)+eps))
 *
 * Output:
 *   y         [B, C, T]   float16
 *
 * All arithmetic is fp32; the result is rounded to fp16 exactly once on the
 * way out.
 */

#include "register/op_def_registry.h"

namespace ops {

class SnakeBeta : public OpDef {
public:
    explicit SnakeBeta(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("alpha")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("inv_beta")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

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

OP_ADD(SnakeBeta);

} // namespace ops

// InferShape lives in op_host/snake_beta_infershape.cpp and InferDataType lives in
// op_graph/snake_beta_graph_infer.cpp: op_graph is the mandated location for the graph-mode dtype
// inference (see docs/zh/develop/aicore_develop_guide.md and docs/zh/develop/graph_develop_guide.md);
// one registration each.
