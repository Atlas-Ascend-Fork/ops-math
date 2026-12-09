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
 * Tiling for Conv1dLongKDeterministic (tap-split Cube GEMM, fp32 accumulator).
 *
 *   acc[T, C_out] = sum_tap xWindow @ w[tap]     (fp32 out)
 *
 * Each tap is one Cube GEMM [M, C_in] @ [C_in, C_out]; the reduction K =
 * taps*C_in runs as ``taps`` GEMMs in fixed tap order into a single fp32
 * accumulator. This module only sets up the cube tiling for the per-tap GEMM
 * (M = T output rows, N = C_out, K = C_in) and the M/N tile grid.
 *
 * N is kept whole when small (out-channel counts are typically 32-512): the
 * default multi-core splitter collapses baseN when N is narrow and drops
 * throughput, so all cores are placed on the M axis instead.
 *
 * Determinism: rows are partitioned so each (row, col) has one writer and the
 * tap loop runs in strictly increasing order; the fp32 accumulation order is
 * therefore independent of blockDim/tiling.
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "tiling/matmul/matmul_tiling.h"
#include "../../op_kernel/conv1d_long_k_deterministic_tiling_data.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Conv1dLongKDeterministicTilingDataDef)
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTiling);
TILING_DATA_FIELD_DEF(int32_t, tokens);
TILING_DATA_FIELD_DEF(int32_t, inChannels);
TILING_DATA_FIELD_DEF(int32_t, outChannels);
TILING_DATA_FIELD_DEF(int32_t, taps);
TILING_DATA_FIELD_DEF(int32_t, pad);
TILING_DATA_FIELD_DEF(int32_t, blockDim);
TILING_DATA_FIELD_DEF(int32_t, mTotalCnt);
TILING_DATA_FIELD_DEF(int32_t, nTotalCnt);
TILING_DATA_FIELD_DEF(int32_t, mBaseTail);
TILING_DATA_FIELD_DEF(int32_t, nBaseTail);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(Conv1dLongKDeterministic, Conv1dLongKDeterministicTilingDataDef)

} // namespace optiling

struct Conv1dLongKDeterministicCompileInfo {};

static ge::graphStatus TilingParseForConv1dLongKDeterministic([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

namespace {

using namespace gert;

// Rows per core baseline (2 * baseM(128)); keeps the cube pipeline fed.
constexpr int32_t kBaseM = 256;
// Below this N keep the whole N on one core (small-N GEMM must not split N).
constexpr int32_t kNStayWhole = 1024;

static ge::graphStatus TilingFuncConv1dLongKDeterministic(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("Conv1dLongKDeterministic", "Tiling context is null"),
                return ge::GRAPH_FAILED);

    const auto* xShape = context->GetInputShape(0);
    OP_CHECK_IF(xShape == nullptr, OP_LOGE(context, "input x shape is null"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(xShape->GetStorageShape().GetDimNum() != 2,
                OP_LOGE(context, "input x must be 2-D [T, C_in], got rank %zu", xShape->GetStorageShape().GetDimNum()),
                return ge::GRAPH_FAILED);
    const int64_t T = xShape->GetStorageShape().GetDim(0);
    const int64_t C_in = xShape->GetStorageShape().GetDim(1);
    OP_CHECK_IF(T <= 0 || C_in <= 0, OP_LOGE(context, "input x dims must be positive, got T=%ld C_in=%ld", T, C_in),
                return ge::GRAPH_FAILED);

    const auto* wShape = context->GetInputShape(1);
    OP_CHECK_IF(wShape == nullptr, OP_LOGE(context, "input weight shape is null"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(wShape->GetStorageShape().GetDimNum() != 2,
                OP_LOGE(context, "input weight must be 2-D [taps*C_in, C_out], got rank %zu",
                        wShape->GetStorageShape().GetDimNum()),
                return ge::GRAPH_FAILED);
    const int64_t wRows = wShape->GetStorageShape().GetDim(0);
    const int64_t C_out = wShape->GetStorageShape().GetDim(1);
    OP_CHECK_IF(C_out <= 0 || C_out > INT32_MAX,
                OP_LOGE(context, "output channel C_out must be in (0, INT32_MAX], got %ld", C_out),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(wRows % C_in != 0,
                OP_LOGE(context, "weight rows (%ld) must be an integer multiple of C_in (%ld)", wRows, C_in),
                return ge::GRAPH_FAILED);
    const int64_t taps = wRows / C_in;
    OP_CHECK_IF(taps <= 0 || taps > INT32_MAX,
                OP_LOGE(context, "derived taps must be in (0, INT32_MAX], got %ld", taps), return ge::GRAPH_FAILED);

    const auto* biasShape = context->GetInputShape(2);
    OP_CHECK_IF(biasShape == nullptr, OP_LOGE(context, "input bias shape is null"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        biasShape->GetStorageShape().GetDimNum() != 1,
        OP_LOGE(context, "input bias must be 1-D [C_out], got rank %zu", biasShape->GetStorageShape().GetDimNum()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        biasShape->GetStorageShape().GetDim(0) != C_out,
        OP_LOGE(context, "bias length (%ld) must equal C_out (%ld)", biasShape->GetStorageShape().GetDim(0), C_out),
        return ge::GRAPH_FAILED);

    int64_t pad = 0;
    {
        const auto* attrs = context->GetAttrs();
        if (attrs != nullptr) {
            if (const int64_t* p = attrs->GetInt(0)) {
                pad = *p;
            }
            // bias_present attr (index 1) is consumed by the epilogue, not here.
        }
    }
    OP_CHECK_IF(pad < 0 || pad > taps, OP_LOGE(context, "attr pad (%ld) must be in [0, taps(%ld)]", pad, taps),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(T > INT32_MAX || C_in > INT32_MAX, OP_LOGE(context, "T (%ld) or C_in (%ld) exceeds INT32_MAX", T, C_in),
                return ge::GRAPH_FAILED);

    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context, "platform info is null"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    OP_CHECK_IF(aicNum == 0, OP_LOGE(context, "AIC core number is 0"), return ge::GRAPH_FAILED);

    // Per-tap GEMM: A [T, C_in], B [C_in, C_out], C fp32 [T, C_out].
    matmul_tiling::MultiCoreMatmulTiling mmTiling(ascendcPlatform);
    mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16,
                      /*isTrans=*/false);
    mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16,
                      /*isTrans=*/false);
    mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    mmTiling.SetBias(false);
    mmTiling.SetOrgShape(static_cast<int32_t>(T), static_cast<int32_t>(C_out), static_cast<int32_t>(C_in));
    mmTiling.SetShape(static_cast<int32_t>(T), static_cast<int32_t>(C_out), static_cast<int32_t>(C_in));
    mmTiling.SetBufferSpace(-1, -1, -1);
    mmTiling.SetMadType(matmul_tiling::MatrixMadType::NORMAL);

    if (C_out <= kNStayWhole) {
        int32_t mCores = static_cast<int32_t>((T + kBaseM - 1) / kBaseM);
        mCores = std::min<int32_t>(mCores, static_cast<int32_t>(aicNum));
        mCores = std::max<int32_t>(mCores, 1);
        int32_t coreM = static_cast<int32_t>((T + mCores - 1) / mCores);
        coreM = ((coreM + kBaseM - 1) / kBaseM) * kBaseM;
        mmTiling.SetDim(mCores);
        mmTiling.SetSingleShape(coreM, static_cast<int32_t>(C_out), -1);
    } else {
        mmTiling.SetDim(static_cast<int32_t>(aicNum));
    }

    AscendC::tiling::TCubeTiling cubeTiling{};
    OP_CHECK_IF(mmTiling.GetTiling(cubeTiling) == -1,
                OP_LOGE(context, "matmul GetTiling failed for M=%ld N=%ld K=%ld", T, C_out, C_in),
                return ge::GRAPH_FAILED);

    const int32_t singleCoreM = cubeTiling.singleCoreM;
    const int32_t singleCoreN = cubeTiling.singleCoreN;
    const int32_t usedCoreNum = cubeTiling.usedCoreNum;
    OP_CHECK_IF(singleCoreM <= 0 || singleCoreN <= 0 || usedCoreNum <= 0,
                OP_LOGE(context, "invalid cube tiling: singleCoreM=%d singleCoreN=%d usedCoreNum=%d", singleCoreM,
                        singleCoreN, usedCoreNum),
                return ge::GRAPH_FAILED);

    const int32_t mTotalCnt = static_cast<int32_t>((T + singleCoreM - 1) / singleCoreM);
    const int32_t nTotalCnt = static_cast<int32_t>((C_out + singleCoreN - 1) / singleCoreN);
    const int32_t mBaseTail = static_cast<int32_t>(T - (mTotalCnt - 1) * singleCoreM);
    const int32_t nBaseTail = static_cast<int32_t>(C_out - (nTotalCnt - 1) * singleCoreN);

    auto* rawTd = context->GetRawTilingData();
    OP_CHECK_IF(rawTd == nullptr, OP_LOGE(context, "raw tiling data is null"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(rawTd->GetCapacity() < sizeof(Conv1dLongKDeterministicTilingData),
                OP_LOGE(context, "tiling data capacity (%zu) is smaller than required (%zu)", rawTd->GetCapacity(),
                        sizeof(Conv1dLongKDeterministicTilingData)),
                return ge::GRAPH_FAILED);
    Conv1dLongKDeterministicTilingData td{};
    td.cubeTiling = cubeTiling;
    td.tokens = static_cast<int32_t>(T);
    td.inChannels = static_cast<int32_t>(C_in);
    td.outChannels = static_cast<int32_t>(C_out);
    td.taps = static_cast<int32_t>(taps);
    td.pad = static_cast<int32_t>(pad);
    td.blockDim = static_cast<int32_t>(usedCoreNum);
    td.mTotalCnt = mTotalCnt;
    td.nTotalCnt = nTotalCnt;
    td.mBaseTail = mBaseTail;
    td.nBaseTail = nBaseTail;
    std::memcpy(rawTd->GetData(), &td, sizeof(Conv1dLongKDeterministicTilingData));
    rawTd->SetDataSize(sizeof(Conv1dLongKDeterministicTilingData));

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        ws[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    }

    return ge::GRAPH_SUCCESS;
}

} // anonymous namespace

IMPL_OP_OPTILING(Conv1dLongKDeterministic)
    .Tiling(TilingFuncConv1dLongKDeterministic)
    .TilingParse<Conv1dLongKDeterministicCompileInfo>(TilingParseForConv1dLongKDeterministic);
