/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>
#include "../../op_kernel/triangular_solve_tiling_key.h"
#include "../../op_kernel/triangular_solve_tiling_data.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "triangular_solve_panel_tiling.h"
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"
#include "log/log.h"

namespace optiling {
namespace {
using namespace NsTriangularSolve;

constexpr size_t MATRIX_RANK = 2;
constexpr size_t MAX_RANK = MAX_BATCH_DIMS + MATRIX_RANK;
constexpr int64_t MAX_PANEL_WIDTH = INT32_MAX / static_cast<int64_t>(sizeof(float));
constexpr int64_t STREAMING_CORES = 53;
constexpr int64_t STREAM_ALIGNMENT = 16;
constexpr int64_t MIN_PAIR_TASKS = 16;

static void ReportTriangularSolveTilingError(const gert::TilingContext* context, const std::string& reason)
{
    const char* opName = context->GetNodeName();
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

// For independent, non-transposed systems these keys determine both DMA
// lengths and batch strides before the device loads the solve flags.
static uint64_t SingleWaveKey(int64_t order, int64_t width, int32_t flags)
{
    if (flags & (FLAG_TRANSPOSE | FLAG_SHARED_A | FLAG_SHARED_B)) {
        return KEY_SINGLE_WAVE;
    }
    // For short solves returning both outputs, the key can also
    // encode the triangle and diagonal mode, avoiding a GM flag load.
    const int32_t mode = flags & (FLAG_UNITRIANGULAR | FLAG_UPPER | FLAG_COPY);
    const bool lowerUnit = mode == (FLAG_UNITRIANGULAR | FLAG_COPY);
    const bool upper = mode == (FLAG_UPPER | FLAG_COPY);
    if (flags & FLAG_PAIRED) {
        if (mode == FLAG_COPY) {
            return KEY_LOWER_PAIR;
        }
        if (lowerUnit) {
            return KEY_UNIT_PAIR;
        }
        return KEY_PAIR16;
    }
    if (order == HALF_ORDER && width == HALF_ORDER) {
        return lowerUnit ? KEY_UNIT_SQUARE32 : KEY_SQUARE32;
    }
    if (width == VECTOR_LANES) {
        if (order == HALF_ORDER && mode == FLAG_COPY) {
            return KEY_LOWER_HALF;
        }
        if (order == HALF_ORDER && upper) {
            return KEY_UPPER_HALF;
        }
        if (order == HALF_ORDER) {
            return KEY_HALF_PANEL;
        }
        if (order == FULL_ORDER && lowerUnit) {
            return KEY_UNIT_SQUARE64;
        }
        if (order == FULL_ORDER) {
            return KEY_SQUARE64;
        }
    }
    if (width == PANEL_WIDTH) {
        if (order == FULL_ORDER) {
            return KEY_DOUBLE_PANEL;
        }
        if (order == MAX_DENSE_ORDER) {
            return KEY_SQUARE128;
        }
    }
    return KEY_SINGLE_WAVE;
}

struct SolvePlan {
    int64_t order = 0;
    int64_t width = 0;
    int64_t batches = 1;
    int64_t batchDims[MAX_BATCH_DIMS] = {};
    int64_t tasks = 0;
    int64_t blockDim = 1;
    int32_t flags = 0;
    uint64_t key = KEY_STREAM;
    uint64_t l2Size = 0;
};

static bool CheckRank(const gert::TilingContext* context, const char* name, size_t rank, size_t expected = 0)
{
    if (rank < MATRIX_RANK || rank > MAX_RANK || (expected != 0 && rank != expected)) {
        const std::string reason = expected == 0 ? "Rank must be between 2 and 8" :
                                                   "Rank must equal the broadcast rank " + std::to_string(expected);
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), name, std::to_string(rank).c_str(),
                                                 reason.c_str());
        return false;
    }
    return true;
}

static bool CheckMatrix(const gert::TilingContext* context, const char* name, const gert::Shape& shape, int64_t rows,
                        int64_t cols)
{
    const auto rank = shape.GetDimNum();
    if (shape.GetDim(rank - MATRIX_RANK) != rows || shape.GetDim(rank - 1) != cols) {
        const auto reason = "Expected trailing dimensions (" + std::to_string(rows) + ", " + std::to_string(cols) +
                            ") for the order and width specified by b";
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), name, Ops::Base::ToString(shape).c_str(),
                                              reason.c_str());
        return false;
    }
    return true;
}

static bool CheckBatches(const gert::TilingContext* context, const gert::Shape& a, const gert::Shape& b,
                         const gert::Shape& x, const gert::Shape& m, SolvePlan& plan)
{
    const size_t aAxes = a.GetDimNum() - MATRIX_RANK;
    const size_t bAxes = b.GetDimNum() - MATRIX_RANK;
    const size_t axes = x.GetDimNum() - MATRIX_RANK;
    int32_t expandA = 0;
    int32_t expandB = 0;
    bool sharedA = true;
    bool sharedB = true;
    // Store innermost axes first for decoding a flattened batch index.
    for (size_t i = 0; i < axes; ++i) {
        const size_t axis = axes - 1 - i;
        const int64_t aDim = i < aAxes ? a.GetDim(aAxes - 1 - i) : 1;
        const int64_t bDim = i < bAxes ? b.GetDim(bAxes - 1 - i) : 1;
        const int64_t dim = x.GetDim(axis);
        if (dim < 0 || (aDim != bDim && aDim != 1 && bDim != 1) || dim != (aDim == 1 ? bDim : aDim)) {
            const auto actual = std::to_string(aDim) + ", " + std::to_string(bDim) + ", " + std::to_string(dim);
            const auto reason = "At batch axis " + std::to_string(axis) +
                                " dimensions must be nonnegative and x must equal the broadcast of a and b";
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "a, b, x", actual.c_str(), reason.c_str());
            return false;
        }
        if ((plan.flags & FLAG_COPY) && m.GetDim(axis) != dim) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "x, m",
                                                   (Ops::Base::ToString(x) + ", " + Ops::Base::ToString(m)).c_str(),
                                                   "Both outputs must have identical batch dimensions");
            return false;
        }
        if (dim != 0 && plan.batches > INT64_MAX / dim) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x", Ops::Base::ToString(x).c_str(),
                                                  "The product of batch dimensions must fit in int64");
            return false;
        }
        plan.batchDims[i] = dim;
        plan.batches *= dim;
        sharedA = sharedA && aDim == 1;
        sharedB = sharedB && bDim == 1;
        if (aDim != dim) {
            expandA |= 1 << i;
        }
        if (bDim != dim) {
            expandB |= 1 << i;
        }
    }
    if (expandA != 0) {
        plan.flags |= sharedA ? FLAG_SHARED_A : (expandA << EXPAND_A);
    }
    if (expandB != 0) {
        plan.flags |= sharedB ? FLAG_SHARED_B : (expandB << EXPAND_B);
    }
    return true;
}

static bool CheckShapes(const gert::TilingContext* context, ge::DataType dtype, SolvePlan& plan)
{
    const auto& a = context->GetInputShape(0)->GetStorageShape();
    const auto& b = context->GetInputShape(1)->GetStorageShape();
    const auto& x = context->GetOutputShape(0)->GetStorageShape();
    const auto& m = context->GetOutputShape(1)->GetStorageShape();
    const size_t rank = std::max(a.GetDimNum(), b.GetDimNum());
    if (!CheckRank(context, "a", a.GetDimNum()) || !CheckRank(context, "b", b.GetDimNum()) ||
        !CheckRank(context, "x", x.GetDimNum(), rank)) {
        return false;
    }
    plan.order = b.GetDim(b.GetDimNum() - MATRIX_RANK);
    plan.width = b.GetDim(b.GetDimNum() - 1);
    if (plan.order < 0 || plan.width < 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "b", Ops::Base::ToString(b).c_str(),
                                              "Matrix order and width must be nonnegative");
        return false;
    }
    if (dtype == ge::DT_BF16 && (plan.order > MAX_PANEL_ORDER || plan.width > MAX_PANEL_WIDTH)) {
        const auto reason = "BF16 requires order <= " + std::to_string(MAX_PANEL_ORDER) +
                            " and width <= " + std::to_string(MAX_PANEL_WIDTH);
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "b", Ops::Base::ToString(b).c_str(),
                                              reason.c_str());
        return false;
    }
    if (!CheckMatrix(context, "a", a, plan.order, plan.order) ||
        !CheckMatrix(context, "x", x, plan.order, plan.width)) {
        return false;
    }
    // The ACLNN launcher passes exactly {1} when the matrix output is omitted or copied separately.
    if (m.GetDimNum() != 1 || m.GetDim(0) != 1) {
        if (!CheckRank(context, "m", m.GetDimNum(), rank) || !CheckMatrix(context, "m", m, plan.order, plan.order)) {
            return false;
        }
        plan.flags |= FLAG_COPY;
    }
    return CheckBatches(context, a, b, x, m, plan);
}

static bool CheckSizes(const gert::TilingContext* context, ge::DataType dtype, SolvePlan& plan)
{
    const int64_t elementBytes = dtype == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
    auto multiply = [](int64_t lhs, int64_t rhs, int64_t& product) {
        if (lhs < 0 || rhs < 0 || (lhs != 0 && rhs > INT64_MAX / lhs)) {
            return false;
        }
        product = lhs * rhs;
        return true;
    };
    int64_t matrixElements = 0;
    int64_t totalMatrixElements = 0;
    int64_t matrixBytes = 0;
    if ((plan.batches > 0 && plan.order > 0 &&
         (!multiply(plan.order, plan.order, matrixElements) ||
          !multiply(plan.batches, matrixElements, totalMatrixElements) ||
          !multiply(totalMatrixElements, elementBytes, matrixBytes)))) {
        const auto actual = Ops::Base::ToString(context->GetOutputShape(0)->GetStorageShape());
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x", actual.c_str(),
                                              "The broadcast matrix element and byte sizes must fit in int64");
        return false;
    }

    if (plan.width == 0 || plan.batches == 0 || plan.order == 0) {
        plan.tasks = 0;
        return true;
    }

    int64_t rhsElementsPerBatch = 0;
    int64_t totalRhsElements = 0;
    int64_t rhsBytes = 0;
    const int64_t panels = 1 + (plan.width - 1) / VECTOR_LANES;
    if (!multiply(plan.order, plan.width, rhsElementsPerBatch) ||
        !multiply(plan.batches, rhsElementsPerBatch, totalRhsElements) ||
        !multiply(totalRhsElements, elementBytes, rhsBytes) || !multiply(plan.batches, panels, plan.tasks)) {
        const auto actual = Ops::Base::ToString(context->GetOutputShape(0)->GetStorageShape());
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context->GetNodeName(), "x", actual.c_str(),
            "The task count and broadcast RHS element and byte sizes must fit in int64");
        return false;
    }
    return true;
}

static int32_t ReadFlags(const gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return FLAG_UPPER;
    }
    const auto* upper = attrs->GetAttrPointer<bool>(0);
    const auto* transpose = attrs->GetAttrPointer<bool>(1);
    const auto* unit = attrs->GetAttrPointer<bool>(2);
    return ((upper == nullptr || *upper) ? FLAG_UPPER : 0) | ((transpose && *transpose) ? FLAG_TRANSPOSE : 0) |
           ((unit && *unit) ? FLAG_UNITRIANGULAR : 0);
}

static void SelectSchedule(SolvePlan& plan, ge::DataType dtype, int64_t coreNum)
{
    const int64_t order = plan.order;
    const int64_t width = plan.width;
    const int64_t batches = plan.batches;
    const int64_t panels = plan.tasks / batches;
    const int32_t mode = plan.flags & ~FLAG_COPY;
    if (order > MAX_PANEL_ORDER || width > MAX_PANEL_WIDTH) {
        const bool aligned = batches == 1 || (order * width) % STREAM_ALIGNMENT == 0;
        const bool safeMulti = aligned && (width <= VECTOR_LANES || width % STREAM_ALIGNMENT == 0);
        plan.blockDim = safeMulti ? std::min(coreNum, plan.tasks) : 1;
        return;
    }
    const bool fullPanel = order == FULL_ORDER && UseDoublePanel(width == PANEL_WIDTH, batches, panels, coreNum);
    const bool linear = width == PANEL_WIDTH && (mode & ~FLAG_UNITRIANGULAR) == 0;
    plan.key = KEY_PANEL;
    if (fullPanel) {
        plan.tasks /= PAIR_SIZE;
        plan.key = linear ? KEY_RESIDENT : KEY_GENERAL_PANEL;
        if (linear && plan.flags == FLAG_COPY && batches <= coreNum) {
            plan.key = KEY_LOWER_FULL_WAVE;
        }
    } else if (order <= MAX_DENSE_ORDER && width <= PANEL_WIDTH && (mode >> EXPAND_A) == 0) {
        // Pair independent lower systems only when both jobs fit in a single transfer.
        if (order == PAIR_ORDER && width == PAIR_ORDER && (mode & ~FLAG_UNITRIANGULAR) == 0 &&
            plan.tasks >= MIN_PAIR_TASKS && plan.tasks % PAIR_SIZE == 0) {
            plan.tasks /= PAIR_SIZE;
            plan.flags |= FLAG_PAIRED;
        }
        plan.key = plan.tasks <= coreNum ? SingleWaveKey(order, width, plan.flags) : KEY_DENSE;
    }
    plan.blockDim = std::min(coreNum, plan.tasks);
    // Limit simultaneous streams only when both outputs exceed the coefficient cache budget.
    if (fullPanel && linear && plan.flags == (FLAG_UNITRIANGULAR | FLAG_COPY) && dtype == ge::DT_FLOAT &&
        plan.l2Size != 0 && static_cast<uint64_t>(batches) > plan.l2Size / (order * order * sizeof(float))) {
        plan.blockDim = std::min(plan.blockDim, STREAMING_CORES);
    }
}

static ge::graphStatus SavePlan(gert::TilingContext* context, const SolvePlan& plan)
{
    const bool compact = plan.key == KEY_DENSE || plan.key == KEY_SINGLE_WAVE || plan.key == KEY_UNIT_SQUARE64 ||
                         (plan.key >= KEY_PAIR16 && plan.key <= KEY_UPPER_HALF);
    auto* raw = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, raw);
    const size_t required = compact ? sizeof(TriangularSolveDenseData) : sizeof(TriangularSolveTilingData);
    if (required > raw->GetCapacity()) {
        ReportTriangularSolveTilingError(context,
                                         "SavePlan: tiling data buffer capacity " + std::to_string(raw->GetCapacity()) +
                                             " is smaller than required " + std::to_string(required) + " bytes");
        return ge::GRAPH_FAILED;
    }
    if (compact) {
        auto* dense = context->GetTilingData<TriangularSolveDenseData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, dense);
        dense->tasks = plan.tasks;
        dense->order = static_cast<int32_t>(plan.order);
        dense->width = static_cast<int32_t>(plan.width);
        dense->flags = plan.flags;
    } else {
        auto* tiling = context->GetTilingData<TriangularSolveTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        tiling->batches = plan.batches;
        tiling->order = plan.order;
        tiling->width = plan.width;
        tiling->tasks = plan.tasks;
        tiling->l2Size = plan.l2Size;
        tiling->flags = plan.flags;
        for (int32_t i = 0; i < MAX_BATCH_DIMS; ++i) {
            tiling->batchDims[i] = plan.batchDims[i];
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4TriangularSolve(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }

static ge::graphStatus Tiling4TriangularSolve(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(0));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(1));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetOutputShape(0));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetOutputShape(1));
    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto dtype = inputDesc->GetDataType();
    const auto* rhsDesc = context->GetInputDesc(1);
    const auto* solutionDesc = context->GetOutputDesc(0);
    const auto* copyDesc = context->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, rhsDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, solutionDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, copyDesc);
    if ((dtype != ge::DT_FLOAT && dtype != ge::DT_BF16) || dtype != rhsDesc->GetDataType() ||
        dtype != solutionDesc->GetDataType() || dtype != copyDesc->GetDataType()) {
        const auto types = Ops::Base::ToString(dtype) + ", " + Ops::Base::ToString(rhsDesc->GetDataType()) + ", " +
                           Ops::Base::ToString(solutionDesc->GetDataType()) + ", " +
                           Ops::Base::ToString(copyDesc->GetDataType());
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "a, b, x, m", types.c_str(),
                                               "All tensors must have the same FLOAT or BF16 type");
        return ge::GRAPH_FAILED;
    }
    SolvePlan plan;
    if (!CheckShapes(context, dtype, plan)) {
        return ge::GRAPH_FAILED;
    }
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t coreNum = platform.GetCoreNumAiv();
    if (coreNum <= 0) {
        ReportTriangularSolveTilingError(context, "Tiling4TriangularSolve: platform GetCoreNumAiv() returned " +
                                                      std::to_string(coreNum) + ", expected > 0");
        return ge::GRAPH_FAILED;
    }
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, plan.l2Size);
    plan.flags |= ReadFlags(context);
    if (plan.batches > 0 && plan.order > 0) {
        if (!CheckSizes(context, dtype, plan)) {
            return ge::GRAPH_FAILED;
        }
        if (plan.width > 0) {
            SelectSchedule(plan, dtype, coreNum);
        }
    }
    const auto blockDim = static_cast<uint32_t>(plan.blockDim);
    const auto blockStatus = context->SetBlockDim(blockDim);
    if (blockStatus != ge::GRAPH_SUCCESS) {
        ReportTriangularSolveTilingError(context, "Tiling4TriangularSolve: SetBlockDim(" + std::to_string(blockDim) +
                                                      ") failed with status " +
                                                      std::to_string(static_cast<uint32_t>(blockStatus)));
        return ge::GRAPH_FAILED;
    }
    const uint64_t key = GET_TPL_TILING_KEY(plan.key);
    const auto keyStatus = context->SetTilingKey(key);
    if (keyStatus != ge::GRAPH_SUCCESS) {
        ReportTriangularSolveTilingError(context, "Tiling4TriangularSolve: SetTilingKey(" + std::to_string(key) +
                                                      ") failed with status " +
                                                      std::to_string(static_cast<uint32_t>(keyStatus)));
        return ge::GRAPH_FAILED;
    }
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = 0;

    return SavePlan(context, plan);
}
} // namespace

IMPL_OP_OPTILING(TriangularSolve)
    .Tiling(Tiling4TriangularSolve)
    .TilingParse<TriangularSolveCompileInfo>(TilingPrepare4TriangularSolve);
} // namespace optiling
