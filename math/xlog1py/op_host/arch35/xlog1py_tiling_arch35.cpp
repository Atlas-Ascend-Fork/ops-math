/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Xlog1py Tiling — arch35 实现
#include "xlog1py_tiling_arch35.h"
#include "../../op_kernel/arch35/xlog1py_struct.h"
#include <algorithm>
#include <sstream>
#include <graph/utils/type_utils.h>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"

using namespace ge;

namespace xlog1py {

constexpr int64_t kPhysNodesFp32 = 3;
constexpr int64_t kPhysNodesFp16 = 4;
constexpr int64_t kBufDtypeSize = 4;
constexpr int64_t kMaxTilingRank = 8;

bool PadAndSqueeze(const std::vector<std::vector<int64_t>>& input_shapes,
                   const std::vector<std::vector<int64_t>>& output_shapes, std::vector<int64_t>& maximum_bro_shape,
                   std::vector<std::vector<int64_t>>& normal_input_shapes,
                   std::vector<std::vector<int64_t>>& normal_output_shapes)
{
    int64_t num_inputs = (int64_t)input_shapes.size();
    int64_t num_outputs = (int64_t)output_shapes.size();
    int64_t max_rank = 0;
    for (auto& s : input_shapes)
        max_rank = std::max(max_rank, (int64_t)s.size());
    for (auto& s : output_shapes)
        max_rank = std::max(max_rank, (int64_t)s.size());
    auto pad = [&](const std::vector<int64_t>& s) {
        std::vector<int64_t> p;
        p.assign(max_rank - (int64_t)s.size(), 1);
        p.insert(p.end(), s.begin(), s.end());
        return p;
    };
    std::vector<std::vector<int64_t>> padded_in(num_inputs), padded_out(num_outputs);
    for (int64_t i = 0; i < num_inputs; i++)
        padded_in[i] = pad(input_shapes[i]);
    for (int64_t i = 0; i < num_outputs; i++)
        padded_out[i] = pad(output_shapes[i]);
    maximum_bro_shape.clear();
    normal_input_shapes.assign(num_inputs, std::vector<int64_t>());
    normal_output_shapes.assign(num_outputs, std::vector<int64_t>());
    for (int64_t d = 0; d < max_rank; d++) {
        bool all_one = true;
        int64_t max_dim = 0;
        for (int64_t i = 0; i < num_inputs; i++) {
            if (padded_in[i][d] != 1)
                all_one = false;
            max_dim = std::max(max_dim, padded_in[i][d]);
        }
        for (int64_t i = 0; i < num_outputs; i++) {
            if (padded_out[i][d] != 1)
                all_one = false;
            max_dim = std::max(max_dim, padded_out[i][d]);
        }
        if (!all_one) {
            maximum_bro_shape.push_back(max_dim);
            for (int64_t i = 0; i < num_inputs; i++)
                normal_input_shapes[i].push_back(padded_in[i][d]);
            for (int64_t i = 0; i < num_outputs; i++)
                normal_output_shapes[i].push_back(padded_out[i][d]);
        }
    }
    if (maximum_bro_shape.empty()) {
        maximum_bro_shape.push_back(1);
        for (int64_t i = 0; i < num_inputs; i++)
            normal_input_shapes[i].push_back(1);
        for (int64_t i = 0; i < num_outputs; i++)
            normal_output_shapes[i].push_back(1);
    }
    return true;
}

bool FindSplitAxis(const std::vector<int64_t>& max_bro_shape, int64_t dtype_size, int64_t ub_per_core,
                   int64_t phys_nodes, SplitResult& out)
{
    int64_t per_buf_bytes = (ub_per_core / phys_nodes) & ~31LL;
    int64_t per_buf_elems = per_buf_bytes / dtype_size;
    int64_t rank = (int64_t)max_bro_shape.size();
    int64_t inner = 1;
    for (int64_t k = rank - 1; k >= 0; k--) {
        if (max_bro_shape[k] * inner > per_buf_elems) {
            out.a_i = per_buf_elems / inner;
            out.a_o = (max_bro_shape[k] + out.a_i - 1) / out.a_i;
            int64_t rem = max_bro_shape[k] % out.a_i;
            out.a_i_tail = (rem == 0) ? out.a_i : rem;
            out.axis = k;
            return true;
        }
        if (k == 0) {
            out.axis = 0;
            out.a_i = max_bro_shape[0];
            out.a_o = 1;
            out.a_i_tail = max_bro_shape[0];
            return true;
        }
        inner *= max_bro_shape[k];
    }
    return true;
}

bool MultiCoreSplit(const std::vector<int64_t>& max_bro_shape, const SplitResult& ub_split, int64_t max_cores,
                    MultiCoreResult& out)
{
    int64_t k = ub_split.axis, outer_prod = 1;
    for (int64_t j = 0; j < k; j++)
        outer_prod *= max_bro_shape[j];
    out.total_tiles = outer_prod * ub_split.a_o;
    out.num_cores = (out.total_tiles < max_cores) ? out.total_tiles : max_cores;
    out.tiles_main = out.total_tiles / out.num_cores;
    out.cores_tail = out.total_tiles % out.num_cores;
    return true;
}

bool PrecomputeInputStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides)
{
    int64_t rank = (int64_t)s.size();
    strides.assign(rank, 0);
    for (int64_t d = rank - 1; d >= 0; d--) {
        if (s[d] == 1) {
            strides[d] = 0;
            continue;
        }
        int64_t prod = 1;
        for (int64_t j = d + 1; j < rank; j++)
            prod *= s[j];
        strides[d] = prod;
    }
    return true;
}

bool PrecomputeOutputStrides(const std::vector<int64_t>& s, std::vector<int64_t>& strides)
{
    int64_t rank = (int64_t)s.size();
    strides.assign(rank, 0);
    for (int64_t d = rank - 1; d >= 0; d--) {
        if (s[d] == 1) {
            strides[d] = 0;
            continue;
        }
        int64_t prod = 1;
        for (int64_t j = d + 1; j < rank; j++)
            prod *= s[j];
        strides[d] = prod;
    }
    return true;
}

} // namespace xlog1py

namespace optiling {

using namespace xlog1py;

static std::string Arr2String(const int64_t* arr, int64_t n)
{
    std::ostringstream oss;
    oss << "[";
    if (n > 0) {
        for (int64_t i = 0; i < n - 1; ++i)
            oss << arr[i] << ",";
        oss << arr[n - 1];
    }
    oss << "]";
    return oss.str();
}

Xlog1pyTiling::Xlog1pyTiling(gert::TilingContext* ctx) : ctx_(ctx) {}

ge::graphStatus Xlog1pyTiling::GetShapeInfo()
{
    auto compileInfo = reinterpret_cast<const Xlog1pyCompileInfo*>(ctx_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, compileInfo);

    // 错误码参数名使用原型中的稳定名称（输入 0=x、输入 1=y），不使用易漂移的 input index
    auto inputName = [](size_t idx) -> std::string { return idx == 0 ? "x" : "y"; };

    for (size_t i = 0; i < ctx_->GetComputeNodeInfo()->GetInputsNum(); ++i) {
        auto shape = ctx_->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
        std::vector<int64_t> dims;
        gert::Shape s = shape->GetStorageShape();
        if (s.GetDimNum() > kMaxTilingRank) {
            std::string paramName = inputName(i);
            std::string reason = "The rank must not exceed " + std::to_string(kMaxTilingRank) + ".";
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(ctx_->GetNodeName(), paramName.c_str(),
                                                     std::to_string(s.GetDimNum()).c_str(), reason.c_str());
            return GRAPH_FAILED;
        }
        for (size_t d = 0; d < s.GetDimNum(); ++d)
            dims.push_back(s.GetDim(d));
        raw_input_shapes_.push_back(dims);
    }
    for (size_t i = 0; i < ctx_->GetComputeNodeInfo()->GetOutputsNum(); ++i) {
        auto shape = ctx_->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, shape);
        std::vector<int64_t> dims;
        gert::Shape s = shape->GetStorageShape();
        if (s.GetDimNum() > kMaxTilingRank) {
            std::string paramName = "output";
            std::string reason = "The rank must not exceed " + std::to_string(kMaxTilingRank) + ".";
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(ctx_->GetNodeName(), paramName.c_str(),
                                                     std::to_string(s.GetDimNum()).c_str(), reason.c_str());
            return GRAPH_FAILED;
        }
        for (size_t d = 0; d < s.GetDimNum(); ++d)
            dims.push_back(s.GetDim(d));
        raw_output_shapes_.push_back(dims);
    }

    ge::DataType dtype = ge::DT_UNDEFINED;
    for (size_t i = 0; i < ctx_->GetComputeNodeInfo()->GetInputsNum(); ++i) {
        auto inputDesc = ctx_->GetInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, inputDesc);
        const ge::DataType curDtype = inputDesc->GetDataType();
        if (curDtype != ge::DT_FLOAT && curDtype != ge::DT_FLOAT16 && curDtype != ge::DT_BF16) {
            std::string paramName = inputName(i);
            OP_LOGE_FOR_INVALID_DTYPE(ctx_->GetNodeName(), paramName.c_str(),
                                      ge::TypeUtils::DataTypeToSerialString(curDtype).c_str(), "fp16, bf16, fp32");
            return GRAPH_FAILED;
        }
        if (dtype == ge::DT_UNDEFINED) {
            dtype = curDtype;
        } else if (curDtype != dtype) {
            std::string paramNames = "x and y";
            std::string dtypes = ge::TypeUtils::DataTypeToSerialString(dtype) + " and " +
                                 ge::TypeUtils::DataTypeToSerialString(curDtype);
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(ctx_->GetNodeName(), paramNames.c_str(), dtypes.c_str(),
                                                   "The dtypes of all inputs must be the same");
            return GRAPH_FAILED;
        }
    }
    for (size_t i = 0; i < ctx_->GetComputeNodeInfo()->GetOutputsNum(); ++i) {
        auto outputDesc = ctx_->GetOutputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(ctx_, outputDesc);
        const ge::DataType outDtype = outputDesc->GetDataType();
        if (outDtype != dtype) {
            std::string paramNames = "x, y and output";
            std::string dtypes = ge::TypeUtils::DataTypeToSerialString(dtype) + " and " +
                                 ge::TypeUtils::DataTypeToSerialString(outDtype);
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(ctx_->GetNodeName(), paramNames.c_str(), dtypes.c_str(),
                                                   "The dtype of output must be the same as input");
            return GRAPH_FAILED;
        }
    }
    if (dtype == ge::DT_FLOAT) {
        dtype_size_ = 4;
        phys_nodes_ = kPhysNodesFp32;
    } else {
        dtype_size_ = 2;
        phys_nodes_ = kPhysNodesFp16;
    }

    // 广播兼容校验：任意两输入每个维度必须相等或其中一个为 1，
    // 否则 PadAndSqueeze 会静默取 max，导致广播不兼容输入被错误执行。
    {
        int64_t num_in = (int64_t)raw_input_shapes_.size();
        int64_t max_in_rank = 0;
        for (const auto& s : raw_input_shapes_)
            max_in_rank = std::max(max_in_rank, (int64_t)s.size());
        auto dimAt = [&](const std::vector<int64_t>& s, int64_t d) -> int64_t {
            int64_t pad = max_in_rank - (int64_t)s.size();
            return (d < pad) ? 1 : s[d - pad];
        };
        for (int64_t i = 0; i < num_in; ++i) {
            for (int64_t j = i + 1; j < num_in; ++j) {
                for (int64_t d = 0; d < max_in_rank; ++d) {
                    int64_t a = dimAt(raw_input_shapes_[i], d);
                    int64_t b = dimAt(raw_input_shapes_[j], d);
                    if (a != b && a != 1 && b != 1) {
                        std::string paramNames = inputName(i) + " and " + inputName(j);
                        std::string shapes = "dim " + std::to_string(d) + ": " + std::to_string(a) + " and " +
                                             std::to_string(b);
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(ctx_->GetNodeName(), paramNames.c_str(), shapes.c_str(),
                                                               "The shapes must be broadcast-compatible at each dim");
                        return GRAPH_FAILED;
                    }
                }
            }
        }
    }

    PadAndSqueeze(raw_input_shapes_, raw_output_shapes_, max_bro_shape_, normal_input_shapes_, normal_output_shapes_);
    rank_ = (int64_t)max_bro_shape_.size();
    if (rank_ > kMaxTilingRank) {
        std::string reason = "The rank must not exceed " + std::to_string(kMaxTilingRank) + ".";
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(ctx_->GetNodeName(), "output", std::to_string(rank_).c_str(),
                                                 reason.c_str());
        return GRAPH_FAILED;
    }

    OP_LOGI(ctx_->GetNodeName(), "Xlog1py GetShapeInfo done rank %ld phys_nodes %ld ub %lu bytes core %lu", rank_,
            phys_nodes_, compileInfo->ubSize, compileInfo->coreNum);

    return GRAPH_SUCCESS;
}

template <int64_t R>
ge::graphStatus Xlog1pyTiling::DoTilingAndSet()
{
    auto* tiling = ctx_->GetTilingData<Xlog1pyTilingData<R>>();
    OP_CHECK_NULL_WITH_CONTEXT(ctx_, tiling);

    auto* compileInfo = reinterpret_cast<const Xlog1pyCompileInfo*>(ctx_->GetCompileInfo());
    int64_t ub_per_core = (int64_t)compileInfo->ubSize;

    int64_t per_buf_bytes = (ub_per_core / phys_nodes_) & ~31LL;
    tiling->per_buf_bytes = per_buf_bytes;

    FindSplitAxis(max_bro_shape_, kBufDtypeSize, ub_per_core, phys_nodes_, tiling->split);
    MultiCoreSplit(max_bro_shape_, tiling->split, (int64_t)compileInfo->coreNum, tiling->multicore);

    int64_t num_in = (int64_t)normal_input_shapes_.size();
    int64_t num_out = (int64_t)normal_output_shapes_.size();
    std::vector<std::vector<int64_t>> in_strides(num_in), out_strides(num_out);
    for (int64_t i = 0; i < num_in; i++)
        PrecomputeInputStrides(normal_input_shapes_[i], in_strides[i]);
    for (int64_t i = 0; i < num_out; i++)
        PrecomputeOutputStrides(normal_output_shapes_[i], out_strides[i]);

    tiling->rank = rank_;
    int64_t delta = R - rank_;

    for (int64_t d = 0; d < delta; d++)
        tiling->max_bro_shape[d] = 1;
    for (int64_t d = 0; d < rank_; d++)
        tiling->max_bro_shape[d + delta] = max_bro_shape_[d];

    tiling->split.axis += delta;
    tiling->num_inputs = num_in;
    tiling->num_outputs = num_out;

    for (int64_t i = 0; i < num_in; i++) {
        for (int64_t d = 0; d < delta; d++) {
            tiling->input_shapes[i][d] = 1;
            tiling->input_strides[i][d] = 0;
        }
        for (int64_t d = 0; d < rank_; d++) {
            tiling->input_shapes[i][d + delta] = normal_input_shapes_[i][d];
            tiling->input_strides[i][d + delta] = in_strides[i][d];
        }
    }
    for (int64_t i = num_in; i < kMaxInputSlots; i++)
        for (int64_t d = 0; d < R; d++) {
            tiling->input_shapes[i][d] = 1;
            tiling->input_strides[i][d] = 0;
        }

    for (int64_t i = 0; i < num_out; i++) {
        for (int64_t d = 0; d < delta; d++) {
            tiling->output_shapes[i][d] = 1;
            tiling->output_strides[i][d] = 0;
        }
        for (int64_t d = 0; d < rank_; d++) {
            tiling->output_shapes[i][d + delta] = normal_output_shapes_[i][d];
            tiling->output_strides[i][d + delta] = out_strides[i][d];
        }
    }
    for (int64_t i = num_out; i < kMaxOutputSlots; i++)
        for (int64_t d = 0; d < R; d++) {
            tiling->output_shapes[i][d] = 1;
            tiling->output_strides[i][d] = 0;
        }

    ctx_->SetBlockDim(tiling->multicore.num_cores);

    OP_LOGI(ctx_->GetNodeName(),
            "Xlog1py TilingData: per_buf_bytes=%ld rank=%ld->R=%d "
            "max_bro_shape=%s split(axis=%ld a_i=%ld a_o=%ld a_i_tail=%ld) "
            "multi(cores=%ld tiles=%ld main=%ld core_tail=%ld) num_in=%ld num_out=%ld",
            tiling->per_buf_bytes, rank_, (int)R, Arr2String(tiling->max_bro_shape, R).c_str(), tiling->split.axis,
            tiling->split.a_i, tiling->split.a_o, tiling->split.a_i_tail, tiling->multicore.num_cores,
            tiling->multicore.total_tiles, tiling->multicore.tiles_main, tiling->multicore.cores_tail, num_in, num_out);

    // 循环内逐条 INFO 会随输入/输出个数线性放大日志量，此处聚合为单条日志输出
    std::string inputDescs;
    for (int64_t i = 0; i < num_in; i++)
        inputDescs += " input[" + std::to_string(i) + "]: shape=" + Arr2String(tiling->input_shapes[i], R) +
                      " stride=" + Arr2String(tiling->input_strides[i], R);
    std::string outputDescs;
    for (int64_t i = 0; i < num_out; i++)
        outputDescs += " output[" + std::to_string(i) + "]: shape=" + Arr2String(tiling->output_shapes[i], R) +
                       " stride=" + Arr2String(tiling->output_strides[i], R);
    OP_LOGI(ctx_->GetNodeName(), "Xlog1py TilingData inputs:%s", inputDescs.c_str());
    OP_LOGI(ctx_->GetNodeName(), "Xlog1py TilingData outputs:%s", outputDescs.c_str());

    return GRAPH_SUCCESS;
}

ge::graphStatus Xlog1pyTiling::RunTiling()
{
    ge::graphStatus ret = GetShapeInfo();
    if (ret != GRAPH_SUCCESS)
        return ret;

    int64_t mapped = (rank_ <= 4) ? 4 : 8;
    if (mapped == 4) {
        ret = DoTilingAndSet<4>();
        ctx_->SetTilingKey(GET_TPL_TILING_KEY(XLOG1PY_RANK_4));
    } else {
        ret = DoTilingAndSet<8>();
        ctx_->SetTilingKey(GET_TPL_TILING_KEY(XLOG1PY_RANK_8));
    }
    return ret;
}

static ge::graphStatus TilingFuncXlog1py(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    Xlog1pyTiling xlog1pyTiling(context);
    auto ret = xlog1pyTiling.RunTiling();
    if (ret != GRAPH_SUCCESS)
        return ret;
    size_t* workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = 16 * 1024 * 1024;
    return GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForXlog1py(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<Xlog1pyCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ap.GetCoreNumAiv();
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Xlog1py).Tiling(TilingFuncXlog1py).TilingParse<Xlog1pyCompileInfo>(TilingPrepareForXlog1py);

} // namespace optiling
