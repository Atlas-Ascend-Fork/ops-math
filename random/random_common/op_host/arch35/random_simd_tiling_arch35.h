/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file random_simd_tiling_arch35.h
 * \brief 随机类 SIMD 算子的 CRTP tiling 公共基类。
 *
 * 主流程 DoTiling 为纯公共步骤；tiling data 作为模板参数直接作为基类成员。
 *
 * 基础调度（FillBaseTilingData 及其子函数）的 outSizeofT / outputSize / vec /
 * totalThreads / buffer 描述表均来自 Config；分核与分UB 独立成公共函数，
 * vec 连续与 vec 非连续分支互斥，各分支只填充自己的 tiling data 组。
 *
 * 钩子纪律：
 *   必选钩子（基类无默认，子类漏实现 = 编译错）：
 *     ge::graphStatus FillOpTilingData();   // 算子语义参数（prob/lambda/from/to 等）
 *     uint64_t CalcTilingKey() const;       // tilingKey 编码
 *     uint64_t CalcWorkspaceSize() const;   // workspace 大小
 * 调用纪律：基类内钩子一律经 GetDerived() 调用；子类经 RandomBase:: 访问基类成员与实现
 * （子类内 using RandomBase = 基类实例化类型）。
 */

#ifndef RANDOM_SIMD_TILING_ARCH35_H
#define RANDOM_SIMD_TILING_ARCH35_H

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "base/err_msg.h"
#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"
#include "random_tiling_arch35.h" // 复用 TensorCheckRule / RandomOperatorCompileInfo
#include "../../../random_common/op_kernel/arch35/random_simd_tiling_data_arch35.h"

namespace optiling {

/*
 * UB buffer 描述表项（数据驱动）。
 * buffer 字节 = bufNum × colNum × Align32(CeilDiv(ubFactor × elemBytesMul, elemBytesDiv))
 *   行数 colNum：vec 连续为 1 行，vec 非连续为 randNum 行
 */
struct SimdUbBufferDesc {
    int64_t elemBytesMul = 1; // 元素的字节乘数（BuildOpConfig 按实际 sizeof(dtype) 填入）
    int64_t elemBytesDiv = 1; // 元素的字节除数（默认 1，必须≥1），mask 位图等压缩 buffer 用它表达每 8 个元素占 1 字节
    int64_t bufNum = 1;       // 1 = 单 buffer（TBuf）/ 2 = 双 buffer（Que）
};

// SIMD tiling 配置
struct RandomSimdTilingConfig {
    std::unordered_map<int32_t, TensorCheckRule> inputCheckRules;
    std::unordered_map<int32_t, TensorCheckRule> optionalInputCheckRules;
    std::unordered_map<int32_t, TensorCheckRule> outputCheckRules;
    int64_t outSizeofT = 4;  // output sizeof(dtype)
    int64_t outputSize = -1; // outputSize：BuildOpConfig 必须显式赋值；缺省 -1 由基类 <0 校验拒绝
    int64_t vec = 1; // vec：BuildOpConfig 构建时直接计算赋值（vec = 1 非连续，vec = 2/4/8 连续）
    // totalThreads：默认 78×2048=159744（随机序列对齐基准）；算子可在 BuildOpConfig 覆盖
    int64_t totalThreads = static_cast<int64_t>(AIC_CLUSTER_COUNT) * static_cast<int64_t>(MAX_THREADS_PER_AIC);
    int64_t dcacheSize = 0;                  // UB 预算扣减（kernel 侧 Dcache 占用）
    int64_t coreAlignSize = 32;              // 分核对齐粒度（split 时随 tiling data 下发）
    int64_t ubAlignSize = 32;                // 分 UB 对齐粒度
    std::vector<SimdUbBufferDesc> ubBuffers; // UB buffer 描述表：output/rand 公共行由基类 FillBaseTilingData
                                             // 追加，算子私有行（input/mask/prob 等）由子类 BuildOpConfig 追加
    bool needSyncAll = false; // SetScheduleMode 参数
    bool enableSplitBlocks = false; // 大 tensor 分块（仅非连续算子启用；vec!=1 时在 FillBaseTilingData 被作废）
    bool rand64Mode = false; // 两个 uint32 随机数合并为一个 uint64 随机数模式
};

template <typename Derived, typename TilingData>
class RandomSimdTilingBase {
public:
    RandomSimdTilingBase(gert::TilingContext* context, const RandomSimdTilingConfig& config)
        : context_(context), config_(config)
    {}

    // —— 必选钩子签名声明（基类无默认，子类漏实现 = 编译错）——
    // ge::graphStatus FillOpTilingData();
    // uint64_t CalcTilingKey() const;
    // uint64_t CalcWorkspaceSize() const;

    // 主流程：纯公共步骤
    ge::graphStatus DoTiling()
    {
        opName_ = context_->GetNodeName();
        OP_LOGD(opName_, "Start SIMD tiling for op: %s", opName_.c_str());

        auto ret = CheckTensorList();
        if (ret != ge::GRAPH_SUCCESS) {
            OP_LOGE_WITHOUT_REPORT(opName_, "Check inputs/outputs failed, ret=%d.", static_cast<int32_t>(ret));
            return ret;
        }

        ret = GetPlatformInfo();
        if (ret != ge::GRAPH_SUCCESS) {
            OP_LOGE_WITHOUT_REPORT(opName_, "Get platform info failed, ret=%d.", static_cast<int32_t>(ret));
            return ret;
        }

        ret = FillBaseTilingData();
        if (ret != ge::GRAPH_SUCCESS) {
            OP_LOGE_WITHOUT_REPORT(opName_, "Fill base tiling data failed, ret=%d.", static_cast<int32_t>(ret));
            return ret;
        }

        ret = GetDerived().FillOpTilingData();
        if (ret != ge::GRAPH_SUCCESS) {
            OP_LOGE_WITHOUT_REPORT(opName_, "Fill op tiling data failed, ret=%d.", static_cast<int32_t>(ret));
            return ret;
        }

        tilingKey_ = GetDerived().CalcTilingKey();
        workspaceSize_ = GetDerived().CalcWorkspaceSize();

        ret = WriteTilingToContext();
        if (ret != ge::GRAPH_SUCCESS) {
            OP_LOGE_WITHOUT_REPORT(opName_, "Write tiling data to context failed, ret=%d.", static_cast<int32_t>(ret));
            return ret;
        }

        OP_LOGI(opName_, "%s", tilingData_.DumpTilingInfo().c_str());
        OP_LOGD(opName_, "Tiling success for op: %s", opName_.c_str());
        return ge::GRAPH_SUCCESS;
    }

protected:
    Derived& GetDerived() { return static_cast<Derived&>(*this); }

    // —— 公共步骤实现 ——

    ge::graphStatus CheckTensorList()
    {
        for (const auto& rule : config_.inputCheckRules) {
            auto tensorDesc = context_->GetRequiredInputDesc(rule.first);
            OP_CHECK_NULL_WITH_CONTEXT(context_, tensorDesc);
            auto inputShape = context_->GetRequiredInputShape(rule.first);
            OP_CHECK_NULL_WITH_CONTEXT(context_, inputShape);
            auto ret = CheckTensor(tensorDesc, inputShape->GetStorageShape(), rule.second,
                                   "input_" + std::to_string(rule.first));
            if (ret != ge::GRAPH_SUCCESS) {
                return ret;
            }
        }

        for (const auto& rule : config_.optionalInputCheckRules) {
            auto tensorDesc = context_->GetOptionalInputDesc(rule.first);
            auto inputShape = context_->GetOptionalInputShape(rule.first);
            if (tensorDesc != nullptr && inputShape != nullptr) {
                auto ret = CheckTensor(tensorDesc, inputShape->GetStorageShape(), rule.second,
                                       "optional_input_" + std::to_string(rule.first));
                if (ret != ge::GRAPH_SUCCESS) {
                    return ret;
                }
            }
        }

        for (const auto& rule : config_.outputCheckRules) {
            auto tensorDesc = context_->GetOutputDesc(rule.first);
            OP_CHECK_NULL_WITH_CONTEXT(context_, tensorDesc);
            auto outputShape = context_->GetOutputShape(rule.first);
            OP_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
            auto ret = CheckTensor(tensorDesc, outputShape->GetStorageShape(), rule.second,
                                   "output_" + std::to_string(rule.first));
            if (ret != ge::GRAPH_SUCCESS) {
                return ret;
            }
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus CheckTensor(const gert::CompileTimeTensorDesc* tensorDesc, const gert::Shape& tensorShape,
                                const TensorCheckRule& rule, const std::string& tensorName)
    {
        if (!rule.dtypeSet.empty() && rule.dtypeSet.count(tensorDesc->GetDataType()) == 0) {
            std::string valueStr = Ops::Base::ToString(tensorDesc->GetDataType());
            std::string reasonMsg = "dtype not in allowed set";
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName_, tensorName.c_str(), valueStr.c_str(), reasonMsg.c_str());
            return ge::GRAPH_FAILED;
        }

        auto shapeSize = tensorShape.GetShapeSize();
        if (rule.shapeSize != -1 && shapeSize != rule.shapeSize) {
            std::string valueStr = std::to_string(shapeSize);
            std::string reasonMsg = "shape size must be " + std::to_string(rule.shapeSize);
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName_, tensorName.c_str(), valueStr.c_str(), reasonMsg.c_str());
            return ge::GRAPH_FAILED;
        }

        auto dimNum = tensorShape.GetDimNum();
        if (!rule.dimNumSet.empty() && rule.dimNumSet.count(dimNum) == 0) {
            std::string valueStr = std::to_string(dimNum);
            std::string reasonMsg = "dim num not in allowed set";
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName_, tensorName.c_str(), valueStr.c_str(), reasonMsg.c_str());
            return ge::GRAPH_FAILED;
        }

        if (rule.customCheck && !rule.customCheck(context_)) {
            std::string reasonMsg = "custom check failed";
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, tensorName.c_str(), "failed", reasonMsg.c_str());
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus GetPlatformInfo()
    {
        auto platformInfo = context_->GetPlatformInfo();
        if (platformInfo == nullptr) {
            auto compileInfo = static_cast<const RandomOperatorCompileInfo*>(context_->GetCompileInfo());
            OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
            totalCoreNum_ = compileInfo->totalCoreNum;
            ubSize_ = compileInfo->ubSize;
            OP_CHECK_IF(
                (totalCoreNum_ <= 0),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "totalCoreNum", std::to_string(totalCoreNum_).c_str(),
                                                      "totalCoreNum from compile info must be greater than 0"),
                return ge::GRAPH_FAILED);
        } else {
            auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
            auto aivNum = ascendcPlatform.GetCoreNumAiv();
            OP_CHECK_IF((aivNum == 0),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "totalCoreNum", std::to_string(aivNum).c_str(),
                                                              "totalCoreNum from platform information must be greater "
                                                              "than 0"),
                        return ge::GRAPH_FAILED);
            totalCoreNum_ = aivNum;
            uint64_t ubSizePlatform = 0;
            ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
            ubSize_ = static_cast<int64_t>(ubSizePlatform);
        }
        ubSize_ -= config_.dcacheSize;
        OP_CHECK_IF((ubSize_ <= 0),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        opName_, "ubSize", std::to_string(ubSize_).c_str(),
                        ("ubSize after subtracting dcacheSize must be greater than 0, dcacheSize=" +
                         std::to_string(config_.dcacheSize) + " bytes")
                            .c_str()),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    /*
     * 基础调度骨架：
     * vec 连续 / vec 非连续都是基础调度模式，计算均在公共类内，仅通过 vec 值分派；
     * 两分支互斥，各分支只计算并填充自己组的 tiling data。
     */
    ge::graphStatus FillBaseTilingData()
    {
        int64_t outputSize = config_.outputSize;
        // 空输出（0）顺流空转：至少 1 核、kernel 侧循环自然跳过；
        // 拒绝空输入的算子在 FillOpTilingData 钩子拦截；负数在此兜底拒绝（仅 PLOG 不上报：
        // 算子解析失败置 -1 时根因已正式上报，避免重复首报）
        OP_CHECK_IF(outputSize < 0,
                    OP_LOGE_WITHOUT_REPORT(opName_, "outputSize is %ld, must not be negative.", outputSize),
                    return ge::GRAPH_FAILED);
        // 分 UB 粒度（元素数）须为 32 的正整数倍：kernel 侧行对齐粒度（8/16/32，按 dtype）
        // 均整除 32，保证 ceil 对齐后的行宽不越出按 ubFactor 预算的 buffer 容量
        OP_CHECK_IF(
            config_.ubAlignSize <= 0 || config_.ubAlignSize % RANDOM_ALIGN_32 != 0,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "ubAlignSize", std::to_string(config_.ubAlignSize).c_str(),
                                                  "ubAlignSize must be a positive multiple of 32"),
            return ge::GRAPH_FAILED);
        // 分核对齐粒度须为正数
        OP_CHECK_IF(config_.coreAlignSize <= 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "coreAlignSize",
                                                          std::to_string(config_.coreAlignSize).c_str(),
                                                          "coreAlignSize must be positive"),
                    return ge::GRAPH_FAILED);

        // 公共字段
        tilingData_.outputSize = outputSize;
        tilingData_.totalThreads = config_.totalThreads;
        tilingData_.vec = config_.vec;
        if (config_.rand64Mode) {
            tilingData_.randNum = 2;
        } else {
            tilingData_.randNum = (config_.vec == 2) ? 2 : 4;
        }
        tilingData_.coreAlignSize = config_.coreAlignSize;

        // 连续模式（vec != 1）不支持 split：enableSplitBlocks 配置失效，splitBlockCount 保持 0
        if (config_.vec != 1 && config_.enableSplitBlocks) {
            OP_LOGW(opName_, "enableSplitBlocks is ignored because vec is %ld, split supports vec == 1 only.",
                    config_.vec);
            config_.enableSplitBlocks = false;
        }

        // 基类公共 buffer 入表：output 双 buffer + rand/ctr 中转（randNum==2 时中转容量加倍）
        int64_t randBufNum = (tilingData_.randNum == 2) ? 2 : 1;
        config_.ubBuffers.push_back({config_.outSizeofT, 1, 2}); // output 双 buffer
        config_.ubBuffers.push_back(
            {static_cast<int64_t>(sizeof(float)) * randBufNum, 1, 1}); // rand/ctr 中转（float/uint32），单 buffer

        if (tilingData_.vec == 1) {
            // —— vec 非连续：将元素先分行，randNum行组成一个round，按round总列数均分 分核 + 分UB
            //    （enableSplitBlocks 大 tensor 时改走 split 分块，与其互斥）——
            auto ret = CalcVecDisContinuousTiling(outputSize);
            if (ret != ge::GRAPH_SUCCESS) {
                return ret;
            }
        } else {
            // —— vec 连续：按连续元素均分 分核 + 分UB ——
            CalcVecContinuousTiling(outputSize);
        }
        return ge::GRAPH_SUCCESS;
    }

    // vec 非连续基础调度（两路互斥）：enableSplitBlocks 且输出超 32bit 寻址时走 split 分块
    // （splitBlockCount ≥ 2）；否则填公共分片字段 totalRows/perCoreRows/usedCoreNum/ubFactorRows
    ge::graphStatus CalcVecDisContinuousTiling(int64_t outputSize)
    {
        // 切分判据：末元素字节偏移（1 + (n-1)*e）超 32bit 上限（保守守卫；SIMD 路径 GM 偏移
        // 为 int64/uint64 全链路，未启用 split 的算子超大 shape 由 64 位寻址承载）
        bool needSplit = config_.enableSplitBlocks && (1 + (outputSize - 1) * config_.outSizeofT > RANDOM_INT32_MAX);
        if (needSplit) {
            // 块表 UB 预留：表空间须在分 UB 前从 ubSize_ 扣减，ubFactorRows 随之收窄
            // （仅影响本次分 UB 计算，不改变上报的 UB 总预算）
            int64_t blockCount = CountSplitBlocks(outputSize, config_.outSizeofT);
            int64_t tableBytes = SplitTableBytes(blockCount);
            ubSize_ -= tableBytes;
            OP_CHECK_IF((ubSize_ <= 0),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            opName_, "ubSize", std::to_string(ubSize_).c_str(),
                            ("ubSize after split table reserved must be greater than 0, tableBytes=" +
                             std::to_string(tableBytes) + " bytes")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            tilingData_.ubFactorRows = CalcUbFactor(tilingData_.randNum);
            ubSize_ += tableBytes;
            // split 只下发总量字段，块数无上限；usedCoreNum = totalCoreNum 启动全核，
            // 小块由核守卫空转
            tilingData_.splitBlockCount = blockCount;
            tilingData_.usedCoreNum = totalCoreNum_;
            OP_LOGI(opName_, "split %ld blocks, tableBytes %ld, usedCoreNum %ld.", blockCount, tableBytes,
                    totalCoreNum_);
            return ge::GRAPH_SUCCESS;
        }
        tilingData_.ubFactorRows = CalcUbFactor(tilingData_.randNum);
        // 非连续重排总行数（行 = totalThreads 元素段，randNum 行组成一个 round）
        tilingData_.totalRows = CalcTotalRows(outputSize, tilingData_.totalThreads, tilingData_.randNum);
        tilingData_.perCoreRows = CalcPerCore(tilingData_.totalRows, totalCoreNum_, config_.coreAlignSize);
        tilingData_.usedCoreNum = CalcUsedCoreNum(tilingData_.totalRows, tilingData_.perCoreRows, totalCoreNum_);
        tilingData_.splitBlockCount = 0;
        return ge::GRAPH_SUCCESS;
    }

    // vec 连续基础调度：按 outputSize 均分分核 + 分UB，填 perCoreElements / ubFactorElements / usedCoreNum
    void CalcVecContinuousTiling(int64_t outputSize)
    {
        tilingData_.ubFactorElements = CalcUbFactor(1);
        tilingData_.perCoreElements = CalcPerCore(outputSize, totalCoreNum_, config_.coreAlignSize);
        tilingData_.usedCoreNum = CalcUsedCoreNum(outputSize, tilingData_.perCoreElements, totalCoreNum_);
        tilingData_.splitBlockCount = 0;
    }

    // context 写回（公共化）：workspace / SetBlockDim / SetScheduleMode / SetTilingKey / SetLocalMemorySize /
    // tilingData
    ge::graphStatus WriteTilingToContext()
    {
        size_t* workspaces = context_->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
        workspaces[0] = workspaceSize_;

        context_->SetBlockDim(tilingData_.usedCoreNum);
        context_->SetScheduleMode(config_.needSyncAll);
        context_->SetTilingKey(tilingKey_);
        if (config_.dcacheSize != 0) {
            auto res = context_->SetLocalMemorySize(ubSize_);
            OP_CHECK_IF(
                (res != ge::GRAPH_SUCCESS),
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                    (std::vector<const char*>{
                        opName_.c_str(), ("SetLocalMemorySize failed during tiling, ubSize=" + std::to_string(ubSize_) +
                                          ", rc=" + std::to_string(static_cast<int32_t>(res)) +
                                          ". Check the CANN installation and NPU driver; if the "
                                          "problem persists, contact technical support.")
                                             .c_str()})),
                return ge::GRAPH_FAILED);
        }

        auto* tilingData = context_->GetTilingData<TilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);
        *tilingData = tilingData_;
        return ge::GRAPH_SUCCESS;
    }

    // —— 分 UB（buffer 描述表驱动，纯公共）——

    // buffer 字节：bufNum × colNum × Align32(CeilDiv(N × elemBytesMul, elemBytesDiv))
    // 行数 colNum：vec 连续为 1 行；vec 非连续为 randNum 行
    int64_t CalcBufferBytes(const SimdUbBufferDesc& desc, int64_t n, int64_t colNum) const
    {
        return desc.bufNum * colNum *
               Ops::Base::CeilAlign(Ops::Base::CeilDiv(n * desc.elemBytesMul, desc.elemBytesDiv), RANDOM_ALIGN_32);
    }

    /*
     * 分 UB：按 buffer 表线性计算单粒度块字节，ubSize 能容纳的粒度块数即 ubFactor，
     * 填 ubFactorRows / ubFactorElements（由调用方赋值）。
     */
    int64_t CalcUbFactor(int64_t colNum) const
    {
        int64_t granularity = config_.ubAlignSize;
        int64_t perBlockBytes = 0;
        for (const auto& desc : config_.ubBuffers) {
            perBlockBytes += CalcBufferBytes(desc, granularity, colNum);
        }
        OP_CHECK_IF(perBlockBytes <= 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "ubBuffers", std::to_string(perBlockBytes).c_str(),
                                                          "ub buffer table is empty or invalid"),
                    return granularity);
        return std::max(Ops::Base::FloorDiv(ubSize_, perBlockBytes) * granularity, granularity);
    }

    gert::TilingContext* context_ = nullptr;
    RandomSimdTilingConfig config_;
    TilingData tilingData_;
    std::string opName_;
    int64_t totalCoreNum_ = 0;
    int64_t ubSize_ = 0;
    uint64_t tilingKey_ = 0;
    uint64_t workspaceSize_ = 0;
};

} // namespace optiling
#endif // RANDOM_SIMD_TILING_ARCH35_H
