/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file stateless_bernoulli_tiling_arch35.h
 * \brief StatelessBernoulli SIMD tiling：继承 CRTP tiling 公共基类，
 *        基础调度由 config（outSizeofT/outputSize/vec/totalThreads/ubBuffers 描述表）驱动；
 *        子类实现必选钩子：FillOpTilingData（probMode 语义分支）/ CalcTilingKey / CalcWorkspaceSize。
 *        tilingKey 场景编码：100=标量（交织映射＋严格小于），101=张量非广播（直接索引），
 *        102=张量广播（stride 寻址）；语义由 tilingKey 编码，不落 tilingData。
 */
#ifndef STATELESS_BERNOULLI_TILING_ARCH35_H
#define STATELESS_BERNOULLI_TILING_ARCH35_H

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/stateless_bernoulli_tiling_data_arch35.h"
#include "../../../random_common/op_host/arch35/random_simd_tiling_arch35.h"

namespace optiling {

class StatelessBernoulliTiling
    : public RandomSimdTilingBase<StatelessBernoulliTiling, StatelessBernoulliSimdTilingData> {
public:
    using RandomBase = RandomSimdTilingBase<StatelessBernoulliTiling, StatelessBernoulliSimdTilingData>;

    explicit StatelessBernoulliTiling(gert::TilingContext* context);

    // —— 必选钩子（基类无默认，漏实现 = 编译错）——

    // 算子语义参数：seed/offset 契约校验（offset%4）、probMode 分支
    // （标量：prob 单元素校验；张量：prob 广播段表）
    ge::graphStatus FillOpTilingData();

    // tilingKey 编码：100=标量（交织），101=张量非广播，102=张量广播
    uint64_t CalcTilingKey() const;

    // workspace 不使用
    uint64_t CalcWorkspaceSize() const { return 0; }

private:
    static RandomSimdTilingConfig BuildOpConfig(gert::TilingContext* context);
    // 构造期 outputSize 解析失败的延迟首报（BuildOpConfig 仅置 -1 哨兵）：按根因重取上下文
    // 判定并正式上报一次后失败返回；值提取失败的基类首报不在此重复
    ge::graphStatus ReportOutputSizeParseFailure();
    // 一趟扫描状态机: 从最内维向外逐维计算 prob 步长并做连续轴合并, 段表按内→外序暂存
    ge::graphStatus ScanAndCoalesce(const gert::Shape& outputDims, const gert::Shape& probShape, int64_t segSizes[],
                                    int64_t segStrides[], int32_t& segCnt, bool& hasBroadcastDim);
    // 张量语义: prob 广播 stride 计算、可广播校验与连续轴合并, 填充 probDims/probSizes/probStrides
    ge::graphStatus ComputeProbBroadcastTable(const gert::Shape& outputDims, const gert::Shape& probShape,
                                              bool& hasBroadcastDim);

    // 场景判定中转（构造/填充阶段写、CalcTilingKey 读，仅供 tilingKey 100/101/102 判定；
    // 语义已由 tilingKey 编码, 不落 tilingData、kernel 不消费）
    bool isScalarProb_ = false;
    bool hasBroadcastDim_ = false;
};

} // namespace optiling
#endif // STATELESS_BERNOULLI_TILING_ARCH35_H
