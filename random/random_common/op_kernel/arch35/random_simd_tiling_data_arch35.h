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
 * \file random_simd_tiling_data_arch35.h
 * \brief 随机算子 SIMD tiling data 公共基类。
 *        字段四组严格区分：公共字段 / vec 非连续分片（vec==1 时有效）/
 *        vec 连续分片（vec==2/4/8 时有效）/ split 分块（enableSplitBlocks 的
 *        非连续算子大 tensor 时有效）；分支互斥，各分支只填自己的组。
 *        算子语义参数（prob/lambda/from/to 等）由各算子派生类自行扩展。
 *        split 块表不随 tiling data 下发，kernel 按 splitBlockCount 重算；块数无上限。
 */

#ifndef RANDOM_SIMD_TILING_DATA_ARCH35_H
#define RANDOM_SIMD_TILING_DATA_ARCH35_H

#include <sstream>

// 双侧编译约定：设备侧包含者须先定义 RANDOM_KERNEL_FN = __aicore__ inline 再包含本文件
// （见 random_kernel_simd_base.h）；宿主侧缺省为普通 inline
#ifndef RANDOM_KERNEL_FN
#define RANDOM_KERNEL_FN inline
#endif

// 常量：32bit 寻址上限（split 判定与块上限共用）、32 字节对齐粒度
static constexpr int64_t RANDOM_INT32_MAX = 0x7fffffff;
static constexpr int64_t RANDOM_ALIGN_32 = 32;

// 块表条目（不随 tiling data 下发，kernel 重算后以本结构数组落 UB 逐块消费）
struct RandomSimdSplitBlock {
    int64_t usedCoreNum = 0; // 块内分核数（核守卫按块独立判定）
    int64_t outputSize = 0;  // 本块元素数（任意值，非 4 倍数合法）
    int64_t offsetDelta = 0; // counter 跳号增量（元素域，恒 4 倍数）；delta[0] 为整块预推进量
    int64_t totalRows = 0;   // 块内非连续重排总行数（randNum*totalThreads 轮切分）
    int64_t perCoreRows = 0; // 块内每核行数（对齐粒度固定 32）
};

// —— 共享纯函数（纯算术，无平台/上下文依赖）——

// 块边界：自根 [0, outputSize) 沿块起点 lo 所属分支下探（前半取半下取整，块序 = 地址
// 升序），首个满足 32bit 字节偏移约束（末元素偏移 1 + (n-1)*e ≤ INT32_MAX，元素数
// 约束被其蕴含）的节点右边界即块边界
RANDOM_KERNEL_FN int64_t SplitBlockBoundary(int64_t lo, int64_t outputSize, int64_t elemSize)
{
    const int64_t blockLimit = (RANDOM_INT32_MAX - 1) / elemSize + 1;
    int64_t a = 0;
    int64_t b = outputSize;
    while (b - a > blockLimit) {
        int64_t mid = a + (b - a) / 2;
        if (lo < mid) {
            b = mid;
        } else {
            a = mid;
        }
    }
    return b;
}

// 块总数（对半二分，块数无上限）
RANDOM_KERNEL_FN int64_t CountSplitBlocks(int64_t outputSize, int64_t elemSize)
{
    int64_t blockCount = 0;
    int64_t lo = 0;
    while (lo < outputSize) {
        lo = SplitBlockBoundary(lo, outputSize, elemSize);
        blockCount++;
    }
    return blockCount;
}

// counter 跳号增量（元素域，恒 4 倍数）：每轮每列消费 randNum 个元素，
// 块内轮数按序列基准 totalThreads 计
RANDOM_KERNEL_FN int64_t CalcOffsetDelta(int64_t outputSize, int64_t totalThreads, int64_t randNum)
{
    int64_t itemsPerRound = totalThreads * randNum;
    return (outputSize + itemsPerRound - 1) / itemsPerRound * randNum;
}

// 非连续重排总行数（纯计算）：outputSize 按 totalThreads 切成若干行，randNum 行组成一个
// round，总行数 = (总 round 数 - 1) * totalThreads + 尾轮行数（尾轮仅差 1 列且为部分列时
// 取部分列高，否则回退 totalThreads；tailColRows==0 表示末列为整列而非高 0）
RANDOM_KERNEL_FN int64_t CalcTotalRows(int64_t outputSize, int64_t totalThreads, int64_t randNum)
{
    int64_t totalCols = (outputSize + totalThreads - 1) / totalThreads;
    int64_t tailColRows = outputSize % totalThreads;
    int64_t totalRounds = (totalCols + randNum - 1) / randNum;
    int64_t tailRoundCols = totalCols % randNum;
    int64_t tailRoundRows = (tailRoundCols == 1 && tailColRows != 0) ? tailColRows : totalThreads;
    return (totalRounds - 1) * totalThreads + tailRoundRows;
}

// 每核分片量：total 均分到 totalCoreNum 核（均值上取整），按 alignSize 对齐并 clamp 下限 alignSize
RANDOM_KERNEL_FN int64_t CalcPerCore(int64_t total, int64_t totalCoreNum, int64_t alignSize)
{
    int64_t avgPerCore = (total + totalCoreNum - 1) / totalCoreNum;
    int64_t perCore = (avgPerCore + alignSize - 1) / alignSize * alignSize;
    return perCore > alignSize ? perCore : alignSize;
}

// 分核数：clamp [1, totalCoreNum]
RANDOM_KERNEL_FN int64_t CalcUsedCoreNum(int64_t total, int64_t perCore, int64_t totalCoreNum)
{
    int64_t usedCoreNum = (total + perCore - 1) / perCore;
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }
    if (usedCoreNum > totalCoreNum) {
        usedCoreNum = totalCoreNum;
    }
    return usedCoreNum;
}

// 块表 UB 字节数（按 32 字节对齐）
RANDOM_KERNEL_FN int64_t SplitTableBytes(int64_t blockCount)
{
    int64_t bytes = blockCount * static_cast<int64_t>(sizeof(RandomSimdSplitBlock));
    return (bytes + RANDOM_ALIGN_32 - 1) / RANDOM_ALIGN_32 * RANDOM_ALIGN_32;
}

class RandomSimdTilingDataBase {
public:
    // —— 公共字段 ——
    int64_t usedCoreNum = 0;
    int64_t outputSize = 0;
    int64_t totalThreads = 0;
    int64_t vec = 0; // 模式分派基础参数：vec = 1 非连续，vec = 2/4/8 连续
    int64_t randNum = 0; // philox 4 个输出的消费分组数 = 每 batch 槽数（vec 非连续即每轮行数；2 或 4）
    int64_t coreAlignSize = 0; // 分核对齐粒度（块内 perCoreRows 的对齐粒度）

    // —— vec 非连续分片（vec == 1 时有效）——
    int64_t totalRows = 0;    // 以 randNum * totalThreads 为块切分后的总列数
    int64_t perCoreRows = 0;  // 每核分到的列数（coreAlignSize 粒度对齐）
    int64_t ubFactorRows = 0; // 单次 UB 处理的列数（ubAlignSize 粒度对齐）

    // —— vec 连续分片（vec == 2/4/8 时有效）——
    int64_t perCoreElements = 0;  // 每核处理的元素数（coreAlignSize 粒度对齐）
    int64_t ubFactorElements = 0; // 单次 UB 处理的元素数（ubAlignSize 粒度对齐）

    // —— split 分块（非连续算子大 tensor 时有效）——
    // 块表不随 tiling data 下发（kernel 按 splitBlockCount 重算）；usedCoreNum split 时
    // = totalCoreNum（启动全核、小块核守卫空转，兼作块内分核除数）；块 gmOffset 不下发
    // （按前块 outputSize 推进）；ubFactorRows 各块共用
    int64_t splitBlockCount = 0;

    std::string DumpTilingInfo() const
    {
        std::ostringstream info;
        info << "[RandomSimdTilingData] "
             << "usedCoreNum: " << usedCoreNum << ", outputSize: " << outputSize << ", totalThreads: " << totalThreads
             << ", vec: " << vec << ", randNum: " << randNum << ", coreAlignSize: " << coreAlignSize
             << ", totalRows: " << totalRows << ", perCoreRows: " << perCoreRows << ", ubFactorRows: " << ubFactorRows
             << ", perCoreElements: " << perCoreElements << ", ubFactorElements: " << ubFactorElements
             << ", splitBlockCount: " << splitBlockCount;
        return info.str();
    }
};

#endif // RANDOM_SIMD_TILING_DATA_ARCH35_H
