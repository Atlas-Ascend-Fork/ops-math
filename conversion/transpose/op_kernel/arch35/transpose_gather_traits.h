/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file transpose_gather_traits.h
 * \brief 离散访存（Gather/Scatter）路径的编译期类型适配（kernel 侧，仅依赖 kernel 环境）
 *
 * 本文件定义根据"元素类型 T"在编译期确定的离散访存相关类型与长度推导，供
 * 依赖 RegBase Gather/Scatter 索引的 kernel 策略复用：
 *   - RangeType：索引计算类型（Arange/Div/Mul/Adds 等 Reg 指令的运算类型）
 *   - IdxType：硬件索引类型（Gather/Scatter 的索引寄存器类型）
 *   - CastType：8bit Cast 类型（配合 DIST_PACK_B16 存储模式）
 *   - MaskType：Mask 寄存器类型（UpdateMask/CreateMask 的模板参数）
 *   - CAST_VREG_ELEMS / IDX_VREG_ELEMS：数据 / 索引向量寄存器元素数
 *   - STORE_DIST / REG_TRAIT：输出存储分布与寄存器模式
 *
 * 命名约定：字节数用 *_BYTES 后缀，元素数用 *_ELEMS 后缀，避免混淆。
 *
 * 推导规则（以元素字节宽度为准）：
 *   - 索引计算类型 RangeType：字节宽度 <= 2B → int16_t，否则 int32_t
 *   - 索引类型 IdxType：字节宽度 <= 2B → uint16_t，否则 uint32_t
 *   - Cast 类型 CastType：8bit 需 Cast 到 16bit（uint8_t→uint16_t / int8_t→int16_t）
 *     其余类型 CastType = T
 *
 * VREG 大小通过公共 API 获取，不在此处写死：
 *   - 向量寄存器大小：Ops::Base::GetVRegSize()（op_kernel/platform_util.h）
 *
 * 本文件依赖 kernel 专用头（platform_util.h），仅供 kernel 侧 include。
 * 所有类型/长度推导均在编译期完成，避免在热路径上增加运行时判断。
 */
#ifndef KERNEL_TRANSPOSE_GATHER_TRAITS_H_
#define KERNEL_TRANSPOSE_GATHER_TRAITS_H_

#include <cstdint>
#include <type_traits>

#include "op_kernel/platform_util.h"
#include "transpose_gather_constants.h"

namespace Transpose {

/**
 * @brief 离散访存（Gather/Scatter）编译期类型适配（kernel 侧直接实例化）
 *
 * @tparam T         数据元素类型
 * @tparam USE_REG_2 是否使用 2 个向量寄存器（B8 等场景需 2 个 reg 解包）
 */
template <typename T, bool USE_REG_2 = false>
struct DiscreteAccessTraits {
    // 索引计算类型：小元素宽度用 16bit 以节省寄存器/提高吞吐，其余用 32bit 防止偏移溢出。
    using RangeType = std::conditional_t<sizeof(T) <= sizeof(int16_t), int16_t, int32_t>;
    // 硬件 gather/scatter 索引类型：与 RangeType 同宽的无符号类型，避免地址被符号扩展。
    using IdxType = std::conditional_t<sizeof(T) <= sizeof(int16_t), uint16_t, uint32_t>;
    // Cast 类型：8bit 类型需经 16bit 加载/存储以匹配硬件 unpack/pack 粒度，其他类型保持原宽。
    using CastType = std::conditional_t<sizeof(T) == NsTransposeGather::GATHER_ELEM_BYTES_1,
                                        std::conditional_t<std::is_same_v<T, uint8_t>, uint16_t, int16_t>, T>;
    // 仅当显式启用双寄存器且元素为 64bit 时使用 2-reg，其余类型始终占用单寄存器。
    static constexpr AscendC::Reg::RegTrait REG_TRAIT = (USE_REG_2 && sizeof(T) == sizeof(int64_t)) ?
                                                            AscendC::Reg::RegTraitNumTwo :
                                                            AscendC::Reg::RegTraitNumOne;
    // Mask 粒度跟随 CastType 按寄存器数均分后的元素宽度，确保 64bit/双寄存器场景掩码位宽正确。
    static constexpr uint32_t MASK_ELEM_SIZE = sizeof(CastType) / REG_TRAIT.REG_NUM;
    // 掩码类型
    using MaskType = std::conditional_t<MASK_ELEM_SIZE == sizeof(int64_t), uint64_t,
                                        std::conditional_t<(MASK_ELEM_SIZE <= sizeof(int16_t)), uint16_t, uint32_t>>;
    // 输出存储分布：8bit 走 pack 分布，其他类型使用普通连续分布。
    static constexpr AscendC::Reg::StoreDist STORE_DIST = (sizeof(T) == NsTransposeGather::GATHER_ELEM_BYTES_1) ?
                                                              AscendC::Reg::StoreDist::DIST_PACK_B16 :
                                                              AscendC::Reg::StoreDist::DIST_NORM;

    // 数据寄存器单次可容纳的元素数：双寄存器时按寄存器数翻倍。
    static constexpr uint32_t CAST_VREG_ELEMS = static_cast<uint32_t>(Ops::Base::GetVRegSize() / sizeof(CastType)) *
                                                REG_TRAIT.REG_NUM;
    // 索引寄存器单次元素数：索引生成/加载始终按单寄存器 RangeType 计算，不随数据双寄存器翻倍。
    static constexpr uint32_t IDX_VREG_ELEMS = static_cast<uint32_t>(Ops::Base::GetVRegSize() / sizeof(RangeType));
};

} // namespace Transpose

#endif // KERNEL_TRANSPOSE_GATHER_TRAITS_H_
