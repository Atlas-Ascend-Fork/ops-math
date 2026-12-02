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
 * \file fusion_pass_common.cpp
 * \brief 把桩头编入 libopgraph_math.so，并在满足条件时登记 fe 融合 pass 名字。
 */

// 仅当编译 soc 属于 legacy 平台（ascend950/ascend350/ascend960dt/ascend960pr）时，当前 cpp 中的打桩注册内容才编入
#if defined(OP_GRAPH_MATH_LEGACY)

#include "version/ge-compiler_version.h"
#include "fe_fusion_pass_registry_stub.h"

#define GE_COMPILER_VERSION_900 90000000
// 编译期保护：构建环境 ge_compiler >= 9.0.0 才编入（运行时检查在 STUB_REG_PASS 宏内）
#if GE_COMPILER_VERSION_NUM >= GE_COMPILER_VERSION_900

// 登记 canndev 旧融合 pass 名字，名字/类型/attr 照抄 canndev 的 REG_PASS/REGISTER_PASS
// attr：FORBIDDEN_CLOSE=0x01、SINGLE_SCENE_OPEN=0x04；3 参 REGISTER_PASS 默认 0
// 只支持 kCompatibleInherited 阶段
// DropOutV3Split 已登记但当前不生效：不在 OPP 白名单 3510(ascend950) 内，待 OPP 补名单
STUB_REG_PASS("ReduceMeanWithCastFusionPass", fe::BUILT_IN_PREPARE_GRAPH_PASS, 0x05);
STUB_REG_PASS("PermuteFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x05);
STUB_REG_PASS("RandomUniformFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("TruncatedNormalFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("RandomStandardNormalFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("RandomUniformIntFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("DropOutV3FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x05);
STUB_REG_PASS("DropOutV3SplitFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x05);
STUB_REG_PASS("BernoulliFusionPass", fe::BUILT_IN_GRAPH_PASS, 0);
// HardMaxPass attr 0x01 = FORBIDDEN_CLOSE，与 canndev 原注册 REG_PASS("HardMaxPass", BUILT_IN_GRAPH_PASS,
// HardMaxPass, FORBIDDEN_CLOSE) 一致（禁止用户通过开关关闭该 pass），故与默认 0 的 MulAddNPass 不同
STUB_REG_PASS("HardMaxPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("ConcatToConcatDFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
// ASliceConcatV2：attr 0（canndev 原注册 REGISTER_PASS("ASliceConcatV2FusionPass", BUILT_IN_GRAPH_PASS,
// Concatv2SliceFusionPass) 为 3 参形式，无 FORBIDDEN_CLOSE）；实现由 conversion/concat_v2 的
// ASliceConcatV2FusionPass 以 kCompatibleInherited 注册提供，且在 OPP 白名单 3510(ascend950) 内。
// 2026-11-24 该融合规则已从运行时 FE 名单下线，靠本桩重新登记名字后接管生效。
STUB_REG_PASS("ASliceConcatV2FusionPass", fe::BUILT_IN_GRAPH_PASS, 0);
// MulAddN：math 侧 Stage=kCompatibleInherited，且在 OPP 白名单 3510(ascend950) 内，登记后生效
STUB_REG_PASS("MulAddNPass", fe::BUILT_IN_GRAPH_PASS, 0);
STUB_REG_PASS("TopKFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("Globalavgpoolpass", fe::BUILT_IN_GRAPH_PASS, 0x01);

#endif // GE_COMPILER_VERSION_NUM >= GE_COMPILER_VERSION_900
#endif // OP_GRAPH_MATH_LEGACY
