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
 * \file test_bitwise_and_tiling_arch35.cpp
 * \brief bitwise_and arch35 tiling UT
 */

#include <iostream>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../../../op_host/arch35/bitwise_and_tiling.h"

using namespace std;
using namespace ge;

class BitwiseAndTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BitwiseAndTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BitwiseAndTilingTest TearDown" << std::endl; }
};

// 文档声明（README）：BOOL 被 kernel 侧 tiling 拒绝（OP_LOGE_FOR_INVALID_DTYPE，EZ0019）；仅 aclnn 层将 BOOL
// 转为逻辑与。
TEST_F(BitwiseAndTilingTest, bitwise_and_bool_rejected)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::TilingContextPara tilingContextPara("BitwiseAnd",
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}
