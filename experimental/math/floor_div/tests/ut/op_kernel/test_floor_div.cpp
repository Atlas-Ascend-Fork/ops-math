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
 * \file test_floor_div.cpp
 * \brief
 */

#include <array>
#include <cmath>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

#include "../../../op_kernel/floor_div.cpp"

using namespace std;

extern "C" __global__ __aicore__ void floor_div(GM_ADDR c, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace,
                                                GM_ADDR tiling);

class FloorDivTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "floor_div_test SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system("echo \"here is \" && pwd");
        system(cmd.c_str());
        system("chmod -R 755 ./floor_div_data/");
    }
    static void TearDownTestCase() { std::cout << "floor_div_test TearDown" << std::endl; }

private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string FloorDivTest::rootPath = "../../../../";
const std::string FloorDivTest::dataPath = rootPath + "experimental/math/floor_div/tests/ut/op_kernel/floor_div_data";

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    return (a + b - 1) / b * b;
}

TEST_F(FloorDivTest, test_case_float16_1)
{
    uint32_t blockDim = 1;
    system("cd ./floor_div_data/ && python3 gen_data.py '(128, 64)' 'float16'");
    uint32_t dataCount = 128 * 64;
    size_t inputByteSize = dataCount * sizeof(half);

    std::string x1_fileName = "./floor_div_data/float16_input_t1_floor_div.bin";
    std::string x2_fileName = "./floor_div_data/float16_input_t2_floor_div.bin";

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));

    ReadFile(x1_fileName, inputByteSize, x1, inputByteSize);
    ReadFile(x2_fileName, inputByteSize, x2, inputByteSize);

    size_t outputByteSize = dataCount * sizeof(half);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    size_t workspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(FloorDivTilingData));

    FloorDivTilingData* tilingData = reinterpret_cast<FloorDivTilingData*>(tiling);

    tilingData->smallCoreDataNum = 8192;
    tilingData->bigCoreDataNum = 8208;
    tilingData->finalBigTileNum = 1;
    tilingData->finalSmallTileNum = 1;
    tilingData->tileDataNum = 8192;
    tilingData->smallTailDataNum = 8192;
    tilingData->bigTailDataNum = 8208;
    tilingData->tailBlockNum = 0;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto func = floor_div<ELEMENTWISE_TPL_SCH_MODE_3>;
    ICPU_RUN_KF(func, blockDim, x1, x2, y, workspace, (uint8_t*)(tilingData));

    std::string fileName = "./floor_div_data/float16_output_t_floor_div.bin";
    WriteFile(fileName, y, outputByteSize);

    AscendC::GmFree((void*)(x1));
    AscendC::GmFree((void*)(x2));
    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    int ret = system("cd ./floor_div_data/ && python3 compare_data.py 'float16'");
    EXPECT_EQ(ret, 0);
}

TEST_F(FloorDivTest, test_case_float32_1)
{
    uint32_t blockDim = 1;
    system("cd ./floor_div_data/ && python3 gen_data.py '(128, 64)' 'float32'");
    uint32_t dataCount = 128 * 64;
    size_t inputByteSize = dataCount * sizeof(float);

    std::string x1_fileName = "./floor_div_data/float32_input_t1_floor_div.bin";
    std::string x2_fileName = "./floor_div_data/float32_input_t2_floor_div.bin";

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));

    ReadFile(x1_fileName, inputByteSize, x1, inputByteSize);
    ReadFile(x2_fileName, inputByteSize, x2, inputByteSize);

    size_t outputByteSize = dataCount * sizeof(float);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    size_t workspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(FloorDivTilingData));

    FloorDivTilingData* tilingData = reinterpret_cast<FloorDivTilingData*>(tiling);

    tilingData->smallCoreDataNum = 8192;
    tilingData->bigCoreDataNum = 8208;
    tilingData->finalBigTileNum = 1;
    tilingData->finalSmallTileNum = 1;
    tilingData->tileDataNum = 8192;
    tilingData->smallTailDataNum = 8192;
    tilingData->bigTailDataNum = 8200;
    tilingData->tailBlockNum = 0;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto func = floor_div<ELEMENTWISE_TPL_SCH_MODE_0>;
    ICPU_RUN_KF(func, blockDim, x1, x2, y, workspace, (uint8_t*)(tilingData));

    std::string fileName = "./floor_div_data/float32_output_t_floor_div.bin";
    WriteFile(fileName, y, outputByteSize);

    AscendC::GmFree((void*)(x1));
    AscendC::GmFree((void*)(x2));
    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    int ret = system("cd ./floor_div_data/ && python3 compare_data.py 'float32'");
    EXPECT_EQ(ret, 0);
}

TEST_F(FloorDivTest, multi_tile_int8_and_empty_tensor_noop)
{
    constexpr uint32_t totalElems = 256U;
    constexpr uint32_t tileElems = 64U;
    auto* x1 = static_cast<int8_t*>(AscendC::GmAlloc(totalElems));
    auto* x2 = static_cast<int8_t*>(AscendC::GmAlloc(totalElems));
    auto* y = static_cast<int8_t*>(AscendC::GmAlloc(totalElems));
    auto* ws = static_cast<uint8_t*>(AscendC::GmAlloc(32U));
    auto* tl = static_cast<FloorDivTilingData*>(AscendC::GmAlloc(sizeof(FloorDivTilingData)));

    for (uint32_t i = 0; i < totalElems; ++i) {
        x1[i] = static_cast<int8_t>(-40 + static_cast<int32_t>(i % 81U));
        x2[i] = static_cast<int8_t>((i % 2U == 0U) ? 3 : -5);
        y[i] = 127;
    }
    x1[0] = -128;
    x2[0] = -1;
    x1[1] = 0;
    x2[1] = 0;
    x1[2] = -5;
    x2[2] = 0;
    *tl = FloorDivTilingData{};
    tl->bigCoreDataNum = totalElems;
    tl->finalBigTileNum = 4;
    tl->tileDataNum = tileElems;
    tl->bigTailDataNum = tileElems;
    tl->tailBlockNum = 1;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto int8Func = floor_div<ELEMENTWISE_TPL_SCH_MODE_2>;
    ICPU_RUN_KF(int8Func, 2, reinterpret_cast<uint8_t*>(x1), reinterpret_cast<uint8_t*>(x2),
                reinterpret_cast<uint8_t*>(y), ws, reinterpret_cast<uint8_t*>(tl));
    EXPECT_EQ(static_cast<int32_t>(y[0]), 127);
    EXPECT_EQ(static_cast<int32_t>(y[1]), 0);
    EXPECT_EQ(static_cast<int32_t>(y[2]), 0);
    for (uint32_t i = 3; i < totalElems; ++i) {
        const float q = std::floor(static_cast<float>(x1[i]) / static_cast<float>(x2[i]));
        EXPECT_EQ(static_cast<int32_t>(y[i]), static_cast<int32_t>(q)) << "idx=" << i;
    }

    *tl = FloorDivTilingData{};
    y[0] = 42;
    auto fp32Func = floor_div<ELEMENTWISE_TPL_SCH_MODE_0>;
    ICPU_RUN_KF(fp32Func, 1, reinterpret_cast<uint8_t*>(x1), reinterpret_cast<uint8_t*>(x2),
                reinterpret_cast<uint8_t*>(y), ws, reinterpret_cast<uint8_t*>(tl));
    EXPECT_EQ(y[0], 42);

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(ws);
    AscendC::GmFree(tl);
}
