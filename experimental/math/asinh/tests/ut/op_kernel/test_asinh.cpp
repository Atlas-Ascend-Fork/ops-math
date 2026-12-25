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
 * \file test_asinh.cpp
 * \brief
 */

#include "../../../op_kernel/asinh.cpp"
#include <array>
#include <cmath>
#include <cstring>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstdlib>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

using namespace std;

class AsinhTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "AsinhTest SetUp\n" << endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./asinh_data/");
    }
    static void TearDownTestCase() { cout << "AsinhTest TearDown\n" << endl; }

private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string AsinhTest::rootPath = "../../../../";
const std::string AsinhTest::dataPath = rootPath + "experimental/math/asinh/tests/ut/op_kernel/asinh_data";

TEST_F(AsinhTest, test_case_0)
{
    size_t xByteSize = 32 * 32 * 32 * 17 * sizeof(float);
    size_t yByteSize = 32 * 32 * 32 * 17 * sizeof(float);
    size_t tiling_data_size = sizeof(AsinhTilingData);
    uint32_t blockDim = 40;

    system("cd ./asinh_data/ && python3 gen_data.py '(32, 32, 32, 7)' 'float32'");
    std::string fileName = "./asinh_data/float32_input_asinh.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    ReadFile(fileName, xByteSize, x, xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    AsinhTilingData* tilingDatafromBin = reinterpret_cast<AsinhTilingData*>(tiling);
    tilingDatafromBin->formerCoreNum = 16;
    tilingDatafromBin->tailCoreNum = 24;
    tilingDatafromBin->formerCoreDataNum = 13927;
    tilingDatafromBin->tailCoreDataNum = 13926;
    tilingDatafromBin->formerCoreLoopCount = 3;
    tilingDatafromBin->formerCoreFormerDataNum = 6144; // 测试发现CPU上做Select选择的时候如果单片数据超过256字节会出错
    tilingDatafromBin->formerCoreTailDataNum = 1639; // 测试发现CPU上做Select选择的时候如果单片数据超过256字节会出错
    tilingDatafromBin->tailCoreLoopCount = 3;
    tilingDatafromBin->tailCoreFormerDataNum = 6144;
    tilingDatafromBin->tailCoreTailDataNum = 1638;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF(asinh<float>, blockDim, x, y, workspace, (uint8_t*)(tilingDatafromBin));

    fileName = "./asinh_data/float32_output_asinh.bin";
    WriteFile(fileName, y, yByteSize);

    // 释放资源
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);

    system("cd ./asinh_data/ && python3 compare_data.py 'float32'");
    free(path_);
}

TEST_F(AsinhTest, test_small_golden_and_zero_loop_empty)
{
    constexpr size_t elemNum = 100;
    constexpr size_t byteSize = elemNum * sizeof(float);

    auto* x = reinterpret_cast<float*>(AscendC::GmAlloc(byteSize));
    auto* y = reinterpret_cast<float*>(AscendC::GmAlloc(byteSize));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto* tiling = reinterpret_cast<AsinhTilingData*>(AscendC::GmAlloc(sizeof(AsinhTilingData)));

    for (size_t i = 0; i < elemNum; ++i) {
        x[i] = static_cast<float>(static_cast<int>(i) - 50) * 0.08f;
        y[i] = -999.0f;
    }

    *tiling = AsinhTilingData{};
    tiling->formerCoreNum = 1;
    tiling->formerCoreDataNum = elemNum;
    tiling->formerCoreLoopCount = 1;
    tiling->formerCoreFormerDataNum = elemNum;
    tiling->formerCoreTailDataNum = elemNum;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(asinh<float>, 1, reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(y), workspace,
                reinterpret_cast<uint8_t*>(tiling));

    for (size_t i = 0; i < elemNum; ++i) {
        EXPECT_NEAR(y[i], std::asinh(x[i]), 1e-3f) << "Mismatch at index " << i;
    }

    std::memset(y, 0x5A, byteSize);
    tiling->formerCoreDataNum = 0;
    tiling->formerCoreLoopCount = 0;
    tiling->formerCoreFormerDataNum = 0;
    tiling->formerCoreTailDataNum = 0;
    ICPU_RUN_KF(asinh<float>, 1, reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(y), workspace,
                reinterpret_cast<uint8_t*>(tiling));

    const auto* yBytes = reinterpret_cast<const uint8_t*>(y);
    for (size_t i = 0; i < byteSize; ++i) {
        EXPECT_EQ(yBytes[i], 0x5A);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
