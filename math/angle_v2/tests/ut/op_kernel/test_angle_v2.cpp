/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cmath>
#include <limits>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_host/angle_v2_tiling.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void angle_v2(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
class angle_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "angle_v2_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "angle_v2_test TearDown\n" << endl; }
};

TEST_F(angle_v2_test, test_case_fp32)
{
    uint32_t totalLength = 8;

    // inputs
    size_t x_size = totalLength * sizeof(float);
    size_t y_size = totalLength * sizeof(float);
    size_t tiling_data_size = sizeof(AngleV2TilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t numBlocks = 1;
    system("cp -r ../../../../math/angle_v2/tests/ut/op_kernel/angle_v2_data ./");
    system("chmod -R 755 ./angle_v2_data/");
    system("cd ./angle_v2_data/ && rm -rf ./*bin");
    system("cd ./angle_v2_data/ && python3 gen_data.py 8 float32");
    system("cd ./angle_v2_data/ && python3 gen_tiling.py 8 float32");

    char* path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/angle_v2_data/input_x.bin", x_size, x, x_size);
    ReadFile(path + "/angle_v2_data/tiling.bin", tiling_data_size, tiling, tiling_data_size);

    AngleV2TilingData* tilingDatafromBin = reinterpret_cast<AngleV2TilingData*>(tiling);
    tilingDatafromBin->totalLength = 8;
    tilingDatafromBin->formerNum = 0;
    tilingDatafromBin->tailNum = 1;
    tilingDatafromBin->formerLength = 8;
    tilingDatafromBin->tailLength = 8;
    tilingDatafromBin->alignNum = 8;
    tilingDatafromBin->totalLengthAligned = 8;
    tilingDatafromBin->tileLength = 6464;
    tilingDatafromBin->dataPerRepeat = 64;

    auto angle_v2_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::angle_v2(x, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(2);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(angle_v2_kernel, numBlocks, x, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(angle_v2_test, test_case_complex64_signed_zero)
{
    constexpr uint32_t totalLength = 16;
    constexpr float kPi = 3.14159265358979323846f;
    constexpr float kPiByFour = 0.78539816339744830962f;
    constexpr float kInf = std::numeric_limits<float>::infinity();
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

    // Interleaved complex64 pairs: (real, imag)
    const std::array<float, totalLength * 2> inputPairs = {
        -1.0f, -0.0f, // -> -pi
        1.0f,  -0.0f, // -> -0.0
        -0.0f, 0.0f,  // -> +pi
        -0.0f, -0.0f, // -> -pi
        0.0f,  -0.0f, // -> -0.0
        -kInf, -0.0f, // -> -pi
        kInf,  -0.0f, // -> -0.0
        kNan,  -0.0f, // -> NaN
        1.0f,  0.0f,  // -> +0.0
        0.0f,  0.0f,  // -> +0.0
        -1.0f, 0.0f,  // -> +pi
        kInf,  0.0f,  // -> +0.0
        -kInf, 0.0f,  // -> +pi
        kNan,  0.0f,  // -> NaN
        1.0f,  1.0f,  // -> +pi/4
        -1.0f, -1.0f, // -> -3*pi/4
    };
    const std::array<float, totalLength> expected = {-kPi, -0.0f, kPi, -kPi, -0.0f, -kPi, -0.0f,     kNan,
                                                     0.0f, 0.0f,  kPi, 0.0f, kPi,   kNan, kPiByFour, -3.0f * kPiByFour};

    size_t x_size = totalLength * 2 * sizeof(float);
    size_t y_size = totalLength * sizeof(float);
    size_t tiling_data_size = sizeof(AngleV2TilingData);

    auto* x = reinterpret_cast<float*>(AscendC::GmAlloc(x_size));
    auto* y = reinterpret_cast<float*>(AscendC::GmAlloc(y_size));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(1024 * 16 * 1024));
    auto* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(tiling_data_size));
    memset(tiling, 0, tiling_data_size);
    memcpy(x, inputPairs.data(), x_size);

    auto* tilingData = reinterpret_cast<AngleV2TilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->formerNum = 1;
    tilingData->tailNum = 0;
    tilingData->formerLength = totalLength;
    tilingData->tailLength = 0;
    tilingData->alignNum = 8;
    tilingData->totalLengthAligned = totalLength;
    tilingData->tileLength = 1024;
    tilingData->dataPerRepeat = 64;

    auto angle_v2_kernel = [](GM_ADDR xAddr, GM_ADDR yAddr, GM_ADDR wsAddr, GM_ADDR tAddr) {
        ::angle_v2(xAddr, yAddr, wsAddr, tAddr);
    };

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(angle_v2_kernel, 1, reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(y), workspace, tiling);

    for (uint32_t i = 0; i < totalLength; ++i) {
        if (std::isnan(expected[i])) {
            EXPECT_TRUE(std::isnan(y[i])) << "index " << i;
        } else {
            EXPECT_NEAR(y[i], expected[i], 1e-5f) << "index " << i;
            EXPECT_EQ(std::signbit(y[i]), std::signbit(expected[i])) << "signbit mismatch at index " << i;
        }
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

#if ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 9201))
TEST_F(angle_v2_test, test_case_bf16)
{
    uint32_t totalLength = 16;

    // inputs
    size_t x_size = totalLength * sizeof(uint16_t);
    size_t y_size = totalLength * sizeof(uint16_t);
    size_t tiling_data_size = sizeof(AngleV2TilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t numBlocks = 1;
    system("cp -r ../../../../math/angle_v2/tests/ut/op_kernel/angle_v2_data ./");
    system("chmod -R 755 ./angle_v2_data/");
    system("cd ./angle_v2_data/ && rm -rf ./*bin");
    system("cd ./angle_v2_data/ && python3 gen_data.py 16 bfloat16");
    system("cd ./angle_v2_data/ && python3 gen_tiling.py 16 bfloat16");

    char* path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/angle_v2_data/input_x.bin", x_size, x, x_size);
    ReadFile(path + "/angle_v2_data/tiling.bin", tiling_data_size, tiling, tiling_data_size);

    AngleV2TilingData* tilingDatafromBin = reinterpret_cast<AngleV2TilingData*>(tiling);
    tilingDatafromBin->totalLength = 16;
    tilingDatafromBin->formerNum = 1;
    tilingDatafromBin->tailNum = 47;
    tilingDatafromBin->formerLength = 16;
    tilingDatafromBin->tailLength = 0;
    tilingDatafromBin->alignNum = 16;
    tilingDatafromBin->totalLengthAligned = 16;
    tilingDatafromBin->tileLength = 12160;
    tilingDatafromBin->dataPerRepeat = 128;

    auto angle_v2_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::angle_v2(x, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(10);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(angle_v2_kernel, numBlocks, x, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}
#endif
