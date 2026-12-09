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
 * \file test_aclnn_snake_beta.cpp
 * \brief aclnn eager-mode test case for SnakeBeta.
 *
 *   y[b, c, t] = x[b, c, t] + inv_beta[c] * sin(alpha[c] * x[b, c, t])^2
 *
 * The reference is an fp32 host golden evaluated on exactly the fp16 payload the device receives
 * (the host rounds x to fp16 first, then the golden atf16->f32 expands that same rounded value), with
 * a single rounding of the result to fp16. The tolerance matches the fp16 output spacing.
 *
 * Mismatch detection treats a non-finite device value (NaN or +-Inf) as a hard failure: a bare
 * `err > tolerance` test would silently accept NaN, because every comparison against NaN is false.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_snake_beta.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

// fp16 output spacing near |y| <= ~50 is at most 0.03125; allow a couple of ULPs of slack.
constexpr double kAtol = 6e-3;
constexpr double kRtol = 2e-3;

// True when the device value `got` must be reported as a mismatch against `golden`.
//
// A non-finite `got` is always a failure: NaN would otherwise pass silently because every comparison
// with NaN is false. A non-finite `golden` is also a failure -- the reference producing NaN/Inf means
// the case itself is broken, and the `err` NaN that follows must not be allowed to mask that.
inline bool IsMismatch(double got, double golden)
{
    if (!std::isfinite(got) || !std::isfinite(golden)) {
        return true;
    }
    const double err = std::fabs(got - golden);
    return err > kAtol + kRtol * std::fabs(golden);
}

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

// Host golden in fp32 with a single rounding to fp16. `x` must already be the fp16 payload the device
// receives, expanded to float -- feeding the pre-rounding values would compare the kernel against a
// reference computed from different inputs and hide real errors.
std::vector<float> SnakeBetaGolden(const std::vector<float>& x, const std::vector<float>& alpha,
                                   const std::vector<float>& invBeta, int64_t b, int64_t c, int64_t t)
{
    std::vector<float> golden(x.size(), 0.0f);
    for (int64_t bi = 0; bi < b; bi++) {
        for (int64_t ci = 0; ci < c; ci++) {
            for (int64_t ti = 0; ti < t; ti++) {
                const int64_t idx = (bi * c + ci) * t + ti;
                const double xv = static_cast<double>(x[idx]);
                const double s = std::sin(static_cast<double>(alpha[ci]) * xv);
                golden[idx] = aclFloat16ToFloat(
                    aclFloatToFloat16(static_cast<float>(xv + static_cast<double>(invBeta[ci]) * s * s)));
            }
        }
    }
    return golden;
}

// Self-check for IsMismatch: a NaN / +Inf / -Inf device value must fail, a matching finite value must
// pass, and a non-finite reference must fail even when the device value is finite.
// Runs before any device work so a broken predicate fails the example by exit code alone.
int SelfCheckMismatch()
{
    struct Case {
        double got;
        double golden;
        bool expectMismatch;
        const char* what;
    };
    const Case cases[] = {
        {std::nan(""), 1.0, true, "got NaN vs finite golden"},
        {INFINITY, 1.0, true, "got +Inf vs finite golden"},
        {-INFINITY, 1.0, true, "got -Inf vs finite golden"},
        {1.0, std::nan(""), true, "finite got vs NaN golden"},
        {1.0, INFINITY, true, "finite got vs +Inf golden"},
        {0.5, 0.5, false, "exact match"},
        {0.5 + 1e-4, 0.5, false, "small error inside tolerance"},
        {0.5 + 1e-1, 0.5, true, "large error outside tolerance"},
    };
    int failures = 0;
    for (const auto& cs : cases) {
        const bool got = IsMismatch(cs.got, cs.golden);
        const bool ok = (got == cs.expectMismatch);
        if (!ok) {
            failures++;
        }
        // Print every case, not just failures: this is the evidence that NaN / +-Inf are actually
        // rejected rather than silently accepted, so it must be visible in a passing run too.
        LOG_PRINT("[self-check] %s: %s -> IsMismatch=%d (expected %d)\n", ok ? "ok  " : "FAIL", cs.what,
                  static_cast<int>(got), static_cast<int>(cs.expectMismatch));
    }
    LOG_PRINT("[self-check] IsMismatch predicate: %zu cases, %d failure(s) -> %s\n", sizeof(cases) / sizeof(cases[0]),
              failures, failures == 0 ? "pass" : "FAIL");
    return failures;
}

int RunOneCase(aclrtStream stream, int64_t B, int64_t C, int64_t T)
{
    LOG_PRINT("=== case B=%ld C=%ld T=%ld ===\n", B, C, T);
    std::vector<int64_t> xShape = {B, C, T};
    std::vector<int64_t> cShape = {C};

    std::vector<float> xHostData(GetShapeSize(xShape));
    for (size_t i = 0; i < xHostData.size(); i++) {
        xHostData[i] = static_cast<float>(static_cast<int64_t>(i % 37) - 18) * 0.05f;
    }
    std::vector<float> alphaHostData(GetShapeSize(cShape));
    std::vector<float> invBetaHostData(GetShapeSize(cShape));
    for (int64_t i = 0; i < C; i++) {
        alphaHostData[i] = 0.5f + static_cast<float>(i % 7) * 0.25f;
        invBetaHostData[i] = 0.25f + static_cast<float>(i % 5) * 0.5f;
    }

    // fp16 payloads are carried as aclFloat16 (uint16_t) so the device sees real half values.
    std::vector<aclFloat16> xHostHalf(xHostData.size());
    for (size_t i = 0; i < xHostData.size(); i++) {
        xHostHalf[i] = aclFloatToFloat16(xHostData[i]);
    }
    std::vector<aclFloat16> yHostHalf(GetShapeSize(xShape), aclFloatToFloat16(0.0f));

    // The reference must be built from the same fp16 payload the device gets, i.e. expand xHostHalf
    // back to float. Using xHostData here would compare against a golden computed from different
    // inputs: `(i%37-18)*0.05f` is not exactly representable in fp16.
    std::vector<float> xForGolden(xHostHalf.size());
    for (size_t i = 0; i < xHostHalf.size(); i++) {
        xForGolden[i] = aclFloat16ToFloat(xHostHalf[i]);
    }

    void* xDeviceAddr = nullptr;
    void* aDeviceAddr = nullptr;
    void* ibDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* alpha = nullptr;
    aclTensor* invBeta = nullptr;
    aclTensor* y = nullptr;

    auto ret = CreateAclTensor(xHostHalf, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(alphaHostData, cShape, &aDeviceAddr, aclDataType::ACL_FLOAT, &alpha);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(invBetaHostData, cShape, &ibDeviceAddr, aclDataType::ACL_FLOAT, &invBeta);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(yHostHalf, xShape, &yDeviceAddr, aclDataType::ACL_FLOAT16, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnSnakeBetaGetWorkspaceSize(x, alpha, invBeta, y, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnSnakeBetaGetWorkspaceSize failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg());
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d.\n", ret); return ret);
    }

    ret = aclnnSnakeBeta(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnSnakeBeta failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg());
              return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d.\n", ret); return ret);

    // Copy the raw halves back and expand to float for the comparison.
    const int64_t total = GetShapeSize(xShape);
    std::vector<aclFloat16> halfResult(total);
    ret = aclrtMemcpy(halfResult.data(), halfResult.size() * sizeof(aclFloat16), yDeviceAddr,
                      total * sizeof(aclFloat16), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

    const std::vector<float> golden = SnakeBetaGolden(xForGolden, alphaHostData, invBetaHostData, B, C, T);
    int64_t mismatch = 0;
    int64_t reported = 0;
    double maxAbsErr = 0.0;
    for (int64_t i = 0; i < total; i++) {
        const double got = static_cast<double>(aclFloat16ToFloat(halfResult[i]));
        const double err = std::fabs(got - static_cast<double>(golden[i]));
        if (IsMismatch(got, static_cast<double>(golden[i]))) {
            mismatch++;
            // Print the offending values (nan/inf show up as "nan"/"inf") plus their index.
            if (reported < 5) {
                reported++;
                LOG_PRINT("  mismatch idx=%ld got=%.9g golden=%.9g err=%.9g\n", (long)i, got,
                          static_cast<double>(golden[i]), err);
            }
        }
        if (std::isfinite(err)) {
            maxAbsErr = std::max(maxAbsErr, err);
        }
    }
    LOG_PRINT("[B=%ld C=%ld T=%ld] total %ld, mismatch %ld, maxAbsErr %.3e -> %s\n", B, C, T, (long)total,
              (long)mismatch, maxAbsErr, mismatch == 0 ? "pass" : "FAIL");

    aclDestroyTensor(x);
    aclDestroyTensor(alpha);
    aclDestroyTensor(invBeta);
    aclDestroyTensor(y);
    aclrtFree(xDeviceAddr);
    aclrtFree(aDeviceAddr);
    aclrtFree(ibDeviceAddr);
    aclrtFree(yDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    return mismatch == 0 ? 0 : 1;
}

int main(int argc, char** argv)
{
    // `--self-check` runs only the mismatch-predicate unit checks (no device needed) and exits with
    // their failure count; the default run does the self-check first and then the device cases.
    const bool selfCheckOnly = (argc > 1 && std::string(argv[1]) == "--self-check");
    const int selfCheckFailures = SelfCheckMismatch();
    if (selfCheckOnly) {
        return selfCheckFailures == 0 ? 0 : 1;
    }

    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    int failures = selfCheckFailures;
    // Small, real-audio T (not a multiple of 16), and two large-T shapes.
    failures += RunOneCase(stream, 1, 128, 308);
    failures += RunOneCase(stream, 1, 512, 4096);
    failures += RunOneCase(stream, 2, 512, 16384);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    LOG_PRINT("SnakeBeta example %s\n", failures == 0 ? "PASSED" : "FAILED");
    return failures == 0 ? 0 : 1;
}
