/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include "gtest/gtest.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "opdev/platform.h"
#include "../../../op_api/aclnn_left_shift.h"

using namespace op;
using namespace std;

namespace {
class PlatformScope {
public:
    explicit PlatformScope(op::SocVersion soc)
        : soc_(op::GetCurrentPlatformInfo().GetSocVersion()), arch_(op::GetCurrentPlatformInfo().GetCurNpuArch())
    {
        // SetPlatformNpuArch(DAV_2201) also selects the representative A2 SoC.
        // Select the SoC itself so ASCEND910_93 is not silently replaced by A2.
        op::SetPlatformSocVersion(soc);
    }
    ~PlatformScope()
    {
        op::SetPlatformSocVersion(soc_);
        // Restore an explicit non-default architecture only when necessary.
        // Unconditionally setting DAV_2201 here would replace a saved A3 SoC.
        if (op::GetCurrentPlatformInfo().GetCurNpuArch() != arch_) {
            op::SetPlatformNpuArch(arch_);
        }
    }

private:
    op::SocVersion soc_;
    NpuArch arch_;
};
const array<aclDataType, 8> kTypes = {ACL_INT8,  ACL_INT16,  ACL_INT32,  ACL_INT64,
                                      ACL_UINT8, ACL_UINT16, ACL_UINT32, ACL_UINT64};
bool IsWideUnsigned(aclDataType type) { return type == ACL_UINT16 || type == ACL_UINT32 || type == ACL_UINT64; }
aclnnStatus Expected(aclDataType self, aclDataType shift, aclDataType out)
{
    if (find(kTypes.begin(), kTypes.end(), out) == kTypes.end()) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return self != shift && (IsWideUnsigned(self) || IsWideUnsigned(shift)) ? ACLNN_ERR_PARAM_INVALID : ACLNN_SUCCESS;
}
template <typename T>
void CheckScalarPromotion(T count, aclDataType countType)
{
    for (auto selfType : kTypes) {
        auto self = TensorDesc({0}, selfType, ACL_FORMAT_ND);
        auto out = TensorDesc({0}, selfType, ACL_FORMAT_ND);
        auto shift = ScalarDesc(count);
        auto ut = OP_API_UT(aclnnLeftShifts, INPUT(self, shift), OUTPUT(out));
        uint64_t bytes = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), Expected(selfType, countType, selfType))
            << selfType << ":" << countType;
    }
}
} // namespace
TEST(LeftShiftEmptyPromotion, TensorDtypeMatrix)
{
    PlatformScope platform(op::SocVersion::ASCEND910B);
    for (auto selfType : kTypes) {
        for (auto countType : kTypes) {
            auto self = TensorDesc({0}, selfType, ACL_FORMAT_ND);
            auto count = TensorDesc({0}, countType, ACL_FORMAT_ND);
            auto out = TensorDesc({0}, selfType, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnLeftShift, INPUT(self, count), OUTPUT(out));
            uint64_t bytes = 0;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), Expected(selfType, countType, selfType))
                << selfType << ":" << countType;
        }
    }
}
TEST(LeftShiftEmptyPromotion, ScalarDtypeMatrix)
{
    PlatformScope platform(op::SocVersion::ASCEND910B);
    CheckScalarPromotion(int8_t{2}, ACL_INT8);
    CheckScalarPromotion(int16_t{2}, ACL_INT16);
    CheckScalarPromotion(int32_t{2}, ACL_INT32);
    CheckScalarPromotion(int64_t{2}, ACL_INT64);
    CheckScalarPromotion(uint8_t{2}, ACL_UINT8);
    CheckScalarPromotion(uint16_t{2}, ACL_UINT16);
    CheckScalarPromotion(uint32_t{2}, ACL_UINT32);
    CheckScalarPromotion(uint64_t{2}, ACL_UINT64);
}
TEST(LeftShiftEmptyPromotion, NonemptyInvalidControl)
{
    PlatformScope platform(op::SocVersion::ASCEND910B);
    auto self = TensorDesc({2}, ACL_INT8, ACL_FORMAT_ND);
    auto out = TensorDesc({2}, ACL_INT8, ACL_FORMAT_ND);
    auto count = ScalarDesc(uint16_t{2});
    auto ut = OP_API_UT(aclnnLeftShifts, INPUT(self, count), OUTPUT(out));
    uint64_t bytes = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), ACLNN_ERR_PARAM_INVALID);
}

TEST(LeftShiftEmptyPromotion, TensorIndependentOutputDtypes)
{
    PlatformScope platform(op::SocVersion::ASCEND910B);
    for (auto outType : {ACL_INT8, ACL_INT32, ACL_INT64, ACL_FLOAT, ACL_BOOL}) {
        auto self = TensorDesc({0}, ACL_INT8, ACL_FORMAT_ND);
        auto count = TensorDesc({0}, ACL_INT8, ACL_FORMAT_ND);
        auto out = TensorDesc({0}, outType, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnLeftShift, INPUT(self, count), OUTPUT(out));
        uint64_t bytes = 1;
        const auto expected = Expected(ACL_INT8, ACL_INT8, outType);
        EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), expected) << outType;
        if (expected == ACLNN_SUCCESS) {
            EXPECT_EQ(bytes, 0U);
        }
    }
}
TEST(LeftShiftEmptyPromotion, ScalarIndependentOutputDtypes)
{
    PlatformScope platform(op::SocVersion::ASCEND910B);
    for (auto outType : {ACL_INT8, ACL_INT32, ACL_INT64, ACL_FLOAT, ACL_BOOL}) {
        auto self = TensorDesc({0}, ACL_INT8, ACL_FORMAT_ND);
        auto count = ScalarDesc(int8_t{2});
        auto out = TensorDesc({0}, outType, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnLeftShifts, INPUT(self, count), OUTPUT(out));
        uint64_t bytes = 1;
        const auto expected = Expected(ACL_INT8, ACL_INT8, outType);
        EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), expected) << outType;
        if (expected == ACLNN_SUCCESS) {
            EXPECT_EQ(bytes, 0U);
        }
    }
}

TEST(LeftShiftEmptyPromotion, ScopePreservesA3AcrossNestedPlatformSelection)
{
    const auto previousSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    const auto previousArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    {
        PlatformScope outer(op::SocVersion::ASCEND910_93);
        ASSERT_EQ(op::GetCurrentPlatformInfo().GetSocVersion(), op::SocVersion::ASCEND910_93);
        {
            PlatformScope inner(op::SocVersion::ASCEND950);
            EXPECT_EQ(op::GetCurrentPlatformInfo().GetCurNpuArch(), NpuArch::DAV_3510);
        }
        EXPECT_EQ(op::GetCurrentPlatformInfo().GetSocVersion(), op::SocVersion::ASCEND910_93);
        EXPECT_EQ(op::GetCurrentPlatformInfo().GetCurNpuArch(), NpuArch::DAV_2201);
    }
    EXPECT_EQ(op::GetCurrentPlatformInfo().GetSocVersion(), previousSoc);
    EXPECT_EQ(op::GetCurrentPlatformInfo().GetCurNpuArch(), previousArch);
}
