/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "aclnn/acl_meta.h"
#include "math/search_sorted/op_api/aclnn_searchsorted.h"
#include "opdev/make_op_executor.h"

namespace {
void ExpectInvalidScalarSearch(const aclScalar* scalar, const op::Shape& outShape,
                               op::DataType sequenceType = op::DataType::DT_INT64)
{
    auto allocator = CREATE_EXECUTOR();
    ASSERT_NE(allocator.get(), nullptr);
    auto sequence = allocator->AllocTensor(op::Shape{3}, sequenceType);
    auto out = allocator->AllocTensor(outShape, op::DataType::DT_INT64);
    ASSERT_NE(sequence, nullptr);
    ASSERT_NE(out, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto status = aclnnSearchSortedsGetWorkspaceSize(sequence, scalar, false, false, nullptr, out, &workspaceSize,
                                                     &executor);
    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(out->GetViewShape(), outShape);
}
} // namespace

TEST(SearchSortedsValidation, RejectsUnsupportedOriginalScalarType)
{
    bool boolScalarValue = true;
    uint32_t uint32ScalarValue = 1;
    constexpr uint16_t bf16BitsOfOne = 0x3f80;
    aclScalar boolean(&boolScalarValue, op::DataType::DT_BOOL);
    aclScalar unsignedValue(&uint32ScalarValue, op::DataType::DT_UINT32);
    aclScalar bf16(&bf16BitsOfOne, op::DataType::DT_BF16);
    for (const auto* scalar : {&boolean, &unsignedValue, &bf16}) {
        SCOPED_TRACE(static_cast<int>(scalar->GetDataType()));
        ExpectInvalidScalarSearch(scalar, op::Shape{1});
    }
}

TEST(SearchSortedsValidation, RejectsUnsupportedSequenceType)
{
    int64_t scalarValue = 1;
    aclScalar scalar(&scalarValue, op::DataType::DT_INT64);
    for (auto sequenceType : {op::DataType::DT_BOOL, op::DataType::DT_UINT32, op::DataType::DT_COMPLEX64}) {
        SCOPED_TRACE(static_cast<int>(sequenceType));
        ExpectInvalidScalarSearch(&scalar, op::Shape{1}, sequenceType);
    }
}
