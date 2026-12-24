/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include "gtest/gtest.h"

#include "math/greater_equal/op_api/aclnn_ge_scalar.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_ge_scalar_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "ge_scalar_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "ge_scalar_test TearDown" << endl; }
};

// 文档声明：other 需与 self 满足数据类型推导规则，因此按 self 相同的数据类型构造标量。
static ScalarDesc MakeScalarOf(aclDataType dataType)
{
    switch (dataType) {
        case ACL_INT8:
            return ScalarDesc(static_cast<int8_t>(0));
        case ACL_UINT8:
            return ScalarDesc(static_cast<uint8_t>(0));
        case ACL_INT16:
            return ScalarDesc(static_cast<int16_t>(0));
        case ACL_UINT16:
            return ScalarDesc(static_cast<uint16_t>(0));
        case ACL_INT32:
            return ScalarDesc(static_cast<int32_t>(0));
        case ACL_UINT32:
            return ScalarDesc(static_cast<uint32_t>(0));
        case ACL_INT64:
            return ScalarDesc(static_cast<int64_t>(0));
        case ACL_UINT64:
            return ScalarDesc(static_cast<uint64_t>(0));
        case ACL_BOOL:
            return ScalarDesc(false);
        case ACL_DOUBLE:
            return ScalarDesc(0.5);
        default:
            return ScalarDesc(0.5f);
    }
}

// 文档声明（aclnnGeScalar&aclnnInplaceGeScalar.md）：self 数据类型为
// DOUBLE/BF16/F16/F32/INT32/UINT32/INT64/UINT64/INT16/UINT16/INT8/UINT8/BOOL。
TEST_F(l2_ge_scalar_test, test_ge_scalar_doc_dtype_list_accepted)
{
    for (aclDataType dataType : {ACL_DOUBLE, ACL_BF16, ACL_FLOAT16, ACL_FLOAT, ACL_INT32, ACL_UINT32, ACL_INT64,
                                 ACL_UINT64, ACL_INT16, ACL_UINT16, ACL_INT8, ACL_UINT8, ACL_BOOL}) {
        auto self_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(0, 1);
        auto other_desc = MakeScalarOf(dataType);
        auto out_desc = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND);

        auto ut = OP_API_UT(aclnnGeScalar, INPUT(self_desc, other_desc), OUTPUT(out_desc));

        uint64_t workspace_size = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
    }
}

// 文档声明（aclnnGeScalar&aclnnInplaceGeScalar.md）：out 数据类型为
// DOUBLE/BF16/F16/F32/INT32/UINT32/INT64/UINT64/INT16/UINT16/INT8/UINT8/BOOL/COMPLEX64/COMPLEX128。
TEST_F(l2_ge_scalar_test, test_ge_scalar_doc_out_dtype_list_accepted)
{
    for (aclDataType dataType :
         {ACL_DOUBLE, ACL_BF16, ACL_FLOAT16, ACL_FLOAT, ACL_INT32, ACL_UINT32, ACL_INT64, ACL_UINT64, ACL_INT16,
          ACL_UINT16, ACL_INT8, ACL_UINT8, ACL_BOOL, ACL_COMPLEX64, ACL_COMPLEX128}) {
        auto self_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
        auto other_desc = ScalarDesc(0.5f);
        auto out_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);

        auto ut = OP_API_UT(aclnnGeScalar, INPUT(self_desc, other_desc), OUTPUT(out_desc));

        uint64_t workspace_size = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
    }
}

// 文档声明（aclnnGeScalar&aclnnInplaceGeScalar.md）：self/out rank 为0-8；8 接受，9 拒绝。
TEST_F(l2_ge_scalar_test, test_ge_scalar_rank_exceeds_8_rejected)
{
    vector<int64_t> shape9 = {1, 1, 1, 1, 1, 1, 1, 1, 2};
    vector<int64_t> shape8 = {1, 1, 1, 1, 1, 1, 1, 2};
    auto ut9 = OP_API_UT(aclnnGeScalar, INPUT(TensorDesc(shape9, ACL_FLOAT, ACL_FORMAT_ND), ScalarDesc(0.5f)),
                         OUTPUT(TensorDesc(shape9, ACL_BOOL, ACL_FORMAT_ND)));
    uint64_t workspace_size = 5;
    EXPECT_EQ(ut9.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);

    auto ut8 = OP_API_UT(aclnnGeScalar, INPUT(TensorDesc(shape8, ACL_FLOAT, ACL_FORMAT_ND), ScalarDesc(0.5f)),
                         OUTPUT(TensorDesc(shape8, ACL_BOOL, ACL_FORMAT_ND)));
    EXPECT_EQ(ut8.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

// 文档声明（aclnnGeScalar&aclnnInplaceGeScalar.md）：self/out rank 为0-8，接受0维标量张量。
TEST_F(l2_ge_scalar_test, test_ge_scalar_zero_dim_accepted)
{
    auto self_desc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto other_desc = ScalarDesc(0.5f);
    auto out_desc = TensorDesc({}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnGeScalar, INPUT(self_desc, other_desc), OUTPUT(out_desc));

    uint64_t workspace_size = 5;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}
