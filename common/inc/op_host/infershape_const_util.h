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
 * \file infershape_const_util.h
 * \brief infershape 读取值依赖输入（const 整型张量）的公共方法。
 *
 * 与 Ops::Base::GetConstIntToShape 的区别：动态图下值依赖输入可能带有 device 地址但 host 侧数据不可用，
 * 这是算子已声明支持的合法场景，infershape 对读取失败有既定的回退或失败处理。因此这里在数据不可用、
 * 按 dtype 取值失败时只打印 INFO 日志并返回 false，不打印 ERROR（ERROR 会被 GE 判为算子编译失败，
 * 并污染 ascend_first_error 首错定位）。取值逻辑（int32 / int64 / uint32 / uint64 按 dtype 分发、
 * 按 shape size 读取元素）与 Ops::Base::GetConstIntToShape 一致。
 */

#ifndef MATH_COMMON_OP_HOST_INFERSHAPE_CONST_UTIL_H
#define MATH_COMMON_OP_HOST_INFERSHAPE_CONST_UTIL_H

#include <cstddef>
#include <cstdint>

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/runtime_tensor.h"
#include "exe_graph/runtime/shape.h"
#include "graph/types.h"
#include "log/log.h"

namespace Ops {
namespace Math {

/// 按 T 读取 constTensor 中的全部元素（个数为其 shape size），覆盖写入 shape；数据不可用时返回 false
template <typename T>
inline bool AppendConstValuesToShape(const gert::Tensor* constTensor, gert::Shape& shape)
{
    const T* constValue = constTensor->GetData<T>();
    OP_CHECK_IF(constValue == nullptr, OP_LOGI("AppendConstValuesToShape", "const tensor GetData is nullptr"),
                return false);
    const size_t constNum = static_cast<size_t>(constTensor->GetShapeSize());
    shape.SetDimNum(0);
    for (size_t i = 0; i < constNum; ++i) {
        shape.AppendDim(constValue[i]);
    }
    return true;
}

/// 读取 infershape 输入 inputIdx 的 const 整型取值并写入 shape；host 数据不可用、dtype 不支持等情况下返回
/// false，其中 host 数据不可用及按 dtype 取值失败不打印 ERROR，仅 context / tensor 为空时打印 ERROR
inline bool TryGetConstIntToShape(const gert::InferShapeContext* context, int64_t inputIdx, gert::Shape& shape)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("TryGetConstIntToShape", "context is nullptr"), return false);
    const gert::Tensor* constTensor = context->GetInputTensor(inputIdx);
    OP_CHECK_IF(constTensor == nullptr, OP_LOGE("TryGetConstIntToShape", "the constTensor is nullptr, return false"),
                return false);

    ge::DataType constDtype = constTensor->GetDataType();
    switch (constDtype) {
        case ge::DT_INT32: {
            OP_CHECK_IF(!(AppendConstValuesToShape<int32_t>(constTensor, shape)),
                        OP_LOGI("TryGetConstIntToShape", "Get value to shape int32_t failed."), return false);
            break;
        }
        case ge::DT_INT64: {
            OP_CHECK_IF(!(AppendConstValuesToShape<int64_t>(constTensor, shape)),
                        OP_LOGI("TryGetConstIntToShape", "Get value to shape int64_t failed."), return false);
            break;
        }
        case ge::DT_UINT64: {
            OP_CHECK_IF(!(AppendConstValuesToShape<uint64_t>(constTensor, shape)),
                        OP_LOGI("TryGetConstIntToShape", "Get value to shape uint64_t failed."), return false);
            break;
        }
        case ge::DT_UINT32: {
            OP_CHECK_IF(!(AppendConstValuesToShape<uint32_t>(constTensor, shape)),
                        OP_LOGI("TryGetConstIntToShape", "Get value to shape uint32_t failed."), return false);
            break;
        }
        default: {
            OP_LOGW(context->GetNodeName(),
                    "TryGetConstIntToShape only support [int32, int64, uint64, uint32]. but is %s",
                    Ops::Base::ToString(constDtype).c_str());
            return false;
        }
    }

    OP_LOGI(context->GetNodeName(), "TryGetConstIntToShape: output shape is %s", Ops::Base::ToString(shape).c_str());
    return true;
}
} // namespace Math
} // namespace Ops

#endif // MATH_COMMON_OP_HOST_INFERSHAPE_CONST_UTIL_H
