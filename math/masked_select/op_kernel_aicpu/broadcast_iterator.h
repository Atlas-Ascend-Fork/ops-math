/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2021. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef MASKED_SELECT_AICPU_BROADCAST_ITERATOR_H
#define MASKED_SELECT_AICPU_BROADCAST_ITERATOR_H

#include <array>
#include <cstdint>
#include <vector>
#include <cstddef>
#include "status.h"

namespace aicpu {
namespace masked_select {
class BroadcastIterator {
public:
    BroadcastIterator(std::vector<int64_t> inputShapeA, std::vector<int64_t> inputShapeB,
                      std::vector<int64_t> outputShape);
    virtual ~BroadcastIterator() = default;
    inline int64_t GetInputPosA() const { return inputPos_[0]; }
    inline int64_t GetInputPosB() const { return inputPos_[1]; }
    /** Set the iterator to a flattened broadcast position. */
    void SetPos(int64_t pos);
    /** Generate the next broadcast position. */
    void GenNextPos();

private:
    void BroadcastShape();
    void InitStrides();

    std::vector<int64_t> coordinates_;
    std::vector<int64_t> inputShapeA_;
    std::vector<int64_t> inputShapeB_;
    std::vector<int64_t> outputShape_;
    std::vector<int64_t> inputStridesA_;
    std::vector<int64_t> inputStridesB_;
    std::vector<int64_t> inputBackStridesA_;
    std::vector<int64_t> inputBackStridesB_;
    std::array<int64_t, 2> inputPos_ = {{0, 0}};
    size_t outputDimension_{0};
};

/** Calculate the broadcast shape for two input shapes. */
uint32_t GetBroadcastShape(const std::vector<int64_t>& shapeA, const std::vector<int64_t>& shapeB,
                           std::vector<int64_t>& broadcastShape);
} // namespace masked_select
} // namespace aicpu
#endif
