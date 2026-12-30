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
#include "broadcast_iterator.h"

#include <algorithm>
#include <utility>

namespace aicpu {
namespace masked_select {
BroadcastIterator::BroadcastIterator(std::vector<int64_t> inputShapeA, std::vector<int64_t> inputShapeB,
                                     std::vector<int64_t> outputShape)
    : inputShapeA_(std::move(inputShapeA)), inputShapeB_(std::move(inputShapeB)), outputShape_(std::move(outputShape))
{
    outputDimension_ = outputShape_.size();
    BroadcastShape();
    // Allocate strides memory
    inputStridesA_.resize(outputDimension_);
    inputStridesB_.resize(outputDimension_);
    inputBackStridesA_.resize(outputDimension_);
    inputBackStridesB_.resize(outputDimension_);
    coordinates_.resize(outputDimension_);
    InitStrides();
}

void BroadcastIterator::SetPos(int64_t pos)
{
    for (int i = static_cast<int>(outputDimension_) - 1; i >= 0 && pos != 0; --i) {
        coordinates_[i] = pos % outputShape_[i];
        inputPos_[0] += coordinates_[i] * inputStridesA_[i];
        inputPos_[1] += coordinates_[i] * inputStridesB_[i];
        pos /= outputShape_[i];
    }
}

void BroadcastIterator::GenNextPos()
{
    // Calculate output next coordinate
    for (int i = static_cast<int>(outputDimension_) - 1; i >= 0; --i) {
        if (coordinates_[i] + 1 == outputShape_[i]) {
            coordinates_[i] = 0;
            inputPos_[0] -= inputBackStridesA_[i];
            inputPos_[1] -= inputBackStridesB_[i];
        } else {
            ++coordinates_[i];
            inputPos_[0] += inputStridesA_[i];
            inputPos_[1] += inputStridesB_[i];
            break;
        }
    }
}

void BroadcastIterator::BroadcastShape()
{
    size_t inputDimensionA = inputShapeA_.size();
    if (inputDimensionA < outputDimension_) {
        inputShapeA_.insert(inputShapeA_.begin(), outputDimension_ - inputDimensionA, 1);
    }

    size_t inputDimensionB = inputShapeB_.size();
    if (inputDimensionB < outputDimension_) {
        inputShapeB_.insert(inputShapeB_.begin(), outputDimension_ - inputDimensionB, 1);
    }
}

void BroadcastIterator::InitStrides()
{
    if (outputDimension_ == 0) {
        return;
    }
    inputStridesA_[outputDimension_ - 1] = 1;
    inputStridesB_[outputDimension_ - 1] = 1;
    for (int i = static_cast<int>(outputDimension_) - 2; i >= 0; --i) {
        inputStridesA_[i] = inputShapeA_[i + 1] * inputStridesA_[i + 1];
        inputStridesB_[i] = inputShapeB_[i + 1] * inputStridesB_[i + 1];
        inputBackStridesA_[i + 1] = (inputShapeA_[i + 1] - 1) * inputStridesA_[i + 1];
        inputBackStridesB_[i + 1] = (inputShapeB_[i + 1] - 1) * inputStridesB_[i + 1];
    }

    // Update strides for broadcast
    // While the axis value is 1, the stride is 0
    (void)std::transform(inputStridesA_.begin(), inputStridesA_.end(), inputShapeA_.begin(), inputStridesA_.begin(),
                         [](const int64_t& stride, const int64_t& shape) { return (shape == 1) ? 0 : stride; });
    (void)std::transform(inputStridesB_.begin(), inputStridesB_.end(), inputShapeB_.begin(), inputStridesB_.begin(),
                         [](const int64_t& stride, const int64_t& shape) { return (shape == 1) ? 0 : stride; });
}

uint32_t GetBroadcastShape(const std::vector<int64_t>& shapeA, const std::vector<int64_t>& shapeB,
                           std::vector<int64_t>& broadcastShape)
{
    int64_t xLen = shapeA.size();
    int64_t yLen = shapeB.size();
    int64_t length = xLen < yLen ? xLen : yLen;
    std::vector<int64_t> broadcastShapeBack;
    for (int64_t i = -length; i < 0; ++i) {
        if (shapeA[xLen + i] == 1) {
            broadcastShapeBack.push_back(shapeB[yLen + i]);
        } else if (shapeB[yLen + i] == 1) {
            broadcastShapeBack.push_back(shapeA[xLen + i]);
        } else if (shapeA[xLen + i] == shapeB[yLen + i]) {
            broadcastShapeBack.push_back(shapeA[xLen + i]);
        } else {
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }
    if (length == xLen) {
        for (int64_t i = 0; i < yLen - length; ++i) {
            broadcastShape.push_back(shapeB[i]);
        }
    } else {
        for (int64_t i = 0; i < xLen - length; ++i) {
            broadcastShape.push_back(shapeA[i]);
        }
    }
    for (int64_t i = 0; i < length; ++i) {
        broadcastShape.push_back(broadcastShapeBack[i]);
    }
    return KERNEL_STATUS_OK;
}
} // namespace masked_select
} // namespace aicpu
