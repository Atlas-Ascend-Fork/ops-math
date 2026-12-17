# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""aclnnAddLora 的 DSL 导出声明。

函数体由 opkit 编译为 host 侧 Prepare：校验、选型（add_lora.select_tier）、
workspace 分配、provider 调用。
"""

from typing import Optional

import torch

from opkit.api import aclnn

from add_lora import build_program, select_tier


@aclnn("AddLora")
def aclnn_add_lora(
    y: torch.Tensor,
    x: torch.Tensor,
    weight_b: torch.Tensor,
    indices: torch.Tensor,
    weight_a: Optional[torch.Tensor],
    layer_idx: int,
    scale: float,
    y_offset: int,
    y_slice_size: int,
):
    assert y.ndim == 2 and x.ndim == 2 and weight_b.ndim == 4 and indices.ndim == 1, (
        "expect 2D y/x, 4D weightB, 1D indices"
    )
    batch = y.shape[0]
    in_features = x.shape[1]
    out_features = y.shape[1]
    group_count = weight_b.shape[0]
    layer_count = weight_b.shape[1]
    lora_features = weight_b.shape[2]
    rank = weight_b.shape[3]
    has_weight_a = weight_a is not None
    assert (
        in_features % 16 == 0
        and lora_features % 16 == 0
        and out_features % 16 == 0
        and rank % 16 == 0
    ), "H1/H2/H3/R must be 16-aligned"
    assert lora_features <= out_features and y_offset + lora_features <= out_features, (
        "H2 <= H3 and yOffset + H2 <= H3 required"
    )
    assert (
        group_count >= 1
        and group_count <= 32
        and layer_count >= 1
        and layer_count <= 32
    ), "W/L in [1, 32] required"
    assert not has_weight_a or rank <= 128, "R <= 128 required when weightA is passed"
    assert x.shape[0] == batch and indices.shape[0] == batch, (
        "y/x/indices first dim must match"
    )
    assert layer_idx >= 0 and layer_idx < layer_count, "layerIdx out of range"
    assert y_slice_size == -1 or (
        y_slice_size >= 0 and y_slice_size <= lora_features
    ), "ySliceSize out of range"
    if has_weight_a:
        assert weight_a.ndim == 4, "weightA must be [W, L, R, H1]"
        assert weight_a.shape[0] == group_count and weight_a.shape[1] == layer_count, (
            "weightA must be [W, L, R, H1]"
        )
        assert weight_a.shape[2] == rank and weight_a.shape[3] == in_features, (
            "weightA must be [W, L, R, H1]"
        )
    else:
        assert in_features >= rank, "BGMV path requires H1 >= R"

    m_tile, base_k, k_l1, n_chunk, max_task_count, meta_words = select_tier(
        batch, group_count, rank, has_weight_a
    )
    assert m_tile > 0, "no feasible tile configuration in the legal domain"
    in_features_pad = (in_features + k_l1 - 1) // k_l1 * k_l1
    lora_features_pad = (lora_features + n_chunk - 1) // n_chunk * n_chunk
    workspace_rows = max_task_count * m_tile

    cube = torch.npu.get_device_properties(y.device).cube_core_num
    vector = torch.npu.get_device_properties(y.device).vector_core_num
    cube_blocks = min(cube, max_task_count)
    vector_blocks = min(vector, batch)

    # 按运行期配置选择已编译变体
    run = build_program(m_tile, base_k, k_l1, n_chunk, has_weight_a, rank)

    out = torch.empty((batch, out_features), dtype=y.dtype, device=y.device)
    wb_ws = torch.empty(
        (group_count, lora_features_pad, rank), dtype=y.dtype, device=y.device
    )
    meta = torch.empty((meta_words,), dtype=torch.int32, device=y.device)
    z2 = torch.empty(
        (workspace_rows, lora_features_pad), dtype=y.dtype, device=y.device
    )
    xg = torch.empty((workspace_rows, in_features_pad), dtype=y.dtype, device=y.device)
    if has_weight_a:
        wa_ws = torch.empty(
            (group_count, rank, in_features_pad), dtype=y.dtype, device=y.device
        )
        run(
            y,
            x,
            weight_b,
            weight_a,
            indices,
            wa_ws,
            wb_ws,
            meta,
            z2,
            xg,
            out,
            scale,
            y_offset,
            layer_idx,
            group_count,
            cube_blocks,
            vector_blocks,
            workspace_rows,
            batch,
            in_features,
            lora_features,
            out_features,
        )
    else:
        run(
            y,
            x,
            weight_b,
            weight_b,
            indices,
            wb_ws,
            wb_ws,
            meta,
            z2,
            xg,
            out,
            scale,
            y_offset,
            layer_idx,
            group_count,
            cube_blocks,
            vector_blocks,
            workspace_rows,
            batch,
            in_features,
            lora_features,
            out_features,
        )
    return out
