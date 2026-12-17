# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
select_tier 选型单测（纯 host）。

以 estimate_resources/fits 为参照，覆盖 rank 取到 2 * BASE_K_MAX 的全部 batch/group_count/rank/has_weight_a 组合；
超出资源上限的组合须选出零档位，并由 select_config 报错。
"""

import os
import sys

import pytest

pytest.importorskip("cannbotdsl")

_OP_DSL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "op_dsl")
sys.path.insert(0, os.path.abspath(_OP_DSL))

import add_lora as impl  # noqa: E402

_TIERS = ((128, 256, 128), (128, 128, 128), (64, 64, 64), (32, 32, 32))
_BATCHES = list(range(1, 65)) + [256, 1000, 4096, 65536]
# 最小档位放得下 rank <= 2 * BASE_K_MAX，再往上没有可行档位。
_RANK_FIT = 2 * 128
_RANKS = tuple(range(16, 2 * _RANK_FIT + 1, 16))
_NO_TIER = (0, 0, 0, 0, 0, 0)


def _oracle(batch, group_count, rank, has_weight_a):
    """按档位顺序取第一个放得下的配置。"""
    for m_tile, k_l1, n_chunk in _TIERS:
        base_k = impl.BASE_K_MAX
        while base_k > k_l1:
            base_k //= 2
        cfg = impl.TileConfig(m_tile=m_tile, base_k=base_k, k_l1=k_l1, n_chunk=n_chunk)
        plan = impl.estimate_resources(cfg, batch, group_count, rank, has_weight_a)
        if impl.fits(plan):
            return cfg, plan
    return None


def _cases():
    for batch in _BATCHES:
        for group_count in range(1, 33):
            for rank in _RANKS:
                for has_weight_a in (False, True):
                    yield batch, group_count, rank, has_weight_a


def test_select_tier_matches_resource_model():
    fitted = 0
    for batch, group_count, rank, has_weight_a in _cases():
        found = _oracle(batch, group_count, rank, has_weight_a)
        tier = impl.select_tier(batch, group_count, rank, has_weight_a)
        if found is None:
            assert tier == _NO_TIER, (batch, group_count, rank, has_weight_a)
            continue
        cfg, plan = found
        assert tier == (
            cfg.m_tile,
            cfg.base_k,
            cfg.k_l1,
            cfg.n_chunk,
            plan.max_task_count,
            plan.meta_words,
        ), (batch, group_count, rank, has_weight_a)
        assert plan.max_task_count * cfg.m_tile == plan.workspace_rows, (
            batch,
            group_count,
            rank,
            has_weight_a,
        )
        fitted += 1
    assert fitted == len(_BATCHES) * 32 * 2 * (_RANK_FIT // 16)


def test_export_variants_match_legal_ranks():
    """AOT 导出表：传入 weightA 的 rank <= BASE_K_MAX，加上不传 weightA 的全部可行 rank。"""
    bound = 2 * _RANK_FIT + 16
    selectable = {
        has_weight_a: {
            rank
            for rank in range(16, bound, 16)
            if impl.select_tier(1, 1, rank, has_weight_a)[0] > 0
        }
        for has_weight_a in (False, True)
    }
    assert selectable[False] == set(_RANKS[: _RANK_FIT // 16])
    # 传入 weightA 时 rank <= BASE_K_MAX 是与 ASC kernel 一致的产品约束，不是资源上限。
    assert max(selectable[True]) == _RANK_FIT and impl.BASE_K_MAX < _RANK_FIT
    expected = {(rank, True) for rank in selectable[True] if rank <= impl.BASE_K_MAX}
    expected |= {(rank, False) for rank in selectable[False]}
    assert set(impl._EXPORT_VARIANTS) == expected


def test_select_config_contract():
    for batch, group_count, rank, has_weight_a in _cases():
        if _oracle(batch, group_count, rank, has_weight_a) is None:
            with pytest.raises(ValueError, match="no feasible tile configuration"):
                impl.select_config(batch, group_count, rank, has_weight_a)
            continue
        cfg, plan = impl.select_config(batch, group_count, rank, has_weight_a)
        tier = impl.select_tier(batch, group_count, rank, has_weight_a)
        assert (cfg.m_tile, cfg.base_k, cfg.k_l1, cfg.n_chunk) == tier[:4], (
            batch,
            group_count,
            rank,
            has_weight_a,
        )
        assert 0 < cfg.base_k <= impl.BASE_K_MAX and cfg.base_k % impl.ALIGN == 0
        assert cfg.k_l1 % cfg.base_k == 0
        assert impl.fits(plan), (batch, group_count, rank, has_weight_a)
