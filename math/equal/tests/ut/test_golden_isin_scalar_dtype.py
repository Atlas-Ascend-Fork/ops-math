# Copyright (c) 2026 Huawei Technologies Co., Ltd
# This program is free software, you can redistribute it and/or in compliance with the terms and conditions of
# CANN Open Software License Agreement v2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied. See the License for the specific language governing permissions and
# limitations under the License.

"""CPU-only regression tests for the torch.isin scalar-dtype handling in equal golden (no device access)."""

import importlib.util
from pathlib import Path

import pytest
import torch

_PATH = Path(__file__).parents[1] / "assets" / "golden.py"
_SPEC = importlib.util.spec_from_file_location("equal_golden_isin_scalar_dtype", _PATH)
_G = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_G)
_SPEC_CLS = getattr(_G, _G.__spec__["torch.isin"])


def _golden(element, test_elements, **kwargs):
    return _SPEC_CLS.golden(element, test_elements, **kwargs)[0]


@pytest.mark.parametrize("invert", [False, True])
def test_int32_tensor_vs_float_scalar_boundary_keeps_double_precision(invert):
    """aclnn 侧 float 标量按 DT_DOUBLE 参与 PromoteType：16777216.5 不等于 int32 的 16777217。

    非 invert：16777216.5 未命中（False）、16777217.0 命中（True）；invert 取反。"""
    test_elements = torch.tensor([16777217], dtype=torch.int32)
    hit = _golden(16777217.0, test_elements, invert=invert)
    miss = _golden(16777216.5, test_elements, invert=invert)
    assert hit.item() is (not invert)
    assert miss.item() is invert


def test_int32_tensor_vs_int_scalar_boundary():
    """int 标量按 DT_INT64 参与 PromoteType，16777217 精确相等、16777216 不等。"""
    test_elements = torch.tensor([16777217], dtype=torch.int32)
    assert _golden(16777217, test_elements).item() is True
    assert _golden(16777216, test_elements).item() is False


def test_int32_tensor_vs_zero_dim_tensor_keeps_dtype():
    """0 维张量保留原 dtype：float64 的 16777216.5 不被降为 float32。"""
    test_elements = torch.tensor([16777217], dtype=torch.int32)
    element_f64 = torch.tensor(16777216.5, dtype=torch.float64)
    element_f32 = torch.tensor(16777216.5, dtype=torch.float32)
    assert _golden(element_f64, test_elements).item() is False
    assert _golden(element_f32, test_elements).item() is True


def test_int64_tensor_vs_float_scalar_large_value():
    """int64 的 2^40+1 超出 float32 尾数：按 double 比较时 2^40 不等、2^40+1 相等。"""
    test_elements = torch.tensor([2**40 + 1], dtype=torch.int64)
    assert _golden(float(2**40 + 1), test_elements).item() is True
    assert _golden(float(2**40), test_elements).item() is False


def test_int64_tensor_vs_int_scalar_large_value():
    """int64 的 2^40+1 与 int 标量按 int64 比较。"""
    test_elements = torch.tensor([2**40 + 1], dtype=torch.int64)
    assert _golden(2**40 + 1, test_elements).item() is True
    assert _golden(2**40, test_elements).item() is False


def test_float32_tensor_vs_float_scalar_boundary_keeps_double_precision():
    """float32 张量存的 16777217.0 实际是 16777216.0；double 标量 16777216.5 与之不等。"""
    test_elements = torch.tensor([16777217.0], dtype=torch.float32)
    assert _golden(16777216.5, test_elements).item() is False
    assert _golden(16777216.0, test_elements).item() is True


def test_to_scalar_preserves_dtype():
    """Python 标量固定映射 float64/int64/bool，0 维张量保持原 dtype。"""
    assert _G._to_scalar(16777216.5).dtype == torch.float64
    assert _G._to_scalar(2**40 + 1).dtype == torch.int64
    assert _G._to_scalar(True).dtype == torch.bool
    assert _G._to_scalar(torch.tensor(1, dtype=torch.int32)).dtype == torch.int32
    assert (
        _G._to_scalar(torch.tensor([16777217], dtype=torch.int32)).dtype == torch.int32
    )


@pytest.mark.parametrize(
    "tensor, element",
    [
        (torch.tensor([0, 1, 16777217], dtype=torch.int32), 16777216.5),
        (torch.tensor([0.0, 1.0, 16777217.0], dtype=torch.float32), 16777216.5),
        (torch.tensor([2**40, 2**40 + 2], dtype=torch.int64), float(2**40) + 0.5),
    ],
)
def test_aclnn_is_in_scalar_tensor_boundary_matches_device(tensor, element):
    # aclnnIsInScalarTensor golden：float 标量按 DT_DOUBLE 参与比较，不得被弱类型舍成 float32。
    result = _G.AclnnIsInScalarTensorTestSpec.golden(
        element, tensor, False, False, torch.empty((), dtype=torch.bool)
    )[0]
    assert result.item() is False


def test_aclnn_is_in_tensor_scalar_boundary_matches_device():
    # aclnnIsInTensorScalar golden：张量侧与 float 标量统一到 double 后比较，16777217.0 != 16777216.5。
    result = _G.AclnnIsInTensorScalarTestSpec.golden(
        torch.tensor([16777217.0], dtype=torch.float32),
        16777216.5,
        False,
        False,
        torch.empty((), dtype=torch.bool),
    )[0]
    assert result.tolist() == [False]


def test_aclnn_and_e2e_is_in_paths_agree():
    # 同文件 aclnn 通路与 e2e 通路口径一致：相同输入给出相同结果。
    tensor = torch.tensor([0, 1, 16777217], dtype=torch.int32)
    aclnn = _G._is_in_scalar_tensor(16777216.5, tensor).item()
    e2e = _G._is_in(16777216.5, tensor).item()
    assert bool(aclnn) == bool(e2e)


def test_is_in_third_party_impls_follow_device_semantics():
    # IsInScalarTensor / IsInTensorScalar 三方标杆与 golden 同源，边界值不得退化为 float32 判等。
    out = torch.empty((), dtype=torch.bool)
    scalar_tensor = _G.IsInScalarTensorThirdPartyImpl()(
        16777216.5, torch.tensor([16777217], dtype=torch.int32), False, False, out
    )[0]
    tensor_scalar = _G.IsInTensorScalarThirdPartyImpl()(
        torch.tensor([16777217], dtype=torch.int32), 16777216.5, False, False, out
    )[0]
    assert scalar_tensor.item() is False and tensor_scalar.tolist() == [False]
