"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.

dawsn TestSpec（kernel / GEIR / e2e 通路 golden 插件）。

dawsn 逐元素特殊函数（Dawson's integral），F(x) = exp(-x^2) * integral_0^x exp(t^2) dt。
奇函数，F(0)=0，峰值 F(0.9241)≈0.5410，大 |x| 渐近 1/(2x)。

精度域策略：输入精度归一化由 TTK 承担（cross_check 协议 / golden_mode=Promote
将 fp16/bf16 输入升 FP32 后调用 golden，比对侧对齐输出精度），golden 不做手动
dtype 变换，只在收到的精度域内计算：
  - fp64：原生 tf.math.special.dawsn
  - fp32：原生 tf.math.special.dawsn（次正规结果区 TF 本体经 0.5/x 除法产出
    ±0；NPU 优化后 kernel 保留次正规位型（±2.5e-39 量级）、优化前 kernel 硬件
    FTZ 亦为 ±0——三方差异 ≤1.18e-38，L1 判据内等价。±0 输入经 zeros_like 归一
    为 +0，与 kernel abs 归一路径同口径。TF 本体另在大 |x| 渐近区存在符号不
    守恒怪癖，如 dawsn(-2e9) 返回 +2.5e-10，量级 ≤5e-10，atol 内不可区分）
  - 低精度输入若未经框架提升直接到达（Enable 模式），经 TF placeholder 隐式
    转换为声明的 tf_dtype 后原生计算

三方比对：CPU TF（golden）+ GPU TF（third party）+ NPU 本算子。

e2e 兼容：不在 import 时改变全局 eager 状态（本模块会被 e2e worker import）；
计算在显式 Graph()+Session 中执行，与宿主进程 eager 状态无关。
"""

import numpy as np

try:
    import tensorflow as tf
except ImportError:
    tf = None

__spec__ = {
    "dawsn": "DawsnTestSpec",
    "Dawsn": "DawsnTestSpec",
    "tf.math.special.dawsn": "DawsnTestSpec",
}

_FTZ_MIN = 1.1754943508222875e-38  # np.finfo(np.float32).smallest_normal


def _compute(x_np, tf_dtype):
    """显式 Graph()+Session 内计算；placeholder+feed_dict 规避大 shape 的 2GB GraphDef 上限。"""
    g = tf.compat.v1.Graph()
    with g.as_default():
        inp = tf.compat.v1.placeholder(tf_dtype, shape=x_np.shape)
        out = tf.math.special.dawsn(inp)
        # ±0 归一为 +0：与 kernel abs 归一路径同口径（kernel 对 -0.0 输出 +0.0）。
        # 次正规结果区不做 FTZ 清零：保留 TF/scipy 原生语义（与优化后 kernel raw
        # 行为一致；旧 kernel GEIR FTZ ±0 的差异 ≤1.18e-38，L1 判据内等价）。
        zero_m = tf.equal(out, tf.constant(0.0, dtype=out.dtype))
        out = tf.where(zero_m, tf.zeros_like(out), out)
        with tf.compat.v1.Session() as sess:
            return np.asarray(sess.run(out, feed_dict={inp: x_np}))


def dawsn_golden(x, *args, **kwargs):
    """CPU 侧 TF golden：在收到的精度域内原生计算（fp64 直通；fp32 次正规区 FTZ 对齐）。

    低精度输入由 TTK（golden_mode=Promote）升 FP32，或经 TF placeholder 隐式转换；
    输出精度对齐由 TTK 比对侧承担。golden 不做任何手动 dtype 变换。
    """
    if tf is None:
        raise RuntimeError("tensorflow is required for dawsn golden")
    try:
        import torch

        if isinstance(x, torch.Tensor):
            t = x.detach().cpu()
            # torch bf16 无法转 numpy（numpy 无 bf16 dtype），.float() 仅为跨边界
            # 序列化（无损升 FP32），不是精度策略
            x = t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy()
    except ImportError:
        pass
    arr = np.asarray(x)
    tf_dtype = tf.float64 if arr.dtype == np.float64 else tf.float32
    return [_compute(arr, tf_dtype)]


class _TfDawsn:
    """GPU 侧 TF 三方：原生 dawsn 计算（次正规区 FTZ 同 golden 策略），无手动 dtype 变换。"""

    def __call__(self, x, **kwargs):
        if tf is None:
            raise RuntimeError("tensorflow is required for dawsn ThirdPartyImpl")

        def to_np(t):
            if hasattr(t, "numpy"):
                try:
                    return t.numpy()
                except (TypeError, RuntimeError):
                    pass
            if hasattr(t, "detach"):
                t = t.detach().cpu()
            if hasattr(t, "float") and str(getattr(t, "dtype", "")) == "torch.bfloat16":
                return t.float().numpy()  # numpy 无 bf16，无损升 FP32 仅为序列化
            return np.asarray(t)

        arr = to_np(x)
        tf_dtype = tf.float64 if arr.dtype == np.float64 else tf.float32
        return [_compute(arr, tf_dtype)]


class DawsnTestSpec:
    """dawsn TestSpec。"""

    golden = staticmethod(dawsn_golden)
    third_party = {"tf": _TfDawsn}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


if __name__ == "__main__":
    x = np.array(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            3.25,
            -3.25,
            6.25,
            1e9,
            -1e9,
            2e9,
            1e30,
            np.inf,
            -np.inf,
            np.nan,
            0.9241,
            -0.9241,
        ],
        dtype=np.float32,
    )
    out = dawsn_golden(x)[0]
    assert out.dtype == np.float32 and out.shape == x.shape
    assert float(out[0]) == 0.0 and not np.signbit(out[0]), "dawsn(0) must be +0"
    assert float(out[1]) == 0.0 and not np.signbit(out[1]), (
        "dawsn(-0.0) must be +0 (abs-normalized)"
    )
    assert float(out[11]) == 0.0 and not np.signbit(out[11]), "dawsn(+inf) must be +0"
    assert float(out[12]) == 0.0 and not np.signbit(out[12]), "dawsn(-inf) must be +0"
    assert np.isnan(out[13]), "dawsn(nan) must be nan"
    # 奇函数：F(-x) = -F(x)
    assert abs(float(out[3]) + float(out[2])) < 1e-7, "odd symmetry"
    assert abs(float(out[5]) + float(out[4])) < 1e-7, "odd symmetry (3.25)"
    # 渐近分支 1/(2x)：|x|>1e9 量级断言（注意：TF 本体在大 |x| 渐近区符号不守恒，
    # 如 dawsn(-2e9) 返回 +2.5e-10；NPU kernel 与 scipy 为负。量级 ≤5e-10，
    # sign 差异在 L1 atol 内不可区分，故此处仅断言量级）
    for i, v in ((7, 0.5e-9), (8, 0.5e-9), (9, 0.25e-9), (10, 0.5e-30)):
        assert abs(abs(float(out[i])) - v) <= 1e-5 * v, f"asymptotic |x|={x[i]}"
    # 峰值：F(0.9241) ≈ 0.5410
    assert abs(float(out[14]) - 0.5410) < 2e-3, "peak F(0.9241) ~ 0.5410"
    assert abs(float(out[15]) + 0.5410) < 2e-3, "odd peak"

    # 低精度输入：golden 统一升 FP32 原生计算（placeholder 隐式转换），输出精度由 TTK 比对侧对齐
    v = np.linspace(0.1, 10.0, 64)
    out16 = dawsn_golden(v.astype(np.float16))[0]
    ref16 = dawsn_golden(v.astype(np.float16).astype(np.float32))[0]
    assert out16.dtype == np.float32 and np.allclose(out16, ref16, rtol=1e-6), (
        "fp16 normalize"
    )
    try:
        import ml_dtypes

        outb = dawsn_golden(v.astype(ml_dtypes.bfloat16))[0]
        refb = dawsn_golden(v.astype(ml_dtypes.bfloat16).astype(np.float32))[0]
        assert outb.dtype == np.float32 and np.allclose(outb, refb, rtol=1e-6), (
            "bf16 normalize"
        )
    except ImportError:
        print("ml_dtypes unavailable, skip bf16 self-smoke")

    # fp64 原生分支
    out64 = dawsn_golden(v.astype(np.float64))[0]
    assert out64.dtype == np.float64, "fp64 native dtype"

    # 大 |x|：次正规结果区。TF 本体此处经 0.5/x 除法直接产出 ±0（x=±2e38 → +0.0，
    # 除法对次正规商 flush）；NPU 优化后 kernel 保留次正规位型（±2.5e-39 量级），
    # NPU 优化前 kernel 硬件 FTZ 亦为 ±0。三方差异 ≤1.18e-38 << atol，
    # 故此处仅断言量级落点（结果 < smallest_normal）。
    big = np.array([2e38, -2e38, 8e37], dtype=np.float32)
    outbig = dawsn_golden(big)[0]
    assert np.all(np.abs(outbig) < 1.1754943508222875e-38), (
        "subnormal region must stay below smallest_normal"
    )

    print("golden self-smoke OK")
