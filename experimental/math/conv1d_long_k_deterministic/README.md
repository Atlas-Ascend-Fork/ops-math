# Conv1dLongKDeterministic

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT系列产品</term> | × |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

构建配置分别为 `ascend910b` / `ascend910_93`。

## 功能说明

- 算子功能：stride-1、k-tap、对称零填充的一维卷积，归约长度 `K = taps * C_in` 通常很大，
  使用 **逐位确定（bitwise-deterministic）** 的 fp32 归约计算。输出为原始 **fp32 累加器**
  `acc[T, C_out]`；bias 与 fp16 舍入由调用方组合的小 epilogue 完成，使其能在 fp32 上叠加、
  只舍入一次。
- 计算公式：

  $$
  acc[t, co] = \sum_{tap=0}^{k-1}\sum_{ci=0}^{C_{in}-1} x[t + tap - pad, ci] \cdot w[tap \cdot C_{in} + ci, co]
  $$

  - $t$：输出行下标，$t \in [0, T)$
  - $tap$：卷积核位置下标，$tap \in [0, k)$
  - $pad$：对称零填充宽度，$x$ 的行下标越界处按 0 处理

- 为什么确定：`K = taps * C_in` 被拆成 `taps` 个 tap GEMM，按严格递增的 tap 顺序累加进同一个
  fp32 累加器；输出行被分区，使每个 `(row, col)` 只有一个写者。因此 fp32 累加顺序与
  blockDim / tile / 核数无关，结果对任意 tiling 逐位相同。

## 参数说明

<table style="table-layout: fixed; width: 980px"><colgroup>
<col style="width: 100px">
<col style="width: 150px">
<col style="width: 280px">
<col style="width: 330px">
<col style="width: 120px">
</colgroup>
<thead>
<tr>
<th>参数名</th>
<th>输入/输出/属性</th>
<th>描述</th>
<th>数据类型</th>
<th>数据格式</th>
</tr></thead>
<tbody>
<tr>
<td>x</td>
<td>输入</td>
<td>卷积输入，形状 [T, C_in]，越界行按 0 处理。</td>
<td>FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>weight</td>
<td>输入</td>
<td>卷积权重，tap-major 展平，形状 [taps*C_in, C_out]。</td>
<td>FLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>bias</td>
<td>输入</td>
<td>偏置，形状 [C_out]。本 kernel 不消费，供调用方组合 epilogue 使用。</td>
<td>FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>pad</td>
<td>属性</td>
<td>对称零填充宽度，取值范围 [0, taps]。</td>
<td>INT</td>
<td>/</td>
</tr>
<tr>
<td>bias_present</td>
<td>属性</td>
<td>是否带 bias，供调用方组合 epilogue 使用。</td>
<td>BOOL</td>
<td>/</td>
</tr>
<tr>
<td>acc</td>
<td>输出</td>
<td>fp32 累加器，形状 [T, C_out]。</td>
<td>FLOAT</td>
<td>ND</td>
</tr>
</tbody></table>

## 约束说明

- 卷积 stride 固定为 1，`T` 在输出中保留；不支持 dilation、分组卷积。
- `weight` 的行数必须是 `C_in` 的整数倍，`taps = wRows / C_in` 由此推导。
- `0 <= pad <= taps`。
- 本算子输出 fp32 累加器，**不含** bias 与 fp16 舍入；需要完整卷积结果时由调用方组合 epilogue。
- 输出为原子累加结果，因此 `acc` 在首次累加前必须为全零；aclnn 接口层已通过 `l0op::Fill` 保证，
  绕过 aclnn 直接调用 `l0op::Conv1dLongKDeterministic` 时需调用方自行保证。
- 空输入（`x` 或 `weight` 为空）但 `acc` 非空时返回 `ACLNN_ERR_PARAM_INVALID`，不静默成功。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| ---------------- | --------------------------- |----------------------------------------------------------------------------|
| aclnn接口 | [test_aclnn_conv1d_long_k_deterministic](examples/test_aclnn_conv1d_long_k_deterministic.cpp) | 通过[aclnnConv1dLongKDeterministic](docs/aclnnConv1dLongKDeterministic.md)接口方式调用Conv1dLongKDeterministic算子。 |

## 性能说明

相对 like-for-like 的 fold-to-GEMM fp32 参考实现，7 个典型形状 geomean **1.26×**
（范围 0.90×–2.18×；唯一低于 1.0× 的是 taps=1 形状，无可切分 tap 属预期），输出全部逐位确定。
实测环境：910B2C，CANN 9.2.0。

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| boddyw | 个人开发者 | Conv1dLongKDeterministic | 2026/12/08 | Conv1dLongKDeterministic 算子适配开源仓 |
