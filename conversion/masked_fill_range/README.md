# MaskedFillRange

[English](./README_en.md) | 简体中文

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :------: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

- Ascend 960DT系列产品、Ascend 950PR&950DT系列产品：使用本仓提供的PyPTO实现，下文的参数约束、空Tensor支持情况和调用示例适用于该实现。
- Atlas A3系列产品、Atlas A2系列产品：由CANN内置算子库提供支持，具体约束以所用CANN版本为准。

## 功能说明

- 算子功能：以输入`x`为初值，按`start`和`end`指定的左闭右开区间逐轮填充，得到输出`y`。第`i`轮的填充值为`value[i]`。区间重叠时，后轮覆盖前轮。未被填充的元素保持原值。

- 计算公式：共填充`rounds`轮，每轮有`B`个区间。第`i`轮（`0 ≤ i < rounds`）第`b`列的区间为`[s, e)`，其中`s = start[i, b]`，`e = end[i, b]`。`a`为归一化后的`axis`，即当`axis < 0`时，`a = axis + dim(x)`，否则`a = axis`。

  - 一维、二维输入以及`a = 2`的三维输入沿最后一维填充，区间截断到`[0, D)`。

    $$
    y[..., k] =
    \begin{cases}
    value[i], \, \, \max(s, 0) \le k < \min(e, D)\\
    y[..., k], \, \, \text{otherwise}
    \end{cases}
    $$

  - 三维输入且`a = 0`时，若批次索引`n`在区间`[s, e)`内，则填充整个切片。

    $$
    y[n, :, :] =
    \begin{cases}
    value[i], \, \, s \le n < e\\
    y[n, :, :], \, \, \text{otherwise}
    \end{cases}
    $$

  - 三维输入且`a = 1`时，若通道索引`c`在区间`[s, e)`内，则填充整行。

    $$
    y[n, c, :] =
    \begin{cases}
    value[i], \, \, s \le c < e\\
    y[n, c, :], \, \, \text{otherwise}
    \end{cases}
    $$

| `x`的形状 | `a` | 区间列索引`b` | 填充条件 | 填充为`value[i]`的元素 |
| --- | --- | --- | --- | --- |
| `(D,)` | 0 | 0 | `max(s, 0) ≤ k < min(e, D)` | `y[k]` |
| `(N, D)` | 0或1 | 行索引`n` | `max(s, 0) ≤ k < min(e, D)` | `y[n, k]` |
| `(N, C, D)` | 0 | 批次索引`n` | `s ≤ n < e` | `y[n, :, :]` |
| `(N, C, D)` | 1 | 批次索引`n` | `s ≤ c < e` | `y[n, c, :]` |
| `(N, C, D)` | 2 | 批次索引`n` | `max(s, 0) ≤ k < min(e, D)` | `y[n, :, k]` |

一维输入仅使用第0列区间。二维输入始终沿最后一维填充。三维输入中，同一批次的所有行共用一个区间。若`B < N`，索引`n ≥ B`的行或批次保持原值。若`B > N`，则忽略多余的区间。

## 参数说明

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 110px">
  <col style="width: 170px">
  <col style="width: 412px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>待填充的Tensor，形状为(D,)、(N, D)或(N, C, D)，支持空Tensor。</td>
      <td>FLOAT16、FLOAT、INT8、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>start</td>
      <td>输入</td>
      <td>填充区间的起点（含），形状为(rounds, B)，不支持空Tensor。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>end</td>
      <td>输入</td>
      <td>填充区间的终点（不含），形状与start相同，不支持空Tensor。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>输入</td>
      <td>每轮的填充值，形状为(rounds,)，数据类型与x相同，不支持空Tensor。</td>
      <td>FLOAT16、FLOAT、INT8、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>形状和数据类型与x相同。x为空Tensor时，y也为空Tensor。</td>
      <td>FLOAT16、FLOAT、INT8、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>属性</td>
      <td>填充轴，取值范围为[-dim(x), dim(x))，负值表示从最后一维向前计数。二维输入始终沿最后一维填充。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入和输出均支持非连续Tensor。
- x的元素总数不超过1024 × 1024 × 1024。
- 四个输入中，仅x支持空Tensor。若x任一维度的大小为0，算子不执行填充，输出y为与x形状和数据类型相同的空Tensor。此时仍须满足以下约束。
- rounds和B均须大于0，且rounds × B不能超过INT64的最大值。
- rounds ≤ 128，且rounds × 有效批数 ≤ 128。一维输入的有效批数为1，二维和三维输入的有效批数为min(B, N)，其中N = 0时按1计算。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| -------- | -------- | ---- |
| GE图模式 | [test_geir_masked_fill_range](examples/test_geir_masked_fill_range.cpp) | 通过[算子IR](op_graph/masked_fill_range_proto.h)构图调用MaskedFillRange算子。 |

样例中，x的形状为(4, 8)，所有元素均为1，axis = -1。两轮填充均将每行索引在[2, 6)内的元素设为10，因此y的每一行均为[1, 1, 10, 10, 10, 10, 1, 1]。

若将x和y的形状改为(0, 8)，其余参数保持不变，输出y为空Tensor。此时start和end的形状仍为(2, 4)，value的形状仍为(2,)。
