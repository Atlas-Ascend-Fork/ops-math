# ReduceVar

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
| <term>Ascend 960DT系列产品</term>                     |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                     |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                     |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                             |    √     |

> 说明：
>
> - 上表为算子整体支持情况。本算子提供`aclnnVar`、`aclnnVarCorrection`和`aclnnVarMean`接口：`aclnnVarCorrection`支持表中除<term>Atlas 200I/500 A2推理产品</term>外的产品，`aclnnVar`和`aclnnVarMean`不支持<term>Atlas推理系列产品</term>。
> - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：调用ReduceVar算子完成计算；<term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：通过ReduceMean、Expand、ReduceStdV2Update等算子组合实现。

## 功能说明

- 算子功能：返回输入Tensor指定维度的值求得的方差，并可输出该维度上的均值。
- 计算公式：假设dim为 $i$，则对该维度进行计算。$N$为参与归约的所有维度的元素总数。取 $self_{i}$，求出该维度上的平均值 $\bar{x_{i}}$。

  $$
  var = \frac{1}{max(0, N - correction)}\sum_{j=0}^{N-1}(self_{ij}-\bar{x_{i}})^2
  $$

  其中`correction`为贝塞尔校正因子，`correction = 0`时分母为$N$（有偏估计），`correction = 1`时分母为$N-1$（无偏估计）。`aclnnVar`接口使用布尔参数`unbiased`表示校正方式：`unbiased = true`等价于`correction = 1`，`unbiased = false`等价于`correction = 0`；`aclnnVarCorrection`和`aclnnVarMean`接口直接使用`correction`。
  当`keepdim = true`时，reduce后保留该维度，且输出shape中该维度值为1；当`keepdim = false`时，不保留该维度。
  当dim为nullptr或[]时，视为计算所有维度。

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
      <td>待进行ReduceVar计算的输入Tensor，公式中的$self_{ij}$。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>可选属性</td>
      <td>参与Reduce计算的维度列表，公式中的$i$；取值范围为[-x.dim(), x.dim()-1]，且其中的数据不能相同；当x为0维（标量）时按1维处理，dim取值范围为[-1, 0]；为nullptr或空列表时计算所有维度。默认值为空。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>correction</td>
      <td>可选属性</td>
      <td>贝塞尔校正因子，公式中的$correction$。取值为INT64整数，允许负值，详见约束说明。默认值为1。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepdim</td>
      <td>可选属性</td>
      <td>是否在输出张量中保留输入张量被归约的维度。默认值为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>is_mean_out</td>
      <td>可选属性</td>
      <td>是否输出均值mean。默认值为true。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>var</td>
      <td>输出</td>
      <td>ReduceVar计算的方差输出，公式中的var。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mean</td>
      <td>输出</td>
      <td>ReduceVar计算的均值输出，公式中的$\bar{x_{i}}$。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- Atlas训练系列产品、Atlas推理系列产品：不支持BFLOAT16。

## 约束说明

- `correction`为负值时，按公式中的$N-correction$计算。当$N=1$且`correction≥1`时，输出NaN；当$N>1$且`correction≥N`时，当前实现直接输出+Inf。
- 当输入`x`为空Tensor（`numel==0`）时，输出填充NaN。
- 输出数据类型可与输入`x`不同，但均须在支持的数据类型范围内；计算结果会转换为输出数据类型。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_var](./examples/test_aclnn_var.cpp) | 通过[aclnnVar](./docs/aclnnVar.md)接口方式调用ReduceVar算子。 |
| aclnn调用 | - | 通过[aclnnVarCorrection](./docs/aclnnVarCorrection.md)接口方式调用ReduceVar算子。 |
| aclnn调用 | [test_aclnn_var_mean](./examples/test_aclnn_var_mean.cpp) | 通过[aclnnVarMean](./docs/aclnnVarMean.md)接口方式调用ReduceVar算子。 |
