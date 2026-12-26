# StatelessExponential

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                       |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>     |    ×     |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                              |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：基于 Philox4x32-10 PRNG 生成服从参数为 `lambd` 的指数分布随机数，将输入张量 `self` 原地填充为服从 `Exp(lambd)` 分布的随机数。本算子是 `aclnnMultinomialTensor` 接口在 Ascend 950 场景下无放回采样路径使用的内部服务算子（生成指数分布随机扰动，供后续 `div + argmax/topk` 完成无放回多项采样）。
- 计算公式：

  $$
  x = -\frac{1}{\lambda} \ln(u), \quad u \sim U(0, 1]
  $$

  其中 `u` 由 Philox4x32-10 PRNG 生成，`lambd > 0` 为指数分布速率参数。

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
      <td>self</td>
      <td>输入/输出</td>
      <td>待填充的张量（原地写入），决定随机数生成总量与输出 dtype；≤8 维。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seed</td>
      <td>输入</td>
      <td>随机数生成器的种子，影响生成的随机数序列。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>输入</td>
      <td>随机数生成器的偏移量张量（对应aclnn接口的offsetTensor），需与aclnn接口的偏移量标量offset累加后满足(标量offset + offsetTensor) % 4 == 0。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lambd</td>
      <td>属性</td>
      <td>指数分布速率参数λ，必须为大于0的有限实数。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

1. `self` 仅支持 FLOAT16/BFLOAT16/FLOAT，ND 格式，维度数 ≤8；非连续输入通过 AutoContiguous 转为连续。
2. `lambd`必须为大于0的有限实数。
3. `(标量offset + offsetTensor) % 4 == 0`（aclnn接口的offsetTensor与标量offset之和需为4的倍数；接口第一段不校验该约束，返回成功不代表序列已对齐，需由调用方保证）。
4. 仅支持 <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>；不支持入图（op_graph）。

## 调用说明

| 调用方式  | 样例代码                                                     | 说明                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn接口 | [test_aclnn_multinomial_tensor](../stateless_sample_multinomial/examples/test_aclnn_multinomial_tensor.cpp) | 通过[aclnnMultinomialTensor](../stateless_sample_multinomial/docs/aclnnMultinomialTensor.md)接口构建计算流程时，内部调用StatelessExponential服务算子。 |
| aclnn接口 | [test_aclnn_stateless_exponential](./examples/arch35/test_aclnn_stateless_exponential.cpp) | 通过[aclnnStatelessExponentialTensor](docs/aclnnStatelessExponentialTensor.md)接口方式调用StatelessExponential算子。 |
