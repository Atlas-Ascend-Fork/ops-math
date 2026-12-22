# TruncateMod

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                      |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                      |    √     |
| <term>Atlas A3系列产品</term>      |    √     |
| <term>Atlas A2系列产品</term>       |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    √     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：返回x1除以x2的余数。

- 计算公式：

  将输入张量x1和x2广播成相同shape的张量后，TruncateMod可以用如下数学公式表示，其中trunc表示向零取整，下标i表示广播后张量中对应位置的元素索引：

  $$
  y_{i} = x1_{i} - trunc \left(\frac{x1_{i}}{x2_{i}}\right) * x2_{i}
  $$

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
      <td>x1</td>
      <td>输入</td>
      <td>待进行TruncateMod计算的入参，公式中的x1。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32、INT32、INT8、INT64、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>待进行TruncateMod计算的入参，公式中的x2。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32、INT32、INT8、INT64、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>待进行TruncateMod计算的出参，公式中的y。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32、INT32、INT8、INT64、UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 数据类型需满足数据类型推导规则，推导后的数据类型需在支持的数据类型范围内。
- x1和x2的shape必须满足 [广播规则](../../docs/zh/context/broadcast_relationship.md#广播规则)。
- 数据维度不支持8维以上。

## 调用说明

| 调用方式 | 样例代码  | 说明  |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| geir接口 | [test_geir_truncate_mod](examples/test_geir_truncate_mod.cpp) | 通过geir接口方式调用TruncateMod算子。 |
