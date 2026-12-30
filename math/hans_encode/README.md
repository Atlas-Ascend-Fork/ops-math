# HansEncode

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
| <term>Ascend 960DT系列产品</term>                                   |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：对张量的指数位所在字节实现PDF统计，按PDF分布统计进行无损压缩，压缩后的结果存储在device的内存上或offload到Host侧。

## 参数说明

<table class="tg" style="undefined;table-layout: fixed; width: 1300px"><colgroup>
  <col style="width: 60px">
  <col style="width: 60px">
  <col style="width: 310px">
  <col style="width: 150px">
  <col style="width: 60px">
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
      <td>input_tensor</td>
      <td>输入</td>
      <td>表示输入的待压缩张量，元素个数仅支持64的倍数且大于等于32768。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>pdf</td>
      <td>输入/输出</td>
      <td>表示input_tensor的指数位所在字节的概率密度分布，shape要求为(1, 256)。statistic为false时使用传入的分布，为true时重新统计并写回。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mantissa</td>
      <td>输出</td>
      <td>表示输出的尾数部分。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>fixed</td>
      <td>输出</td>
      <td>表示input指数位压缩的定长部分。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>var</td>
      <td>输出</td>
      <td>表示input指数位压缩的变长部分。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>statistic</td>
      <td>可选属性</td>
      <td><ul><li>表示是否进行pdf统计。</li><li>默认值为false。</li></ul></td>
      <td>Bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>reshuff</td>
      <td>可选属性</td>
      <td><ul><li>true表示将各核编码结果重整为紧凑布局，false表示保留分核布局。</li><li>默认值为false，解码时必须使用相同的取值。</li></ul></td>
      <td>Bool</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- mantissa、fixed和var的数据类型须与input_tensor一致；pdf的数据类型为INT32。
- mantissa的精确长度、fixed/var的容量要求以及产品差异见[输出容量](./docs/aclnnHansEncode.md#输出容量)。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_hans_encode](./examples/test_aclnn_hans_encode.cpp) | 通过[aclnnHansEncode](./docs/aclnnHansEncode.md)接口方式调用HansEncode算子。    |
