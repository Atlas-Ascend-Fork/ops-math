# HansDecode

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

- 算子功能：对压缩后的张量基于PDF进行解码，同时基于mantissa（尾数）重组恢复张量。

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
      <td>mantissa</td>
      <td>输入</td>
      <td>表示输入的待解压张量的尾数部分。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>pdf</td>
      <td>输入</td>
      <td>表示压缩时采用的指数位所在字节的概率密度分布，shape要求为(1, 256)。其中每一个元素的值表示其对应的索引，在input中出现的次数。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>fixed</td>
      <td>输入</td>
      <td>表示压缩的第一段输出。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>var</td>
      <td>输入</td>
      <td>表示压缩时超过fixed空间后的部分。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>表示解压缩后恢复的原始张量。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reshuff</td>
      <td>可选属性</td>
      <td><ul><li>true表示按重整后的紧凑布局解码，false表示按未重整的分核布局解码。</li><li>默认值为false，必须与编码时的取值一致。</li></ul></td>
      <td>Bool</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- Ascend 950 实现采用 SIMD/SIMT 协同解码。
- mantissa、fixed、var和out的数据类型须一致，并与编码时的原始张量一致；pdf的数据类型为INT32。
- 输入码流、pdf及reshuff属性须与编码端保持一致；长度和fixed布局要求见[约束说明](./docs/aclnnHansDecode.md#约束说明)。
- Ascend 950 的 fixed 至少包含 512 字节公共头。
- Ascend 950 的测试命令和覆盖限制见[验证说明](../hans_encode/tests/README.md)。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_hans_decode](./examples/test_aclnn_hans_decode.cpp) | 通过[aclnnHansDecode](./docs/aclnnHansDecode.md)接口方式调用HansDecode算子。    |
