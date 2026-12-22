# StatelessRandomUniformV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                     |     √    |
| <term>Ascend 950PR&950DT系列产品</term>                     |     √    |
| <term>Atlas A3系列产品</term>    |    ×     |
| <term>Atlas A2系列产品</term>    |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                               |    ×     |
| <term>Atlas训练系列产品</term>                               |    ×     |

## 功能说明

- 算子功能：返回一个随机数张量，该随机数是从独立均匀分布中获取。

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
      <td>shape</td>
      <td>输入</td>
      <td>输出张量的形状。</td>
      <td>INT64、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>key</td>
      <td>输入</td>
      <td>用于基于计数器的随机数生成算法的密钥，形状为[1]。</td>
      <td>UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>counter</td>
      <td>输入</td>
      <td>用于基于计数器的随机数生成算法的初始计数值，一维张量，元素个数不少于2。</td>
      <td>UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>alg</td>
      <td>输入</td>
      <td>用于生成随机数的算法。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>属性</td>
      <td>可选属性，指定输出数据类型。默认值为`ge::DT_FLOAT`（0），支持`ge::DT_FLOAT`（0）、`ge::DT_FLOAT16`（1）、`ge::DT_BF16`（27）。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出指定形状的随机值。</td>
      <td>FLOAT、BF16、FLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- alg需为单元素张量，当前仅支持RNG_ALG_AUTO_SELECT（3，自动映射为PHILOX）和RNG_ALG_PHILOX（1），其它取值会返回失败。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_stateless_random_uniform_v2](examples/arch35/test_aclnn_stateless_random_uniform_v2.cpp) | 通过[aclnnInplaceUniform](../dsa_random_uniform/docs/aclnnInplaceUniform.md)接口方式调用StatelessRandomUniformV2算子。 |
