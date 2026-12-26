# SignBitsPack

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                       |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                              |    √     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：将浮点数的非负标志提取并打包为uint8字节。每8个浮点数的非负标志（x≥0时为1，x<0时为0）打包为1个uint8字节，其中第1个浮点数对应bit0，第8个对应bit7（LSB-first）。主要用于1-bit Adam优化器场景，将符号信息压缩存储。
- 计算公式：

$$
b_i = \begin{cases} 1 & x_i \geq 0 \\ 0 & x_i < 0 \end{cases}
$$

$$
y_j = \sum_{k=0}^{7} b_{8j+k} \cdot 2^{k}
$$

$$
\text{out} = \mathrm{reshape}\!\left(\{y_j\},\; (\text{size},\; L\,/\,\text{size})\right)
$$

其中$L = \lceil N / 8 \rceil$，$N$为输入元素数。当$N$不是8的倍数时，最后一个字节未被真实输入占用的高位填0。

支持空Tensor（N=0），输出shape为[size,0]。+0和-0均编码为1；+Inf编码为1，-Inf编码为0。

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
      <td>待打包的浮点张量，1D，提取每个元素的非负标志。非连续Tensor输入由框架自动转换为连续Tensor后执行。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>符号位打包结果，2D，shape为[size, ceil(N/8)/size]，dtype恒为uint8。非连续Tensor输出由框架自动转换为连续Tensor后执行。</td>
      <td>UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>size</td>
      <td>属性</td>
      <td><ul><li>该属性必选。</li><li>输出第一维大小。</li><li>取值必须为正整数（size &ge; 1）。</li><li>须满足ceil(N/8) % size == 0。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- NaN不支持，行为未定义。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| 单算子调用 | [test_aclnn_sign_bits_pack](./examples/test_aclnn_sign_bits_pack.cpp) | 通过[aclnnSignBitsPack接口](./docs/aclnnSignBitsPack.md)调用SignBitsPack算子。 |
| 图模式调用 | - | 通过[算子IR](./op_graph/sign_bits_pack_proto.h)构图调用SignBitsPack算子。 |
