# StatelessRandomUniformV3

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

- 计算公式（其中x为Philox算法生成的[0, 1)区间均匀分布随机数）：

  v3KernelMode=0时（Uniform模式）：

  $$
  y = x * (to - from) + from
  $$

  v3KernelMode非0时（Random模式）：

  $$
  y = x * to - (x * from - from)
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
      <td>from</td>
      <td>输入</td>
      <td>用于随机范围的下界（包含）。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>to</td>
      <td>输入</td>
      <td>用于随机范围的上界（不包含）。</td>
      <td>FLOAT</td>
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
      <td>v3KernelMode</td>
      <td>属性</td>
      <td>可选属性，指定范围缩放模式：0表示Uniform模式，非0表示Random模式。默认值为0。</td>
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

- shape必须为1维的INT32或INT64张量，用于描述输出y的形状；输出y的维度范围为0~8维。
- key的shapeSize必须为1。
- from和to的shapeSize必须为1（单元素张量）。

## 调用说明

无
