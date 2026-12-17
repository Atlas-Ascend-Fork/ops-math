# Roll

本目录仅包含Roll算子对应的ACLNN接口；如您想要贡献该算子的Ascend C实现，请参考[贡献流程](../../CONTRIBUTING.md)。

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>输入的原始数据。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32、INT8、UINT8、INT32、INT64、UINT32、BOOL、INT16、COMPLEX64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>shifts</td>
      <td>输入</td>
      <td>指定每个维度上要滚动的步数。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dims</td>
      <td>输入</td>
      <td>指定要滚动的维度。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>滚动处理后的输出数据。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32、INT8、UINT8、INT32、INT64、UINT32、BOOL、INT16、COMPLEX64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Ascend 950PR&950DT系列产品</term>：x、out不支持INT16。

## 约束说明

无
