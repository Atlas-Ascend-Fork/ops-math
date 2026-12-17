# ReduceMin

本目录仅包含ReduceMin算子对应的aclnn接口；如您想要贡献该算子的Ascend C实现，请参考[贡献流程](../../CONTRIBUTING.md)。

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

- <term>Atlas推理系列产品</term>：不支持aclnnAminmaxDim、aclnnAminmaxAll。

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
      <td>self</td>
      <td>输入</td>
      <td>输入张量。</td>
      <td>FLOAT、BFLOAT16、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>输入</td>
      <td>指定归约维度，用于aclnnAmin、aclnnAminmax、aclnnAminmaxDim。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepDim</td>
      <td>输入</td>
      <td>指定是否保留归约维度，用于aclnnAmin、aclnnAminmax、aclnnAminmaxDim。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>最小值输出张量，用于aclnnAmin、aclnnMin。</td>
      <td>FLOAT、BFLOAT16、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>minOut</td>
      <td>输出</td>
      <td>最小值输出张量，用于aclnnAminmax、aclnnAminmaxDim、aclnnAminmaxAll。</td>
      <td>FLOAT、BFLOAT16、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>maxOut</td>
      <td>输出</td>
      <td>最大值输出张量，用于aclnnAminmax、aclnnAminmaxDim、aclnnAminmaxAll。</td>
      <td>FLOAT、BFLOAT16、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无
