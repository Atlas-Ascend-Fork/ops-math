# ReduceSumOp

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

算子功能：返回给定维度中输入张量每行的和。当dtype为BOOL时执行逻辑或（ReduceAny）运算；当self为BOOL且dtype为INT64时，输出为True的个数。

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
      <td>Device侧的aclTensor，shape支持0-8维，支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)。</td>
      <td>FLOAT16、FLOAT32、INT8、INT16、INT32、INT64、UINT8、BOOL、DOUBLE、COMPLEX64、COMPLEX128、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dims</td>
      <td>输入</td>
      <td>Host侧的aclIntArray，指定reduce维度，取值范围为[-self.dim(), self.dim()-1]；当self为0维标量时按1维处理，取值范围为[-1, 0]。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepDims</td>
      <td>输入</td>
      <td>Host侧的BOOL值，指定是否在输出张量中保留输入张量的维度。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>输入</td>
      <td>Device侧的aclDataType，指定输出张量的数据类型。</td>
      <td>FLOAT16、FLOAT32、INT8、INT16、INT32、INT64、UINT8、BOOL、DOUBLE、COMPLEX64、COMPLEX128、BFLOAT16</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>Device侧的aclTensor，支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)。当self为0维标量时按标量输出（out shape为[]或[1]）；当self为空Tensor时不校验out形状，并在第二段接口执行时将out填充为0。</td>
      <td>FLOAT16、FLOAT32、INT8、INT16、INT32、INT64、UINT8、BOOL、DOUBLE、COMPLEX64、COMPLEX128、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：self、dtype、out不支持BFLOAT16。
- 输入为空tensor时，输出类型不能是复数类型COMPLEX64和COMPLEX128。
## 约束说明

无

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口 | [test_aclnn_reduce_sum](./examples/test_aclnn_reduce_sum.cpp) | 通过[aclnnReduceSum](docs/aclnnReduceSum.md)接口方式调用ReduceSum算子。 |
| 图模式调用  | [test_geir_reduce_sum.cpp](./examples/test_geir_reduce_sum.cpp) | 通过GE IR图模式调用ReduceSum算子。 |
