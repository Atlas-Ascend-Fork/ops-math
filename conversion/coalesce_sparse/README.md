# CoalesceSparse

## 产品支持情况

| 产品                                              | 是否支持 |
|:------------------------------------------------| :------: |
| <term>Ascend 960DT系列产品</term>                |    √     |
| <term>Ascend 950PR&950DT系列产品</term>          |    √     |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>             |    ×     |
| <term>Atlas推理系列产品</term>                       |    ×     |
| <term>Atlas训练系列产品</term>                       |    ×     |

## 功能说明

- 算子功能：将相同坐标点的value进行累加求和，进而减少Coo_Tensor的内存大小。

## 参数说明

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 140px">
  <col style="width: 140px">
  <col style="width: 180px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>unique_len</td>
      <td>输入</td>
      <td>去重后的一维张量，维度为1。第 0 维长度记为 U，表示去重后的组数。元素值不参与计算。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>unique_indices</td>
      <td>输入</td>
      <td>长度与原始条目数 n 相同的一维映射数组，维度为1。第 i 项表示第 i 条原始输入对应的输出组号，取值范围为 [0, U)。重复条目可映射到同一输出组号，例如原始条目 0、1、2 中第 0、2 条坐标重复时，可取 [0, 1, 0]。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>索引数组，维度为2，shape 为 [n, m]。n 为原始条目数，m 为每条坐标的长度。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>values</td>
      <td>输入</td>
      <td>每个坐标对应的元素值。第 0 维等于 n；其余维为单条坐标对应的元素 shape。values 为一维时，每个坐标对应一个标量。</td>
      <td>INT32、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>new_indices</td>
      <td>输出</td>
      <td>合并后的索引数组，维度为2，shape 为 [U, m]。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>new_values</td>
      <td>输出</td>
      <td>合并后的元素值。第 0 维为 U，其余维与 values 保持一致。调用前需置为全零。</td>
      <td>INT32、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 只能从PyTorch侧调用，如想使用aclnn接口需要手动构造unique_indices入参，并确保调用Kernel前new_values Tensor已置为全零。
- 重索引后的indices值不能超过int32上限。
- 调用方须保证 `new_indices` 和 `new_values` 的输出空间足够存放去重后的全部结果。

## 调用说明

| 调用方式  | 样例代码                                                     | 说明                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn调用 | [test_aclnn_coalesce_sparse](./examples/test_aclnn_coalesce_sparse.cpp)   | 通过aclnnCoalesceSparse接口方式调用CoalesceSparse算子。 |
| 图模式 | [test_geir_coalesce_sparse](examples/test_geir_coalesce_sparse.cpp) | 通过[算子IR](op_graph/coalesce_sparse_proto.h)构图方式调用CoalesceSparse算子。 |
