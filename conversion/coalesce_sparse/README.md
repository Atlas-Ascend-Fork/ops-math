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
      <td>去重后的索引数。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>unique_indices</td>
      <td>输入</td>
      <td>长度与原始条目数相同的映射数组：第 i 项表示第 i 条原始输入对应的输出组号，取值范围为 [0, unique_len)。重复条目可映射到同一输出组号，例如原始条目 0、1、2 中第 0、2 条坐标重复时，可取 [0, 1, 0]。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>索引数组。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>values</td>
      <td>输入</td>
      <td>每个坐标对应的元素值。</td>
      <td>INT32、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>new_indices</td>
      <td>输出</td>
      <td>合并后的索引数组。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>new_values</td>
      <td>输出</td>
      <td>合并后的元素值。</td>
      <td>INT32、FLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 只能从PyTorch侧调用，如想使用aclnn接口需要手动构造unique_indices入参，并确保调用Kernel前new_values Tensor已置为全零。

- 重索引后的indices值不能超过int32上限。

## 调用说明

| 调用方式  | 样例代码                                                     | 说明                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn调用 | [test_aclnn_coalesce_sparse](./examples/test_aclnn_coalesce_sparse.cpp)   | 通过aclnnCoalesceSparse接口方式调用CoalesceSparse算子。 |
| 图模式 | [test_geir_coalesce_sparse](examples/test_geir_coalesce_sparse.cpp) | 通过[算子IR](op_graph/coalesce_sparse_proto.h)构图方式调用CoalesceSparse算子。 |
