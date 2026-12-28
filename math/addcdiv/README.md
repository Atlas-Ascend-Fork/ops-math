# Addcdiv

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                                   |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：张量运算函数，用于执行乘除加组合操作，将张量除法（带缩放）+ 张量加法合并为单个操作。

- 计算公式：

$y = \mathrm{input\_data} + value \times (x1 / x2)$

## 参数说明

下表列出<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>的AICore参数。aclnn接口支持的数据类型见对应的接口文档。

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
      <td>input_data</td>
      <td>输入</td>
      <td>待进行addcdiv计算的入参，公式中的input_data。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x1</td>
      <td>输入</td>
      <td>待进行addcdiv计算的入参，公式中的x1。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>待进行addcdiv计算的入参，公式中的x2。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>输入</td>
      <td>公式中的缩放系数value，仅包含一个元素。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>待进行addcdiv计算的出参，公式中的y。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- 其他产品的参数类型请参见[算子IR](./op_graph/addcdiv_proto.h)和对应接口文档。
- <term>Atlas训练系列产品</term>：不支持BFLOAT16。
- GE图模式下，input_data、x1、x2和y的数据类型必须一致。
- AI CPU路径还支持DOUBLE和INT64输入，`value`也可为INT32。INT64输入的除数不能为0。

## 约束说明

- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：value的数据类型与input_data相同或为FLOAT。
- input_data、x1和x2的shape需满足[广播规则](../../docs/zh/context/broadcast_relationship.md)。

## 调用说明

| 调用方式   | 样例代码                                       | 说明                                                                                 |
| ---------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| aclnn API  | [test\_aclnn\_addcdiv](./examples/test_aclnn_addcdiv.cpp) <br> [test\_aclnn\_Inplace\_addcdiv](./examples/test_aclnn_Inplace_addcdiv.cpp) | 通过[aclnnAddcdiv&aclnnInplaceAddcdiv](./docs/aclnnAddcdiv&aclnnInplaceAddcdiv.md)接口方式调用Addcdiv算子。 |
| GE图模式 | [test\_geir\_addcdiv](./examples/test_geir_addcdiv.cpp)   | 通过[算子IR](./op_graph/addcdiv_proto.h)构图方式调用Addcdiv算子，参见[算子调用](../../docs/zh/invocation/quick_op_invocation.md)完成编译和验证。 |
