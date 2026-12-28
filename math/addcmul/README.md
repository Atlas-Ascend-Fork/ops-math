# Addcmul

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：张量运算函数，用于执行乘法与加法的组合操作，将张量乘法（带缩放）+ 张量加法合并为单个操作。

- 计算公式：

$y = input\_data + value × x1 × x2$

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
      <td>input_data</td>
      <td>输入</td>
      <td>待进行addcmul计算的入参，公式中的input_data。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x1</td>
      <td>输入</td>
      <td>待进行addcmul计算的入参，公式中的x1。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>待进行addcmul计算的入参，公式中的x2。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>输入</td>
      <td>待进行addcmul计算的入参，公式中的value。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>待进行addcmul计算的出参，公式中的y。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- Atlas训练系列产品、Atlas推理系列产品：不支持BFLOAT16。
- AI CPU路径还支持DOUBLE、INT8、UINT8和INT64输入，`value`的数据类型须与`input_data`相同。

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码                                       | 说明                                                                                 |
| ---------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| aclnn API  | [test\_aclnn\_addcmul](./examples/test_aclnn_addcmul.cpp) <br> [test\_aclnn\_inplace\_addcmul](./examples/test_aclnn_inplace_addcmul.cpp) | 通过[aclnnAddcmul&aclnnInplaceAddcmul](./docs/aclnnAddcmul&aclnnInplaceAddcmul.md)接口方式调用Addcmul算子。 |
| GE图模式 | [test\_geir\_addcmul](./examples/test_geir_addcmul.cpp)   | 通过[算子IR](./op_graph/addcmul_proto.h)构图方式调用Addcmul算子，参见[算子调用](../../docs/zh/invocation/quick_op_invocation.md)完成编译和验证。 |
