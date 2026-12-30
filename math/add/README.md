# Add

## 产品支持情况

| 产品                                    | 是否支持 |
| :-------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term> |    √    |
| <term>Ascend 950PR&950DT系列产品</term> |    √    |
| <term>Atlas A3系列产品</term>           |    √    |
| <term>Atlas A2系列产品</term>           |    √    |
| <term>Atlas 200I/500 A2推理产品</term>  |    ×    |
| <term>Atlas推理系列产品</term>          |    ×    |
| <term>Atlas训练系列产品</term>          |    √    |
| <term>KirinX90处理器系列产品</term>    |    √    |
| <term>Kirin9030处理器系列产品</term>   |    √    |

## 功能说明

- 算子功能：对输入张量`x1`和`x2`执行逐元素加法（支持广播），输出张量`y`；算子本身不包含alpha、beta等缩放系数。
- 计算公式：

  $$
  y_i = x_{1,i} + x_{2,i}
  $$

- 接口说明：
  - `aclnnAdd`：两个张量相加，并通过标量`alpha`对`other`加权，计算公式为$out_i = self_i + alpha \times other_i$，结果写入输出张量`out`；`aclnnInplaceAdd`计算形式相同，将结果写回输入张量`selfRef`。
  - `aclnnAdds`：张量与标量相加，计算公式为$out_i = self_i + alpha \times other$，其中`other`为标量，结果写入输出张量`out`；`aclnnInplaceAdds`计算形式相同，将结果写回输入张量`selfRef`。
  - `aclnnAddV3`：标量与张量相加，计算公式为$out_i = self + alpha \times other_i$，其中`self`为标量，结果写入输出张量`out`；`aclnnInplaceAddV3`计算形式相同，将结果写回输入张量`other`。
- 与AddV2的关系：在Add与AddV2共同支持的数据类型范围内，两者的数学语义一致；差异在于数据类型和调用通路，AddV2仅支持GE图模式且不提供同名aclnn接口，详见[AddV2](../add_v2/README.md)。

## 参数说明

<table style="table-layout: fixed; width: 880px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 320px">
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
      <td>x1</td>
      <td>输入</td>
      <td>公式中的输入张量x<sub>1</sub>。</td>
      <td>BOOL, INT8, INT32, INT64, UINT8, FLOAT16, BFLOAT16, FLOAT32, COMPLEX64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>公式中的输入张量x<sub>2</sub>。</td>
      <td>同x1</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的输出张量y。</td>
      <td>同x1</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- 本表为算子内核支持的数据类型；aclnn接口支持的数据类型及类型转换规则见[aclnnAdd和aclnnInplaceAdd](docs/aclnnAdd&aclnnInplaceAdd.md)。

## 约束说明

- 不支持 STRING 数据类型。算子IR（add\_proto.h）中注册 DT\_STRING 仅为兼容 TensorFlow Add 算子，图模式（GEIR）调用通路虽可通过类型推断，但无对应kernel实现，运行时会失败。
- COMPLEX32 仅 Ascend 950/960DT 内核实现支持，aclnnAdd / aclnnInplaceAdd 接口及图模式通路均不支持，请使用 COMPLEX64。
- KirinX90/Kirin9030系列产品支持INT8，UINT8，INT32，FLOAT16，FLOAT32数据类型

## 调用说明

| 调用方式   | 样例代码                                       | 说明                                                                                 |
| ---------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| aclnn API  | [test\_aclnn\_add](./examples/test_aclnn_add.cpp) | 通过[aclnnAdd和aclnnInplaceAdd](./docs/aclnnAdd&aclnnInplaceAdd.md)接口方式调用Add算子。 |
| GE图模式 | [test\_geir\_add](./examples/test_geir_add.cpp)   | 通过[算子IR](./op_graph/add_proto.h)构图方式调用Add算子，参见[算子调用](../../docs/zh/invocation/quick_op_invocation.md)完成编译和验证。 |
| aclnn API | [test_aclnn_adds.cpp](./examples/test_aclnn_adds.cpp) | 通过[aclnnAdds&aclnnInplaceAdds](./docs/aclnnAdds&aclnnInplaceAdds.md)接口方式调用add算子。 |
