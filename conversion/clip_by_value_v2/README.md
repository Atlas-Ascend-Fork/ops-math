# ClipByValueV2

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

- 算子功能: 将输入的所有元素限制在[clipValueMin,clipValueMax]范围内，若元素大于clipValueMax则限制为clipValueMax，若元素小于clipValueMin则限制为clipValueMin，否则等于元素本身。
- 计算公式：

$$
{y}_{i} = min(max({{x}_{i}},{clip\_value\_min}_{i}),{clip\_value\_max}_{i})
$$

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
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
      <td>x</td>
      <td>输入</td>
      <td>输入张量。</td>
      <td>INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64 <br>
      FLOAT16、FLOAT、DOUBLE、BFLOAT16、COMPLEX64、COMPLEX128</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>clip_value_min</td>
      <td>输入</td>
      <td>限制元素范围的最小值。</td>
      <td>同输入张量x</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>clip_value_max</td>
      <td>输入</td>
      <td>限制元素范围的最大值。</td>
      <td>同输入张量x</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>将输入张量x裁剪后的输出张量。</td>
      <td>同输入张量x</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- 本表为算子内核支持的数据类型；aclnn接口支持的数据类型及类型转换规则见[aclnnClamp](./docs/aclnnClamp.md)。

## 约束说明

- 支持动态shape与动态rank。
- 仅FLOAT16、BFLOAT16、FLOAT、INT32、INT64支持clip_value_min、clip_value_max与x广播，在算子内部完成。
- 其余数据类型要求clip_value_min、clip_value_max为标量、或shape与x相同，否则计算报错。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API | [test_aclnn_clamp](./examples/test_aclnn_clamp.cpp) | 通过[aclnnClamp](./docs/aclnnClamp.md)接口方式调用clip_by_value_v2算子。    |
| aclnn API | [test_aclnn_clamp_max](./examples/test_aclnn_clamp_max.cpp) <br> [test_aclnn_inplace_clamp_max](./examples/test_aclnn_inplace_clamp_max.cpp) | 通过[aclnnClampMax&aclnnInplaceClampMax](./docs/aclnnClampMax&aclnnInplaceClampMax.md)接口方式调用clip_by_value_v2算子。    |
| aclnn API | [test_aclnn_clamp_max_tensor](./examples/test_aclnn_clamp_max_tensor.cpp) <br> [test_aclnn_inplace_clamp_max_tensor](./examples/test_aclnn_inplace_clamp_max_tensor.cpp) | 通过[aclnnClampMaxTensor&aclnnInplaceClampMaxTensor](./docs/aclnnClampMaxTensor&aclnnInplaceClampMaxTensor.md)接口方式调用clip_by_value_v2算子。    |
| aclnn API | [test_aclnn_clamp_min](./examples/test_aclnn_clamp_min.cpp) | 通过[aclnnClampMin](./docs/aclnnClampMin.md)接口方式调用clip_by_value_v2算子。    |
| aclnn API | [test_aclnn_clamp_min_tensor](./examples/test_aclnn_clamp_min_tensor.cpp) <br> [test_aclnn_inplace_clamp_min_tensor](./examples/test_aclnn_inplace_clamp_min_tensor.cpp) | 通过[aclnnClampMinTensor&aclnnInplaceClampMinTensor](./docs/aclnnClampMinTensor&aclnnInplaceClampMinTensor.md)接口方式调用clip_by_value_v2算子。    |
| aclnn API | [test_aclnn_clamp_tensor](./examples/test_aclnn_clamp_tensor.cpp) | 通过[aclnnClampTensor](./docs/aclnnClampTensor.md)接口方式调用clip_by_value_v2算子。    |
| aclnn API | [test_aclnn_hardtanh](./examples/test_aclnn_hardtanh.cpp) <br> [test_aclnn_inplace_hardtanh](./examples/test_aclnn_inplace_hardtanh.cpp) | 通过[aclnnHardtanh&aclnnInplaceHardtanh](./docs/aclnnHardtanh&aclnnInplaceHardtanh.md)接口方式调用clip_by_value_v2算子。    |
| GE图模式 | [test_geir_clip_by_value_v2](./examples/test_geir_clip_by_value_v2.cpp)   | 通过[算子IR](./op_graph/clip_by_value_v2_proto.h)构图方式调用clip_by_value_v2算子，参见[算子调用](../../docs/zh/invocation/quick_op_invocation.md)完成编译和验证。 |
