# ClipByValueV2

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                             |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

- Operator function: limits all elements of the input to the range [clipValueMin,clipValueMax]. If an element is greater than clipValueMax, it is limited to clipValueMax. If an element is less than clipValueMin, it is limited to clipValueMin. Otherwise, it equals the element itself.
- Computation formula:

$$
{y}_{i} = min(max({{x}_{i}},{clip\_value\_min}_{i}),{clip\_value\_max}_{i})
$$

## Parameter Description

<table style="table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>Input tensor.</td>
      <td>INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64 <br>
      FLOAT16, FLOAT, DOUBLE, BFLOAT16, COMPLEX64, COMPLEX128</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>clip_value_min</td>
      <td>Input</td>
      <td>Minimum value that limits the element range.</td>
      <td>Same as the input tensor x</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>clip_value_max</td>
      <td>Input</td>
      <td>Maximum value that limits the element range.</td>
      <td>Same as the input tensor x</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor after clipping the input tensor x.</td>
      <td>Same as the input tensor x</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- The table lists the data types supported by the operator kernel. For the data types and type conversion rules supported by the aclnn APIs, see [aclnnClamp](./docs/aclnnClamp_en.md).

## Constraint Description

- Dynamic shape and dynamic rank are supported.
- Only FLOAT16, BFLOAT16, FLOAT, INT32, and INT64 support broadcasting between clip_value_min, clip_value_max, and x, which is completed inside the operator.
- For the remaining data types, clip_value_min and clip_value_max must be scalars or have the same shape as x; otherwise the computation reports an error.

## Invocation Description

| Invocation Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API | [test_aclnn_clamp](./examples/test_aclnn_clamp.cpp) | Invokes the clip_by_value_v2 operator through the [aclnnClamp](./docs/aclnnClamp_en.md) API.    |
| aclnn API | [test_aclnn_clamp_max](./examples/test_aclnn_clamp_max.cpp) <br> [test_aclnn_inplace_clamp_max](./examples/test_aclnn_inplace_clamp_max.cpp) | Invokes the clip_by_value_v2 operator through the [aclnnClampMax&aclnnInplaceClampMax](./docs/aclnnClampMax&aclnnInplaceClampMax_en.md) API.    |
| aclnn API | [test_aclnn_clamp_max_tensor](./examples/test_aclnn_clamp_max_tensor.cpp) <br> [test_aclnn_inplace_clamp_max_tensor](./examples/test_aclnn_inplace_clamp_max_tensor.cpp) | Invokes the clip_by_value_v2 operator through the [aclnnClampMaxTensor&aclnnInplaceClampMaxTensor](./docs/aclnnClampMaxTensor&aclnnInplaceClampMaxTensor_en.md) API.    |
| aclnn API | [test_aclnn_clamp_min](./examples/test_aclnn_clamp_min.cpp) | Invokes the clip_by_value_v2 operator through the [aclnnClampMin](./docs/aclnnClampMin_en.md) API.    |
| aclnn API | [test_aclnn_clamp_min_tensor](./examples/test_aclnn_clamp_min_tensor.cpp) <br> [test_aclnn_inplace_clamp_min_tensor](./examples/test_aclnn_inplace_clamp_min_tensor.cpp) | Invokes the clip_by_value_v2 operator through the [aclnnClampMinTensor&aclnnInplaceClampMinTensor](./docs/aclnnClampMinTensor&aclnnInplaceClampMinTensor_en.md) API.    |
| aclnn API | [test_aclnn_clamp_tensor](./examples/test_aclnn_clamp_tensor.cpp) | Invokes the clip_by_value_v2 operator through the [aclnnClampTensor](./docs/aclnnClampTensor_en.md) API.    |
| aclnn API | [test_aclnn_hardtanh](./examples/test_aclnn_hardtanh.cpp) <br> [test_aclnn_inplace_hardtanh](./examples/test_aclnn_inplace_hardtanh.cpp) | Invokes the clip_by_value_v2 operator through the [aclnnHardtanh&aclnnInplaceHardtanh](./docs/aclnnHardtanh&aclnnInplaceHardtanh_en.md) API.    |
| GE graph mode | [test_geir_clip_by_value_v2](./examples/test_geir_clip_by_value_v2.cpp)   | Invokes the clip_by_value_v2 operator by building a graph through the [operator IR](./op_graph/clip_by_value_v2_proto.h). For compilation and verification, see [Compile and Run Samples](../../docs/en/context/compile_and_run_sample.md). |
