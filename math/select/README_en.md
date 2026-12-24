# select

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

+ Operator function: selects elements from self or other based on the condition and returns them (broadcast is supported).
+ The computation formula is as follows:

$$
out_i=where(self_i,other_i,condition_i)=\begin{cases}
  self_i, & \text{if condition}_i \\
  other_i, & \text{otherwise}
   \end{cases}
$$

## Function Prototype

Each operator uses a [two-phase API](../../docs/en/context/two_phase_api.md). Call the "aclnnSWhereGetWorkspaceSize" API first to obtain the workspace size required for the computation and the executor that contains the operator computation process, and then call the "aclnnSWhere" API to execute the computation.

- `aclnnStatus aclnnSWhereGetWorkspaceSize(const aclTensor *condition, const aclTensor *self, const aclTensor *other, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)`
- `aclnnStatus aclnnSWhere(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)`

## aclnnSWhereGetWorkspaceSize

* **Parameters**:
  - condition (aclTensor*, compute input): Input `condition` in the formula, which is an aclTensor on the device. The aclnn API supports empty tensors and 0-dimensional tensors (scalars). The data types support UINT8 and BOOL; when the data type is UINT8, a non-zero value is regarded as True and 0 as False. [Non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) are supported, and the shape of condition and those of self and other must meet the [broadcast relationship](../../docs/en/context/broadcast_relationship.md). [Non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) are supported, the supported [data format](../../docs/en/context/data_format.md) is ND, and the number of data dimensions cannot exceed 8.

  - self (aclTensor*, compute input): Input `self` in the formula. Its data type and the data type of other must meet the data type deduction rules (see [Deduction Relationship](../../docs/en/context/deduction_relationship.md)). It is an aclTensor on the device. The aclnn API supports empty tensors and 0-dimensional tensors (scalars). Its shape and the shapes of other and condition must meet the [broadcast relationship](../../docs/en/context/broadcast_relationship.md). [Non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) are supported, the supported [data format](../../docs/en/context/data_format.md) is ND, and the number of data dimensions cannot exceed 8.
    - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: The data types support FLOAT, INT32, UINT64, INT64, UINT32, FLOAT16, UINT16, INT16, INT8, UINT8, DOUBLE, BOOL, COMPLEX64, COMPLEX128, BFLOAT16, FLOAT8_E4M3FN, FLOAT8_E5M2.
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: The data types support FLOAT, INT32, UINT64, INT64, UINT32, FLOAT16, UINT16, INT16, INT8, UINT8, DOUBLE, BOOL, COMPLEX64, COMPLEX128, BFLOAT16.
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: FLOAT8_E4M3FN and FLOAT8_E5M2 are not supported.
    - <term>Atlas inference products</term> and <term>Atlas training products</term>: The data types support FLOAT, INT32, UINT64, INT64, UINT32, FLOAT16, UINT16, INT16, INT8, UINT8, DOUBLE, BOOL, COMPLEX64, COMPLEX128.
  - other (aclTensor*, compute input): Input `other` in the formula. Its data type and the data type of self must meet the data type deduction rules (see [Deduction Relationship](../../docs/en/context/deduction_relationship.md)). It is an aclTensor on the device. The aclnn API supports empty tensors and 0-dimensional tensors (scalars). Its shape and the shapes of self and condition must meet the [broadcast relationship](../../docs/en/context/broadcast_relationship.md). [Non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) are supported, the supported [data format](../../docs/en/context/data_format.md) is ND, and the number of data dimensions cannot exceed 8.
    - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: The data types support FLOAT, INT32, UINT64, INT64, UINT32, FLOAT16, UINT16, INT16, INT8, UINT8, DOUBLE, BOOL, COMPLEX64, COMPLEX128, BFLOAT16, FLOAT8_E4M3FN, FLOAT8_E5M2.
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: The data types support FLOAT, INT32, UINT64, INT64, UINT32, FLOAT16, UINT16, INT16, INT8, UINT8, DOUBLE, BOOL, COMPLEX64, COMPLEX128, BFLOAT16.
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: FLOAT8_E4M3FN and FLOAT8_E5M2 are not supported.
    - <term>Atlas inference products</term> and <term>Atlas training products</term>: The data types support FLOAT, INT32, UINT64, INT64, UINT32, FLOAT16, UINT16, INT16, INT8, UINT8, DOUBLE, BOOL, COMPLEX64, COMPLEX128.
  - out (aclTensor \*, compute output): Output `out` in the formula. [Non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) are supported. It is an aclTensor on the device. The aclnn API supports empty tensors and 0-dimensional tensors (scalars). Shape: for the aclnn API, it is the shape of self, other, and condition after broadcast. In GE graph mode, the shapes of self and other must be the same, and the shape of out is the same as that of self. The number of dimensions of condition cannot be greater than that of self; when the dimensions are insufficient, 1 is padded at the end to align with the dimensions of self (left-aligned, for example, when condition is (2,) and self is (2,3), condition is handled as (2,1)); the aclnn API uses right-aligned broadcasting, and the two are different. [Non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) are supported, the supported [data format](../../docs/en/context/data_format.md) is ND, and the number of data dimensions cannot exceed 8.
    - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: The data types support FLOAT, INT32, UINT64, INT64, UINT32, FLOAT16, UINT16, INT16, INT8, UINT8, DOUBLE, BOOL, COMPLEX64, COMPLEX128, BFLOAT16, FLOAT8_E4M3FN, FLOAT8_E5M2.
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: The data types support FLOAT, INT32, UINT64, INT64, UINT32, FLOAT16, UINT16, INT16, INT8, UINT8, DOUBLE, BOOL, COMPLEX64, COMPLEX128, BFLOAT16.
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: FLOAT8_E4M3FN and FLOAT8_E5M2 are not supported.
    - <term>Atlas inference products</term> and <term>Atlas training products</term>: The data types support FLOAT, INT32, UINT64, INT64, UINT32, FLOAT16, UINT16, INT16, INT8, UINT8, DOUBLE, BOOL, COMPLEX64, COMPLEX128.

  - workspaceSize (uint64_t \*, output parameter): Returns the size of the workspace to be allocated on the Device side.
  - executor(aclOpExecutor\*\*, output parameter): Returns the op executor, which contains the operator computation flow.
* **Return value**:
  aclnnStatus: Return status code. For details, see [aclnn Return Codes](../../docs/en/context/aclnn_return_code.md).

```text
The first-phase API performs input parameter validation and returns an error in the following scenarios:
Return 161001 (ACLNN_ERR_PARAM_NULLPTR): The input self, other, condition, or out is a null pointer.
Return 161002 (ACLNN_ERR_PARAM_INVALID): 1. The data type and dimensions of self, other, or condition are not within the supported range.
                                      2. Data type deduction cannot be performed between self and other.
                                      3. The broadcast deduction of self, other, and condition fails, or the broadcast result is different from the shape of out.
```

## aclnnSWhere

* **Parameters**:

  - workspace (void \*, input parameter): Memory address of the workspace allocated on the Device side.
  - workspaceSize (uint64_t, input parameter): Size of the workspace allocated on the Device side, obtained by calling the first-phase API aclnnSWhereGetWorkspaceSize.
  - executor(aclOpExecutor \*, input parameter): op executor, which contains the operator computation flow.
  - stream (aclrtStream, input parameter): Stream for executing tasks.

* **Return value**:
  aclnnStatus: Return status code. For details, see [aclnn Return Codes](../../docs/en/context/aclnn_return_code.md).

## Constraint Description

- Deterministic computation:
  - aclnnSWhere defaults to a deterministic implementation.
- Dynamic shape and dynamic rank are supported.
- <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: When the data type is FLOAT8_E4M3FN or FLOAT8_E5M2, self, other, and out must use the same FLOAT8 type, and mixing with other data types is not supported.

## Invocation Description

| Invocation Method   | Sample Code                                       | Description                                                                                 |
| ---------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| aclnn API  | [test\_aclnn\_s\_where](./examples/test_aclnn_s_where.cpp) | Invokes the select operator through the [aclnnSWhere](./docs/aclnnSWhere_en.md) APIs |
| GE graph mode | [test\_geir\_select](./examples/test_geir_select.cpp)   | Invokes the Select operator by building a graph through the [operator IR](./op_graph/select_proto.h). For compilation and verification, see [Compile and Run Samples](../../docs/en/context/compile_and_run_sample.md). |
