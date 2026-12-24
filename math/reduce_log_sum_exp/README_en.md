# ReduceLogSumExp

## Applicable Products

| Product                                                                | Supported |
|:------------------------------------------------------------------| :------: |
| <term>Ascend 960DT products</term>                            |    √     |
| <term>Ascend 950PR&950DT products</term>                            |    √     |
| <term>Atlas A3 products</term>                      |    √     |
| <term>Atlas A2 products</term>  |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                               |    ×     |
| <term>Atlas inference products</term>                                        |    √     |
| <term>Atlas training products</term>                                         |    √     |

## Description

- Operator function: returns the logarithm of the sum of exponentials of the input tensor along the specified dimensions.
- Computation formula:
  In the formula, x corresponds to the input parameter self, logsumexp(x) corresponds to the output parameter out, i is the dimension specified by dim, and j is the element index of the input on the specified dimension.
  $$
  logsumexp(x)_i = log\sum_{j} exp(x_{ij} )
  $$

- Example

```text
Example 1:
  self: [2, 3, 4]       # self_shape=[2, 3, 4];
  dim: [2]              # dim_shape=[2] of the specified dimension, dim_data = {1, 2};
  keepDim: false
  out: [2]              # out_shape=[2];

Example 2:
  self: [2, 3, 4]       # self_shape=[2, 3, 4];
  dim: [2]              # dim_shape=[2] of the specified dimension, dim_data = {1, 2};
  keepDim: true
  out: [2, 1, 1]        # out_shape=[2, 1, 1];
```

## Parameters

| Parameter | Input/Output/Attribute | Description | Data Type | Data Format |
| :--- | :--- | :--- | :--- | :--- |
| self | Input | Device-side aclTensor corresponding to x in the formula. It supports 0 to 8 dimensions. Its data type must be convertible to that of out (see [Type Conversion](../../docs/en/context/conversion_relationship.md)). It supports [non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) and the ND [data format](../../docs/en/context/data_format.md). If self is empty, the operator skips the reduction and sets all elements of out to -INF. | FLOAT, FLOAT16, BFLOAT16 (except on Atlas inference products and Atlas training products), INT32, INT64, INT16, INT8, UINT8, BOOL | ND |
| dim | Input | Host-side aclIntArray specifying the reduction dimensions, denoted by i in the formula. Each value must be in the range [-self.dim(), self.dim()-1]. If dim is [], the operator reduces over all dimensions. | INT64 | - |
| keepDim | Input | Host-side BOOL constant that specifies whether to retain the reduced dimensions. | BOOL | - |
| out | Output | Device-side aclTensor corresponding to $logsumexp(x)$ in the formula. It supports 0 to 8 dimensions. If keepDim is true, each dimension specified by dim has size 1. If keepDim is false, the operator removes the reduced dimensions. In both cases, all other dimensions must match those of self. The data type of self must be convertible to that of out (see [Type Conversion](../../docs/en/context/conversion_relationship.md)). The output supports [non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) and the ND [data format](../../docs/en/context/data_format.md). If out is empty, the operator writes no data. | FLOAT, FLOAT16, BFLOAT16 (except on Atlas inference products and Atlas training products) | ND |
| workspaceSize | Output | Returns the size of the workspace to allocate on the device. | - | - |
| executor | Output | Returns the operator executor, which contains the computation workflow. | - | - |

- <term>Atlas inference products</term> and <term>Atlas training products</term>: self supports FLOAT, FLOAT16, INT32, INT64, INT16, INT8, UINT8, and BOOL. Supported types for out are FLOAT and FLOAT16.
- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, and <term>Ascend 950PR&950DT products</term>: self supports FLOAT, FLOAT16, BFLOAT16, INT32, INT64, INT16, INT8, UINT8, and BOOL. Supported types for out are FLOAT, FLOAT16, and BFLOAT16.

## Constraints

None

## Invocation Description

| Invocation Method   | Sample Code                                                                         | Description                                                                                 |
| ---------------- |------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| aclnn API  | [test_aclnn_logsumexp.cpp](examples/test_aclnn_logsumexp.cpp) | Invokes the ReduceLogSumExp operator through the [aclnnLogSumExp](docs/aclnnLogSumExp_en.md) API. |
