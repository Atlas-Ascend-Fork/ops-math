# Cummax

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| :--- | :---: |
| <term>Ascend 960PR&960DT products</term> | × |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | √ |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

## Function Description

Computes cumulative maxima and their indices along a specified dimension. With all other dimensions fixed, the values at each zero-based position $i$ are

$$
y_i=\max_{0\le j\le i} x_j,\qquad
\mathrm{indices}_i=\max\{j\mid 0\le j\le i,\ x_j=y_i\}.
$$

## Parameter Description

| Parameter Name | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| `x` | Input | Input tensor to scan. | FLOAT, DOUBLE, INT32, UINT8, INT16, INT8, INT64, UINT16, FLOAT16, UINT32, UINT64, BF16 | ND |
| `y` | Output | Cumulative maxima with the same shape and type as `x`. | FLOAT, DOUBLE, INT32, UINT8, INT16, INT8, INT64, UINT16, FLOAT16, UINT32, UINT64, BF16 | ND |
| `indices` | Output | Zero-based positions of the maxima along the specified dimension. The shape matches `x`. | INT32, INT64 | ND |
| `dim` | Attribute | Dimension to scan. For an input of rank $N$, the range is $[-N,N-1]$. Negative values count from the last dimension. | INT | - |

## Constraint Description

- In AI CPU graph mode, `x` must have at least one dimension.
- Ties use the most recent position. For example, `[2,1,2]` produces indices `[0,0,2]`.

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| aclnn | [test_aclnn_cummax](./examples/test_aclnn_cummax.cpp) | Call [aclnnCummax](./docs/aclnnCummax_en.md). |
| Graph mode | [test_geir_cummax](./examples/test_geir_cummax.cpp) | Build a graph with the [Cummax operator IR](./op_graph/cummax_proto.h). |
