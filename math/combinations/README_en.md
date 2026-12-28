# Combinations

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

Enumerates combinations of $r$ elements of a 1D tensor in lexicographic order of their input positions. Each row preserves the input order.

For an input of length $n$, strictly increasing positions give $\binom{n}{r}$ rows without replacement. With replacement, positions may repeat, giving $\binom{n+r-1}{r}$ rows.

## Parameter Description

| Parameter Name | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| `x` | Input | A 1D tensor of length $n$. | DOUBLE, FLOAT, FLOAT16, INT16, INT32, INT64, INT8, UINT16, UINT32, UINT64, UINT8, COMPLEX128, COMPLEX64, BOOL | ND |
| `y` | Output | A tensor of shape `[count,r]` with the type of `x`. Each of the `count` rows contains one combination. | DOUBLE, FLOAT, FLOAT16, INT16, INT32, INT64, INT8, UINT16, UINT32, UINT64, UINT8, COMPLEX128, COMPLEX64, BOOL | ND |
| `r` | Optional attribute | Number of elements per combination, with $1 \le r \le n$. Defaults to 2. | INT | - |
| `with_replacement` | Optional attribute | Set to true to allow a position to be selected repeatedly, or false to select it at most once. Defaults to false. | BOOL | - |

## Constraint Description

- Equal values at different positions are treated as distinct elements, so output rows may be identical.

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| Graph mode | [test_geir_combinations](./examples/test_geir_combinations.cpp) | Build a graph with the [Combinations operator IR](./op_graph/combinations_proto.h). |
