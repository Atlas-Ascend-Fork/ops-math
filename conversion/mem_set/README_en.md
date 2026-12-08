# MemSet

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| :--- | :---: |
| <term>Ascend 960PR&960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

The product support status follows the platforms on which this operator is actually delivered.

## Function Description

- Operator function: fills each memory region (for example, workspace) with the initial values specified by values_int and values_float, according to the sizes specified by sizes and the data types specified by dtypes. A single call can initialize up to 256 memory regions.

- This operator has no input or output tensors. The memory regions to be initialized are passed in by the framework at run time, and the initialization result is written back to these memory regions directly.

- Formula: the $i$-th memory region is divided into elements based on the length of its data type, and each element is set to the initial value of the region:

  $$
  \mathrm{mem}_i[k] = v_i,\quad 0 \le k < \frac{S_i}{d_i}
  $$

  Here:
  - $S_i$ is the size of the $i$-th memory region, in bytes.
  - $d_i$ is the length of the data type of the $i$-th memory region, in bytes.
  - $v_i$ is the initial value of the $i$-th memory region.

- Version evolution: the successor of this operator is [MemSetV2](../mem_set_v2/README_en.md). Compared with MemSet, MemSetV2 takes the tensors to be initialized as the input x and initializes them in place; the sizes and data types of the memory regions are no longer specified through attributes, and BFLOAT16 and BOOL are added to the supported data types.

## Parameter Description

| Parameter Name | Input/Output/Attribute | Description | Data Type | Data Format |
| :--- | :--- | :--- | :--- | :--- |
| sizes | Attribute | Size of each memory region, in bytes, corresponding to $S_i$ in the formula. In static mode, the list length equals the number of memory regions. If the first element is less than or equal to 0, the operator works in dynamic mode and the number and sizes of the memory regions are delivered by the framework. | INT64 | - |
| dtypes | Optional attribute | Data type of each memory region, corresponding to $d_i$ in the formula. Each element is a data type enumeration value. The supported values are INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64, FLOAT32, and FLOAT16. The default value is an empty list `{}`. This attribute cannot be empty in actual use. | INT64 | - |
| values_int | Optional attribute | Initial values of integer-type memory regions, corresponding to $v_i$ in the formula and mapped to the regions in order. The number of elements equals the number of integer-type memory regions. The default value is an empty list `{}`. | INT64 | - |
| values_float | Optional attribute | Initial values of FLOAT32 and FLOAT16 memory regions, corresponding to $v_i$ in the formula and mapped to the regions in order. The number of elements equals the number of FLOAT32 and FLOAT16 memory regions. The default value is an empty list `{}`. | FLOAT32 | - |

## Constraint Description

- The number of memory regions initialized by a single call must be in the range [1, 256].
- The size of each memory region must be exactly divisible by the length of the corresponding data type.
- dtypes cannot be empty, and its length must equal the number of memory regions. For the value range, see [Parameter Description](#parameter-description).
- values_int and values_float are filled compactly in the order of the memory regions: the k-th integer-type memory region takes the k-th element of values_int, and the k-th FLOAT32 or FLOAT16 memory region takes the k-th element of values_float. If sizes, dtypes, values_int, and values_float all have the same length, the tiling instead indexes by region (values_float is read at twice the index); do not use this layout.
- The operator IR (Intermediate Representation) is marked as an experimental interface; do not use it directly.

## Invocation Description

| Invocation Method | Invocation Sample | Description |
| :--- | :--- | :--- |
| Graph-mode invocation | - | Invokes the MemSet operator by building a graph through the [operator IR](./op_graph/mem_set_proto.h). |
