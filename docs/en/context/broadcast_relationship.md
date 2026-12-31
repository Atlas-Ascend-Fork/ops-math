# Broadcast Relationship

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-16T12:19:21.490Z pushedAt=2026-12-17T06:38:03.184Z nl=2 -->

This document introduces the broadcast relationship, describes the broadcast concept, the three broadcast rules, and the restriction conditions for broadcast failure, and provides a complete example of broadcast computation. It applies to users who need to use CANN operator APIs to handle operations on tensors of different shapes.

## Broadcast Concept

Broadcast describes how operators handle tensors (or arrays) of different shapes during computation. In most cases, tensors (or arrays) of different shapes are allowed to automatically expand their shapes during element-wise operations so that their dimensions become compatible with each other. Typically, the smaller tensor (or array) is "broadcast" to match the larger tensor (or array).

Currently, many CANN operator API parameters support broadcast in their shapes, which can improve computational efficiency and reduce memory usage (especially in large-scale data scenarios). For a more detailed introduction to broadcast techniques, refer to the [NumPy](https://numpy.org/doc/stable/user/basics.broadcasting.html) official website.

## Broadcast Rules

When performing broadcast computation, the following rules generally apply:

- **Rule 1**: If the arrays have different numbers of dimensions, all arrays are aligned to the array with the longest shape, and the missing dimensions are padded with 1 on the **left** until the numbers of dimensions are the same.

  > NOTE:
  > - Example 1: The number of dimensions is the number of dimensions in the shape of a tensor (or array). For example, x.shape=(1,1,2,4) has a dimension count of 4.
  > - Example 2: For example, to compute a+b, where a.shape=(2, 2, 3) and b.shape=(2, 3), array b is broadcast to b.shape=(1, 2, 3).

- **Rule 2**: If the arrays have the same number of dimensions and a dimension of one array is 1, the array with the dimension of 1 is stretched to match the corresponding dimension shape of the other array.

  > NOTE:
  > In this use case, broadcasting along one dimension is sufficient. For example, to compute a+b, where a.shape=(1, 3) and b.shape=(3, 1), the two arrays are broadcast to a.shape=(3, 3) and b.shape=(3, 3).

- **Rule 3**: If the dimension correspondence cannot be determined according to the API convention or the explicitly specified broadcast axis, or if after alignment the lengths of a certain corresponding dimension are not equal and neither is 1, the tensors cannot broadcast and an error will be reported.

  > Note: When a.shape=(2,2,2) and b.shape=(2,2), broadcasting along axes 0, 1, and 2 respectively corresponds to padding b to (1,2,2), (2,1,2), and (2,2,1), with different element correspondences. If the API has no default alignment convention, the broadcast axis must be explicitly specified. When right-aligned according to Rule 1, b is padded to (1,2,2) and can be broadcast.
  > For example, after aligning a.shape=(2,2,2) and b.shape=(2,3) according to Rule 1, the last-axis lengths 2 and 3 are incompatible, so the tensors cannot broadcast and an error will be reported.

Based on the above rules, the broadcast process generally first expands dimensions according to **Rule 1**, and then stretches shapes according to **Rule 2**. A specific example is as follows:

```text
Assume a.shape=(2,2,3), and the value takes the form:
[[[1 2 3],[4 5 6]],
 [[1 2 3],[4 5 6]]]
Assume b.shape=(2,3), and the value takes the form:
[[1 2 3],
 [-1 -2 -3]]
According to Rule 1, the dimension is extended, and b.shape=(1,2,3). The value is as follows:
[[[1 2 3],
  [-1 -2 -3]]]
According to Rule 2, the shape is stretched, and b.shape=(2,2,3). The value is as follows:
[[[1 2 3],[-1 -2 -3]],
 [[1 2 3],[-1 -2 -3]]]
Compute a+b. The actual result is as follows:
 [[[2 4 6],[3 3 3]],
  [[2 4 6],[3 3 3]]]
```

## Constraints

When the data types of inputs a and b that satisfy the broadcast relationship, or the deduced data types, are COMPLEX64, COMPLEX128, DOUBLE, INT16, UINT16, or UINT64, the following condition must be met in addition to the preceding broadcast rules. Otherwise, the broadcast fails, causing an error during operator execution.

- Condition: The number of segments after merging contiguous axes that need broadcasting and contiguous axes that do not need broadcasting must be less than 6.

- Meaning: Mark each axis of the shapes participating in the broadcast as "needs broadcasting" or "does not need broadcasting" (broadcast rules as described above). Adjacent axes with the same mark are merged into one segment (consecutive axes that need broadcasting form one segment, and consecutive axes that do not need broadcasting form one segment). The total number of segments after merging must be fewer than 6 (that is, no more than 5 segments). Otherwise, the broadcast fails.

- Example (indices start from 0):

  - When a.shape=\(5, 1, 5, 1, 5, 1\), b.shape=\(5, 5, 5, 5, 5, 5\): axes 0, 2, and 4 do not need broadcasting, and axes 1, 3, and 5 need broadcasting. No adjacent axes with the same state can be merged, so the dimensions have 6 segments in total, and the broadcast reports an error.
  - When a.shape=\(5, 1, 5, 5, 1, 1\), b.shape=\(5, 5, 5, 5, 5, 5\): axis 0 does not need broadcasting, axis 1 needs broadcasting, axes 2 and 3 do not need broadcasting (merged into one segment), and axes 4 and 5 need broadcasting (merged into one segment). The merged dimensions have 4 segments, and the broadcast succeeds.
