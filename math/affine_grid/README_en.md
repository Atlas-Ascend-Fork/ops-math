# AffineGrid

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

Generates a normalized sampling grid for a 2D image or a 3D volume using one affine matrix per sample.

For a spatial dimension of length $L$, the normalized coordinate at zero-based position $i$ is

$$
g(i,L)=
\begin{cases}
0, & L=1,\\
2i/(L-1)-1, & L>1,\ \mathrm{align\_corners}=\mathrm{true},\\
(2i+1)/L-1, & L>1,\ \mathrm{align\_corners}=\mathrm{false}.
\end{cases}
$$

For sample $n$, the 2D grid point is $\theta_n[g(w,W),g(h,H),1]^{\mathsf{T}}$. For a 3D grid, insert the depth coordinate $g(d,D)$ before the final 1.

## Parameter Description

In graph mode, `N` is the batch size, `C` is the channel count, and `D`, `H`, and `W` are depth, height, and width.

| Parameter Name | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| `theta` | Input | Affine matrices of shape `[N,2,3]` or `[N,3,4]`. Matrix $n$ corresponds to $\theta_n$. | FLOAT16, FLOAT, BF16 | ND |
| `output_size` | Input | Output image or volume dimensions, given as `[N,C,H,W]` or `[N,C,D,H,W]`. | INT32 | ND |
| `y` | Output | Sampling grid of shape `[N,H,W,2]` or `[N,D,H,W,3]`, with the same type as `theta`. | FLOAT16, FLOAT, BF16 | ND |
| `align_corners` | Optional attribute | Set to true to align the endpoints with the centers of the corner pixels, or false to align them with the image edges. Defaults to false. | BOOL | - |

## Constraint Description

- The batch size `N` and each spatial dimension must be between 1 and 100000, inclusive.
- The batch size and number of spatial dimensions in `theta` must match `output_size`.

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| aclnn | [test_aclnn_affine_grid](./examples/test_aclnn_affine_grid.cpp) | Call [aclnnAffineGrid](./docs/aclnnAffineGrid_en.md). |
| Graph mode | [test_geir_affine_grid](./examples/test_geir_affine_grid.cpp) | Build a graph with the [AffineGrid operator IR](./op_graph/affine_grid_proto.h). |
