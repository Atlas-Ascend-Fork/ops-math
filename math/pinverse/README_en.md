# Pinverse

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

Computes the Moore–Penrose pseudoinverse of a real matrix by singular value decomposition. Let $X=U\operatorname{diag}(\sigma_i)V^{\mathsf{T}}$, where $\sigma_i$ are the singular values and $t$ is the cutoff. The output is

$$
Y=V\operatorname{diag}(s_i)U^{\mathsf{T}},\qquad
s_i=\begin{cases}
1/\sigma_i,&\sigma_i>t,\\
0,&\sigma_i\le t.
\end{cases}
$$

## Parameter Description

| Parameter Name | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| `x` | Input | Matrix $X$ of shape `[M,N]`, with `M` rows and `N` columns. | DOUBLE, FLOAT | ND |
| `y` | Output | Pseudoinverse $Y$ of shape `[N,M]` with the type of `x`. | DOUBLE, FLOAT | ND |
| `rcond` | Optional attribute | Absolute cutoff $t$, which must be nonnegative. The graph-mode default is 1e-15. | FLOAT | - |

## Constraint Description

- The input must be a nonempty 2D matrix.

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| Graph mode | [test_geir_pinverse](./examples/test_geir_pinverse.cpp) | Build a graph with the [Pinverse operator IR](./op_graph/pinverse_proto.h). |
