# Pinverse

简体中文 | [English](./README_en.md)

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960PR&960DT系列产品</term> | × |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | √ |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

通过奇异值分解计算实矩阵的Moore-Penrose伪逆。设输入矩阵$X=U\operatorname{diag}(\sigma_i)V^{\mathsf{T}}$，其中$\sigma_i$为奇异值，$t$为截断阈值。输出为

$$
Y=V\operatorname{diag}(s_i)U^{\mathsf{T}},\qquad
s_i=\begin{cases}
1/\sigma_i,&\sigma_i>t,\\
0,&\sigma_i\le t.
\end{cases}
$$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | 公式中的矩阵$X$，形状为`[M,N]`。`M`为行数，`N`为列数。 | DOUBLE、FLOAT | ND |
| `y` | 输出 | 公式中的伪逆矩阵$Y$，形状为`[N,M]`，类型与`x`相同。 | DOUBLE、FLOAT | ND |
| `rcond` | 可选属性 | 公式中的绝对阈值$t$，取值不小于0，图模式默认值为1e-15。 | FLOAT | - |

## 约束说明

- 输入必须为非空二维矩阵。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| 图模式调用 | [test_geir_pinverse](./examples/test_geir_pinverse.cpp) | 通过[算子IR](./op_graph/pinverse_proto.h)构图调用Pinverse算子。 |
