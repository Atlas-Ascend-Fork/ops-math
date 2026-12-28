# AffineGrid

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

根据每个样本的仿射矩阵，为二维图像或三维体数据生成归一化采样网格。

对长度为$L$的空间维度，位置$i$从0开始。其归一化坐标为

$$
g(i,L)=
\begin{cases}
0, & L=1,\\
2i/(L-1)-1, & L>1,\ \mathrm{align\_corners}=\mathrm{true},\\
(2i+1)/L-1, & L>1,\ \mathrm{align\_corners}=\mathrm{false}.
\end{cases}
$$

对第$n$个样本，二维网格点为$\theta_n[g(w,W),g(h,H),1]^{\mathsf{T}}$。三维网格在常数1之前插入深度坐标$g(d,D)$。

## 参数说明

图模式下，`N`为批次大小，`C`为通道数，`D`、`H`、`W`分别为深度、高度、宽度。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `theta` | 输入 | 仿射矩阵，形状为`[N,2,3]`或`[N,3,4]`。第$n$个矩阵对应公式中的$\theta_n$。 | FLOAT16、FLOAT、BF16 | ND |
| `output_size` | 输入 | 输出图像或体数据的尺寸，取值为`[N,C,H,W]`或`[N,C,D,H,W]`。 | INT32 | ND |
| `y` | 输出 | 采样网格，形状为`[N,H,W,2]`或`[N,D,H,W,3]`，类型与`theta`相同。 | FLOAT16、FLOAT、BF16 | ND |
| `align_corners` | 可选属性 | 取true时将归一化区间的端点对齐到角像素中心，取false时对齐到图像边界。默认为false。 | BOOL | - |

## 约束说明

- 批次大小`N`和各空间维度的大小均须在1到100000之间。
- 仿射矩阵的批次大小和空间维数必须与`output_size`一致。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn | [test_aclnn_affine_grid](./examples/test_aclnn_affine_grid.cpp) | 调用[aclnnAffineGrid](./docs/aclnnAffineGrid.md)接口。 |
| 图模式调用 | [test_geir_affine_grid](./examples/test_geir_affine_grid.cpp) | 通过[算子IR](./op_graph/affine_grid_proto.h)构图调用AffineGrid算子。 |
