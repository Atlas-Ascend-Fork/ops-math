# Cummax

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

沿指定维度计算累积最大值和对应索引。固定其他维度后，对从0开始的每个位置$i$，有

$$
y_i=\max_{0\le j\le i} x_j,\qquad
\mathrm{indices}_i=\max\{j\mid 0\le j\le i,\ x_j=y_i\}.
$$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | 待计算累积最大值的张量。 | FLOAT、DOUBLE、INT32、UINT8、INT16、INT8、INT64、UINT16、FLOAT16、UINT32、UINT64、BF16 | ND |
| `y` | 输出 | 累积最大值，形状和类型与`x`相同。 | FLOAT、DOUBLE、INT32、UINT8、INT16、INT8、INT64、UINT16、FLOAT16、UINT32、UINT64、BF16 | ND |
| `indices` | 输出 | 最大值在指定维度上的索引，从0开始，形状与`x`相同。 | INT32、INT64 | ND |
| `dim` | 属性 | 计算维度。设`x`的维数为$N$，取值范围为$[-N,N-1]$，负数从末维开始计数。 | INT | - |

## 约束说明

- AI CPU图模式要求`x`至少有一个维度。
- 最大值相等时，返回最近一次出现的位置。例如，输入`[2,1,2]`的索引输出为`[0,0,2]`。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn | [test_aclnn_cummax](./examples/test_aclnn_cummax.cpp) | 调用[aclnnCummax](./docs/aclnnCummax.md)接口。 |
| 图模式调用 | [test_geir_cummax](./examples/test_geir_cummax.cpp) | 通过[算子IR](./op_graph/cummax_proto.h)构图调用Cummax算子。 |
