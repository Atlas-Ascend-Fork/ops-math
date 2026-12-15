# Cumprod

## 产品支持情况

| 产品 | 是否支持本目录的AICore实现 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

Atlas A3和Atlas A2系列产品沿用已有的ACLNN AICPU实现。

## 功能说明

- 算子功能：沿输入张量 `x` 的指定维度 `axis` 计算累积乘积，输出张量 `y` 与 `x` 的形状相同。
- 计算公式：固定其他维度的下标。当 `exclusive` 和 `reverse` 均为 `false` 时，设 $i$ 是从0开始的轴下标，则：

$$
y_i = \prod_{j=0}^{i} x_j
$$

图模式支持正向和反向累积。排除模式不计入当前位置，因此扫描方向上的第一个输出元素为1。ACLNN接口执行正向包含累积。

## 参数说明

下表为Ascend 950 AICore图模式的参数。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| `x` | 输入 | 待计算累积乘积的张量。 | FLOAT、FLOAT16、BFLOAT16、INT32、INT8、UINT8 | ND |
| `axis` | 输入 | 指定累积乘积的维度，取值为 `[-rank(x), rank(x))`；当 `x` 为零维时，只能取 `0` 或 `-1`。 | INT32、INT64 | ND |
| `exclusive` | 属性 | 默认值为 `false`，包含当前位置；设为 `true` 时不包含当前位置。 | BOOL | - |
| `reverse` | 属性 | 默认值为 `false`，沿下标递增方向累积；设为 `true` 时沿下标递减方向累积。 | BOOL | - |
| `y` | 输出 | 累积乘积结果，形状和数据类型均与 `x` 相同。 | 与 `x` 相同 | ND |

## 约束说明

- 图模式的 `axis` 张量只包含一个元素。输入至少为二维时，Tiling阶段需要能读到 `axis` 的值。
- Ascend 950的ACLNN路径对FLOAT16、BFLOAT16使用FLOAT中间结果，累积完成后转换回输出类型。图模式使用输入数据类型累积。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| ACLNN调用 | [test_aclnn_cumprod](./examples/test_aclnn_cumprod.cpp) | 通过 [aclnnCumprod / aclnnInplaceCumprod](./docs/aclnnCumprod&aclnnInplaceCumprod.md) 接口调用。 |
| ACLNN调用 | [test_aclnn_cumprod_aicore](./examples/test_aclnn_cumprod_aicore.cpp) | 在Ascend 950上调用 `aclnnCumprod`。 |
| 图模式调用 | [test_geir_cumprod](./examples/test_geir_cumprod.cpp) | 使用[公共算子原型](../../common/inc/op_graph/op_math_proto_extend.h)中的 `Cumprod` 构图。 |
