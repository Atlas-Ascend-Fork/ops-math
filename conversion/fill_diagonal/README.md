# FillDiagonal

## 功能说明

将输入张量 `x` 的主对角线元素替换为 `fill_value`，其余元素保持不变。输出 `y` 与 `x` 的形状和数据类型相同。

## 参数说明

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| x | 输入 | 至少二维的 ND 张量，支持 FLOAT16、FLOAT、DOUBLE、INT8、INT16、INT32、INT64、UINT8、BOOL、BFLOAT16。 |
| fill_value | 必选属性 | FLOAT 类型的填充值。 |
| wrap | 可选属性 | BOOL 类型，默认为 false。对于行数大于列数加一的二维矩阵，设为 true 时从下一段的第一列继续填充。 |
| y | 输出 | 填充后的 ND 张量。 |

## 约束说明

输入超过二维时，各维度的长度必须相等，`wrap` 不生效。

## 调用示例

[aclnnInplaceFillDiagonal](../fill_diagonal_v2/docs/aclnnInplaceFillDiagonal.md) 根据产品型号调用 FillDiagonal 的 AI CPU 实现或 [FillDiagonalV2](../fill_diagonal_v2/README.md) 的 AI Core 实现。支持的产品型号请参见接口文档。

参见[接口示例](../fill_diagonal_v2/examples/test_aclnn_fill_diagonal_v2.cpp)。
