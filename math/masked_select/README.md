# MaskedSelect

简体中文 | [English](./README_en.md)

## 功能说明

根据布尔掩码 `mask` 从输入张量 `x` 中选择元素，输出一维张量 `y`。`x` 和 `mask` 支持广播，输出元素按广播后的逻辑顺序排列。

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | 待选择的输入张量。 | FLOAT、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、BOOL、BFLOAT16 | ND |
| `mask` | 输入 | 布尔选择掩码，类型为 BOOL。 | BOOL | ND |
| `y` | 输出 | 选择结果，一维张量，类型与 `x` 相同。 | 与 `x` 相同 | ND |

## 约束说明

- `x` 和 `mask` 的形状必须满足广播关系。
- `y` 必须是一维张量。
- AICPU kernel 支持标量输入、广播输入和空结果。

## 调用说明

图模式复用 CANN 的 `MaskedSelect` 原型，`op_graph` 提供数据类型推导。调用 `aclnnMaskedSelect` 时，具体执行路径取决于芯片型号。
