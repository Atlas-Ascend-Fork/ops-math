# Combinations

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

按输入位置的字典序枚举一维张量中长度为$r$的组合。每一行由所选位置的元素按原顺序组成。

设输入长度为$n$。不允许重复选取时，位置严格递增，输出行数为$\binom{n}{r}$。允许重复选取时，位置可以相同，输出行数为$\binom{n+r-1}{r}$。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | 长度为$n$的一维张量。 | DOUBLE、FLOAT、FLOAT16、INT16、INT32、INT64、INT8、UINT16、UINT32、UINT64、UINT8、COMPLEX128、COMPLEX64、BOOL | ND |
| `y` | 输出 | 组合结果，形状为`[count,r]`。`count`为组合数，类型与`x`相同。 | DOUBLE、FLOAT、FLOAT16、INT16、INT32、INT64、INT8、UINT16、UINT32、UINT64、UINT8、COMPLEX128、COMPLEX64、BOOL | ND |
| `r` | 可选属性 | 每组的元素个数，取值范围为$1 \le r \le n$，默认为2。 | INT | - |
| `with_replacement` | 可选属性 | 取true时允许重复选取同一位置，取false时不允许。默认为false。 | BOOL | - |

## 约束说明

- 相同值出现在不同位置时，按不同元素处理，输出中可能存在相同的行。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| 图模式调用 | [test_geir_combinations](./examples/test_geir_combinations.cpp) | 通过[算子IR](./op_graph/combinations_proto.h)构图调用Combinations算子。 |
