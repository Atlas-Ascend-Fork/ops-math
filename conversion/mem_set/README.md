# MemSet

[English](./README_en.md) | 简体中文

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960PR&960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

产品支持情况以本算子实际交付的平台为准。

## 功能说明

- 算子功能：按照sizes指定的大小和dtypes指定的数据类型，将values_int、values_float指定的初始值填充到各内存区域（如workspace），一次调用最多初始化256块内存区域。

- 本算子没有输入、输出Tensor，待初始化的内存区域由框架在运行时传入，初始化结果直接写回该内存区域。

- 计算公式：第$i$块内存区域按其数据类型长度划分为若干元素，每个元素均写入该内存区域的初始值：

  $$
  \mathrm{mem}_i[k] = v_i,\quad 0 \le k < \frac{S_i}{d_i}
  $$

  其中：
  - $S_i$为第$i$块内存区域的大小，单位为字节。
  - $d_i$为第$i$块内存区域的数据类型长度，单位为字节。
  - $v_i$为第$i$块内存区域的初始值。

- 版本演进：本算子的后续版本为[MemSetV2](../mem_set_v2/README.md)。与MemSet相比，MemSetV2以待初始化的Tensor作为输入x并原地进行初始化，内存区域的大小和数据类型不再通过属性指定，支持的数据类型增加了BFLOAT16和BOOL。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| sizes | 属性 | 各内存区域的大小，单位为字节，对应公式中的$S_i$；静态模式下列表长度即内存区域的数量。首元素小于等于0时为动态模式，内存区域的数量和大小改由框架下发。 | INT64 | - |
| dtypes | 可选属性 | 各内存区域的数据类型（对应公式中的$d_i$），元素为数据类型枚举值，支持INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、FLOAT32、FLOAT16。默认值为空列表`{}`，使用时不能为空。 | INT64 | - |
| values_int | 可选属性 | 整数类型内存区域的初始值（对应公式中的$v_i$），按区域顺序依次对应，元素个数等于整数类型内存区域的数量。默认值为空列表`{}`。 | INT64 | - |
| values_float | 可选属性 | FLOAT32、FLOAT16类型内存区域的初始值（对应公式中的$v_i$），按区域顺序依次对应，元素个数等于FLOAT32、FLOAT16类型内存区域的数量。默认值为空列表`{}`。 | FLOAT32 | - |

## 约束说明

- 一次调用的内存区域数量范围为[1, 256]。
- 各内存区域的大小必须能被对应数据类型的长度整除。
- dtypes不能为空，长度与内存区域数量一致，取值范围见[参数说明](#参数说明)。
- values_int、values_float按内存区域顺序紧凑填写：第k个整数类型内存区域取values_int的第k个元素，第k个FLOAT32、FLOAT16类型内存区域取values_float的第k个元素。sizes、dtypes、values_int、values_float四个列表长度全部相等时，tiling会改为按区域下标取值（values_float按下标的2倍读取），不应采用这种填写方式。
- 算子IR（Intermediate Representation，中间表示）标注为实验性接口（EXPERIMENTAL），请勿直接使用。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| 图模式调用 | - | 通过[算子IR](./op_graph/mem_set_proto.h)构图方式调用MemSet算子。 |
