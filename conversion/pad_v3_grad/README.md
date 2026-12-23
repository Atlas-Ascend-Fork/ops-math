# PadV3Grad

## 产品支持情况

| 产品                                              | 是否支持 |
|:------------------------------------------------| :------: |
| <term>Ascend 960DT系列产品</term>          |    √     |
| <term>Ascend 950PR&950DT系列产品</term>          |    √     |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>             |    ×     |
| <term>Atlas推理系列产品</term>                       |    √     |
| <term>Atlas训练系列产品</term>                       |    √     |

## 功能说明

- 算子功能：

  根据不同条件调用不同的底层padgrad算子（pad_v3_grad_replicate/pad_v3_grad_replication/pad_v4_grad/reflection_pad3d_grad）。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :----- | :------------- | :--- | :------- | :------- |
| x | 输入 | 待计算梯度的输入张量。 | BF16、FLOAT16、FLOAT | ND |
| paddings | 输入 | 填充量，1-D 张量，长度为输入 `x` 维度的 2 倍。 | INT32、INT64 | ND |
| y | 输出 | 输出梯度张量，shape 与 `x` 满足填充操作的数学关系，数据类型与 `x` 一致。 | BF16、FLOAT16、FLOAT | ND |
| mode | 属性 | 填充模式，可选值为 reflect、edge、constant、symmetric、circular，默认值为 reflect。 | STRING | - |
| paddings_contiguous | 属性 | 为 true 时 `paddings` 按 [[begin0, end0], [begin1, end1], ...] 排列；为 false 时按 [[begin0, begin1], ..., [end0, end1], ...] 排列，默认值为 true。 | BOOL | - |

## 约束说明

- `paddings` 的长度必须等于输入 `x` 维度的 2 倍。
- `mode` 决定实际调用的底层算子，具体调用关系见“调用说明”。

## 调用说明

  | 算子名称 | 对应README                                                        |调用条件     |
  |--------------|------------------------------------------------------------------------|-------------------------|
  | circular_pad_grad | [circular_pad_grad](../circular_pad_grad/README.md) |当输入模式（mode）“circular”时调用算子circular_pad_grad。|
  | pad_v4_grad | [pad_v4_grad](../pad_v4_grad/README.md) |当输入张量维度小于等于4，输入模式（mode）为“reflect”时调用算子pad_v4_grad。|
  | pad_v3_grad_replicate | [pad_v3_grad_replicate](../pad_v3_grad_replicate/README.md) |当输入张量维度小于等于4，输入模式（mode）为“edge”时调用算子pad_v3_grad_replicate。|
  | pad_v3_grad_replication | [pad_v3_grad_replication](../pad_v3_grad_replication/README.md) |当输入张量维度等于5，输入模式（mode）为“edge”时调用算子pad_v3_grad_replication。|
  | reflection_pad3d_grad | [reflection_pad3d_grad](../reflection_pad3d_grad/README.md) |当输入张量维度等于5，输入模式（mode）为“reflect”时调用算子reflection_pad3d_grad。|
