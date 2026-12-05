# Bias

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | √ |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

Bias 按照 `axis`、`num_axes` 和 `bias_from_blob` 推导 `bias` 的逻辑广播形状，并计算 `y = x + broadcast(bias)`。

计算公式如下：

$$y_i = x_i + bias_i$$

`broadcast(bias)` 的推导规则如下：

- `axis < 0` 时，先执行 `axis += rank(x)`。
- `bias_from_blob = true` 且 `num_axes = -1` 时，`broadcast_shape = [1] * axis + shape(bias)`。
- `bias_from_blob = true` 且 `num_axes = 0` 时，`broadcast_shape = [1] * rank(x)`。
- `bias_from_blob = true` 且 `num_axes > 0` 时，`broadcast_shape = [1] * axis + shape(bias) + [1] * (rank(x) - axis - num_axes)`。
- `bias_from_blob = false` 且 `bias` 为单元素时，`broadcast_shape = [1] * rank(x)`。
- `bias_from_blob = false` 的其它场景，`broadcast_shape = [1] * axis + shape(bias) + [1] * (rank(x) - axis - rank(bias))`。

## 参数说明

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 380px">
  <col style="width: 250px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>待进行Bias计算的输入张量。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NC1HWC0</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>输入</td>
      <td>按属性广播后与x相加的偏置张量。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NC1HWC0</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>属性</td>
      <td>bias 逻辑形状的起始对齐轴，默认值为1。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>num_axes</td>
      <td>属性</td>
      <td>bias 覆盖的轴数，默认值为1；支持-1、0和正整数。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bias_from_blob</td>
      <td>属性</td>
      <td>是否按 blob bias 规则推导逻辑广播形状，默认值为true。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出张量，形状和数据类型跟随x。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NC1HWC0</td>
    </tr>
  </tbody></table>

## 约束说明

- 支持 ND 和 NC1HWC0 数据格式（4D输入时支持NC1HWC0），以及 FLOAT、FLOAT16、BFLOAT16 同数据类型输入输出；不支持混合数据类型。
- `bias` 经过属性推导后的每个维度必须为1，或与`x`的对应维度相同。
- `x` 支持 0~8 维，`bias` 的维度数不超过 `x` 的维度数。
- 支持动态 shape：`x`、`bias` 的维度取 -1 表示该维未知，取 -2 表示 rank 未知。shape 推理阶段 `-1`、`-2` 原样透传，输出 shape 与 `x` 相同；`bias` 与 `x` 在未知维度上不做逐维比对，具体取值在 tiling 阶段按实际 shape 校验。

### 异常校验

| 违反条件 | 校验阶段 | 错误表现 |
| :------- | :------- | :------- |
| 缺少必选输入 `x`、`bias` 或输出 `y` | Host shape / dtype 推理 | 返回 `GRAPH_FAILED`，记录空指针日志 |
| `x` 的数据类型不在 FLOAT、FLOAT16、BFLOAT16 之内 | Host dtype 推理；Host Tiling | 返回 `GRAPH_FAILED`，呈现 `EZ0019` 并记录 dtype 校验日志 |
| `x` 与 `bias` 的数据类型不一致 | Host dtype 推理；Host Tiling | 返回 `GRAPH_FAILED`，呈现 `EZ0021` 并记录 dtype 校验日志 |
| `x` 的维度数大于 8 | Host shape 推理；Host Tiling | 返回 `GRAPH_FAILED`，呈现 `EZ0011` 并记录维度校验日志 |
| `axis` 不在 `[-rank(x), rank(x)-1]` 内 | Host shape 推理；Host Tiling | 返回 `GRAPH_FAILED`，呈现 `EZ0024` 并记录属性校验日志 |
| `num_axes` 小于 -1 | Host shape 推理；Host Tiling | 返回 `GRAPH_FAILED`，呈现 `EZ0024` 并记录属性校验日志 |
| `axis + num_axes` 超过 `rank(x)` | Host shape 推理；Host Tiling | 返回 `GRAPH_FAILED`，呈现 `EZ0024` 并记录属性校验日志 |
| `bias` 的维度数与 `axis`、`num_axes`、`bias_from_blob` 的推导结果不一致 | Host shape 推理；Host Tiling | 返回 `GRAPH_FAILED`，呈现 `EZ0011` 并记录 shape 校验日志 |
| `bias` 按属性广播后存在既不为 1 也不等于 `x` 对应维度的维度 | Host shape 推理；Host Tiling | 返回 `GRAPH_FAILED`，呈现 `EZ0009` 并记录 shape 校验日志 |

> 说明：`x`、`bias` 含 -1（维度未知）或 -2（rank 未知）时，Host shape 推理不做上述 shape 与属性比对，相关校验在 Host Tiling 阶段按实际 shape 执行。错误码由图编译或运行框架对校验失败进行封装，不同集成通路可能只返回 `GRAPH_FAILED` 并保留具体日志。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| ---- | ---- | ---- |
| 图模式调用 | [test_geir_bias](./examples/test_geir_bias.cpp) | 通过[算子IR](./op_graph/bias_proto.h)构图方式调用Bias算子。 |
