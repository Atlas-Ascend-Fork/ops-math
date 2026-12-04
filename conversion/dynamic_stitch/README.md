# DynamicStitch

[English](./README_en.md) | 简体中文

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| Ascend 950PR&950DT系列产品 | √ |
| Atlas A3训练系列产品 | √ |
| Atlas A2系列产品 | √ |

Ascend 950PR/950DT支持AI Core执行。Atlas A2和Atlas A3训练系列产品的AI CPU执行路径见[算子IR](./op_graph/dynamic_stitch_proto.h)。

## 功能说明

- 算子功能：将每个输入张量的切片写入对应索引指定的输出行。
- 示例：当`indices = [[1], [0]]`、`x = [[[1, 2]], [[3, 4]]]`时，输出为`y = [[3, 4], [1, 2]]`。

## 参数说明

下表列出Ascend 950 AI Core实现支持的参数。

<table>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>indices</td>
      <td>动态输入</td>
      <td>由N个索引张量组成的列表，索引值为非负整数。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>动态输入</td>
      <td>由N个相同数据类型的数据张量组成的列表，与indices中的张量一一对应。</td>
      <td>INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64, BOOL, FLOAT16, BF16, FLOAT, DOUBLE, COMPLEX64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>按索引写入切片得到的张量。</td>
      <td>与x相同</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>N</td>
      <td>可选属性</td>
      <td>输入张量对数，默认值为1。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 对每对输入，`x[i].shape = indices[i].shape + suffix`，其中`+`表示形状拼接。所有输入对的后缀形状`suffix`必须相同。
- 输出形状为`[max(indices) + 1] + suffix`。所有索引张量均为空时，输出形状为`[0] + suffix`。未被索引选中的输出行取值未定义。
- [算子定义](./op_host/dynamic_stitch_def.cpp)中注册的AI Core平台支持1至64对输入。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| 图模式调用 | [test_geir_dynamic_stitch](./examples/test_geir_dynamic_stitch.cpp) | 通过[算子IR](./op_graph/dynamic_stitch_proto.h)注册动态输入并执行计算图。 |
