# TruncateDiv

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    √     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 接口功能：完成截断除法计算，结果向零取整。

- 计算公式：

  $$
  out_i = trunc(\frac{x1_i}{x2_i})
  $$

  其中`trunc`表示向零取整（截断取整）。

- 例外说明：无

## 参数说明

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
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
      <td>x1</td>
      <td>输入</td>
      <td>公式中的被除数。</td>
      <td>BFLOAT16、FLOAT16、FLOAT、INT32、UINT8、INT8、INT64、INT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>公式中的除数。</td>
      <td>BFLOAT16、FLOAT16、FLOAT、INT32、UINT8、INT8、INT64、INT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的out，截断除法结果。</td>
      <td>BFLOAT16、FLOAT16、FLOAT、INT32、UINT8、INT8、INT64、INT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入x1和x2需满足broadcast关系
- 当除数为0时，结果为未定义行为

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | [test_geir_truncate_div](./examples/test_geir_truncate_div.cpp)   | 通过[算子IR](./op_graph/truncate_div_proto.h)构图方式调用TruncateDiv算子。 |


## 运行Host标杆回归

安装NumPy、CPU版PyTorch和ml_dtypes后，在仓库根目录执行：

```bash
python3 math/truncate_div/tests/host/test_scalar_divisor.py
```

回归覆盖非空秩的张量与非零标量除数、12种已注册数据类型组合、非连续输入、八维与空张量，以及现有ST的标量广播shape。数值参考采用NumPy截断除法，整数边界使用精确预期值；现有数组零除处理仅作Host兼容性对照，不定义设备零除结果。这些测试在CPU上调用注册标杆，不能替代NPU上的ST或设备精度验证。
