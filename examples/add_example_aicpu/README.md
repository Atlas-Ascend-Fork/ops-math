# AddExampleAicpu

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A3系列产品|√|
|Atlas A2系列产品|√|

## 功能说明

- 算子功能：完成加法计算。

- 计算公式：

$$
y = x1 + x2
$$

## 参数说明

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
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
      <td>待进行AddExampleAicpu计算的入参，公式中的x1。</td>
      <td>FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>待进行AddExampleAicpu计算的入参，公式中的x2。</td>
      <td>FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>待进行AddExampleAicpu计算的出参，公式中的y。</td>
      <td>FLOAT、INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

本示例通过[图模式样例](./examples/test_geir_add_example.cpp)调用 `AddExampleAicpu`。本目录未提供对应的 aclnn 接口。`aclnnAddExample` 调用的是 [AI Core 算子 AddExample](../add_example/README.md)，无法验证本目录的 AI CPU Kernel。

按[AI CPU 算子开发指南](../../docs/zh/develop/aicpu_develop_guide.md)使用 `--ops=add_example_aicpu` 编译、安装自定义算子包并配置环境变量后，在仓库根目录执行以下命令（以 Atlas A3、默认厂商名为例）。

```bash
bash build.sh --run_example add_example_aicpu graph cust --vendor_name=custom --soc=ascend910_93
```

两个 FLOAT 输入张量的元素均为 2。默认加法输出 `AddExampleAicpu result[0] = 4`。如果将 Kernel 改为减法，重新编译并安装后，首个输出值应为 0。
