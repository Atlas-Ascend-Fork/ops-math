# Asinh

> 反双曲正弦（Inverse Hyperbolic Sine）算子，对应PyTorch `torch.asinh` / `torch.asinh_`。
> 在线aclnn API文档：[docs/aclnnAsinh&aclnnInplaceAsinh.md](docs/aclnnAsinh&aclnnInplaceAsinh.md)

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>          |      √   |
| <term>Ascend 950PR&950DT系列产品</term>          |      √   |
| <term>Atlas A3系列产品</term>     |    √    |
| <term>Atlas A2系列产品</term> |    √    |
| <term>Atlas 200I/500 A2推理产品</term>             |    ×    |
| <term>Atlas推理系列产品</term>                       |     √    |
| <term>Atlas训练系列产品</term>                       |     √    |

## 功能说明

- 接口功能：对输入Tensor中的每个元素进行反双曲正弦操作后输出。

- 计算公式：

$$
y_{i}=ln(x_{i} + \sqrt{x_{i}^2 + 1})
$$

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 240px">
<col style="width: 200px">
<col style="width: 170px">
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
    <td>公式中的输入x，dtype与y一致，shape任意（0~8维），支持空Tensor，支持非连续Tensor。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>输出</td>
    <td>公式中的输出y，shape与x完全一致；非原地接口专有。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>selfRef</td>
    <td>输入/输出</td>
    <td>原地接口专有，既作输入又作输出的张量，计算结果原地写回。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

- <term>Ascend 950PR&950DT系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：支持BFLOAT16。
- <term>Atlas训练系列产品</term>、<term>Atlas推理系列产品</term>：不支持BFLOAT16。
- aclnn接口层额外支持的输入类型：INT8、INT16、INT32、INT64、UINT8、BOOL会转化为FLOAT32进行运算；DOUBLE、COMPLEX64、COMPLEX128通过AICPU路径计算。

## 约束说明

无

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn调用（非原地）</td>
    <td><a href="./examples/test_aclnn_asinh.cpp">examples/test_aclnn_asinh.cpp</a></td>
    <td rowspan="2">参考ops-math仓库根build.sh完成算子编译与算子包安装，再用examples验证（NPU真机）。</td>
  </tr>
  <tr>
    <td>图模式(GE IR)调用</td>
    <td><a href="./examples/test_geir_asinh.cpp">examples/test_geir_asinh.cpp</a></td>
  </tr>
</tbody></table>
