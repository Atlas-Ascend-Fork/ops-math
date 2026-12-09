# aclnnSnakeBeta

## 产品支持情况

| 产品 | 是否支持 |
| :-- | :--: |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |

## 功能说明

- 接口功能：计算 SnakeBeta 逐通道周期激活，用于神经音频编解码器（BigVGAN、SoundStream、DAC 及基于 VAE 的音频 tokenizer）。输入通道主序 `[B, C, T]` 序列及每通道参数 `alpha`、`inv_beta`，输出与输入同形状；全部算术在 fp32 上完成，出向只舍入一次到 FLOAT16。
- 计算公式：

  $$
  y[b, c, t] = x[b, c, t] + inv\_beta[c] \times \sin(alpha[c] \times x[b, c, t])^2
  $$

## 函数原型

每个算子分为[两段式接口](https://gitcode.com/cann/ops-math/blob/master/docs/zh/context/two_phase_api.md)，必须先调用`aclnnSnakeBetaGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnSnakeBeta`接口执行计算。

```cpp
aclnnStatus aclnnSnakeBetaGetWorkspaceSize(
  const aclTensor  *x,
  const aclTensor  *alpha,
  const aclTensor  *invBeta,
  aclTensor        *y,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnSnakeBeta(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnSnakeBetaGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 100px">
  <col style="width: 280px">
  <col style="width: 380px">
  <col style="width: 230px">
  <col style="width: 90px">
  <col style="width: 130px">
  <col style="width: 110px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x（const aclTensor*）</td>
      <td>输入</td>
      <td>通道主序输入序列，对应公式中的x。</td>
      <td>
      <ul>
      <li>支持空Tensor，此时输出y也需为空Tensor。</li>
      <li>shape三个维度均需大于0。</li>
      </ul>
      </td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>[B, C, T]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>alpha（const aclTensor*）</td>
      <td>输入</td>
      <td>逐通道频率参数，对应公式中的alpha[c]。</td>
      <td>长度需等于x的第1维C。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[C]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>invBeta（const aclTensor*）</td>
      <td>输入</td>
      <td>逐通道幅度参数（1/beta），对应公式中的inv_beta[c]。</td>
      <td>长度需等于x的第1维C。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[C]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y（aclTensor*）</td>
      <td>输出</td>
      <td>激活输出，对应公式中的y。</td>
      <td>shape需与x完全相同。</td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>[B, C, T]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](https://gitcode.com/cann/ops-math/blob/master/docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码/状态码</th>
      <th>码值</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>ACLNN_ERR_PARAM_NULLPTR</td><td>161001</td><td>x、alpha、invBeta或y存在空指针。</td></tr>
    <tr><td>ACLNN_ERR_PARAM_INVALID</td><td>161002</td><td>x、y的数据类型不是FLOAT16，或alpha、invBeta的数据类型不是FLOAT；x的维度不是3维，或alpha、invBeta的维度不是1维；alpha、invBeta的长度与C不相等；y的shape与x不一致；x为空Tensor而y不为空Tensor。</td></tr>
    <tr><td>ACLNN_ERR_INNER_CREATE_EXECUTOR</td><td>561101</td><td>创建算子执行器失败。</td></tr>
    <tr><td>ACLNN_ERR_INNER_NULLPTR</td><td>561103</td><td>输入转连续或输出倒换（ViewCopy）等内部步骤返回空指针。</td></tr>
  </tbody>
  </table>

## aclnnSnakeBeta

- **参数说明**

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>workspace（void*）</td><td>输入</td><td>在Device侧申请的workspace内存地址。workspaceSize为0时可传空指针。</td></tr>
    <tr><td>workspaceSize（uint64_t）</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnSnakeBetaGetWorkspaceSize获取。</td></tr>
    <tr><td>executor（aclOpExecutor*）</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream（aclrtStream）</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](https://gitcode.com/cann/ops-math/blob/master/docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 仅支持 FLOAT16 的x、y与 FLOAT 的alpha、invBeta，且仅支持 ND 格式。
- x必须为3维`[B, C, T]`，alpha、invBeta必须为1维且长度都等于`C == x.dim1`；y的shape必须与x一致，不支持broadcast。
- B、C、T均需大于0；T不要求是16的倍数，非16倍数的真实音频T（如308）由kernel内部32B对齐的逐通道stride处理。
- C上限取决于T，因为kernel有两条拷贝通路、每元素UB占用不同：
  - 整行单缓冲（T能整行装进一个小tile，且每核只有1个tile）：每元素`2+4+4=10`字节，C上限**22392**；
  - 流水双缓冲（大T通道内chunking，或每核≥2个tile）：每元素`2*2+2*2+4+4=16`字节，C上限**22368**。
  - 两条通路都常驻alpha、invBeta两份逐通道系数（`8*C`字节）。Sin临时空间按`AscendC::GetSinMaxMinTmpSize`的真实返回值分配（不是固定倍数），UB预算为`8*C + perElem*tileElems + SinTmp(tileElems) <= GetCoreMemSize(UB) - 16KB`（平台UB大小在tiling时查询，不硬编码；910B / 910_93上为`192KB - 16KB`），最小tile为32元素。C再大时无法容纳可用tile，tiling返回失败（`aclnnSnakeBetaGetWorkspaceSize`返回561103，plog给出`C = ... leaves no usable tile`）。
  - 通路选择由tiling按T与「每核tile数」确定性推导并写入tiling结构（`smallTPath`）：每核仅1个tile时单缓冲更快，每核≥2个tile时双缓冲可让MTE2/V/MTE3重叠。
- `T` 可以任意大（含 `INT32_MAX`）：大 `T` 走通道内 chunking，此时不计算 `rowLenAlign`（该字段在大 T 分支不使用，填 16 作为占位），避免 `T + 16` 的 int32 溢出。
- 非有限输出按失败处理：example 的比对判定把 NaN/±Inf 一律判为 mismatch（否则 `err > tol` 对 NaN 恒为 false，会静默通过），golden 非有限同样判失败。
- 全部算术在fp32上完成，出向只舍入一次到FLOAT16。

## 调用示例

完整样例代码见 [test_aclnn_snake_beta.cpp](../examples/test_aclnn_snake_beta.cpp)。核心调用流程如下：

```cpp
#include "acl/acl.h"
#include "aclnnop/aclnn_snake_beta.h"

// x[B, C, T] fp16, alpha[C] fp32, invBeta[C] fp32, y[B, C, T] fp16
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnSnakeBetaGetWorkspaceSize(xTensor, alphaTensor, invBetaTensor, yTensor, &workspaceSize, &executor);

void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

aclnnSnakeBeta(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);
```
