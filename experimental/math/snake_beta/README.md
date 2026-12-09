# SnakeBeta

## 产品支持情况

| 产品 | 是否支持 |
| :-- | :--: |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |

## 功能说明

- 算子功能：SnakeBeta 是神经音频编解码器（BigVGAN、SoundStream、DAC 及基于 VAE 的音频 tokenizer）使用的逐通道周期激活。输入通道主序 `[B, C, T]` 序列及每通道参数 `alpha`、`inv_beta`，输出与输入同形状。相对 eager 框架里 multiply → sin → square → scale → add 的一串独立逐元素算子，本算子把整个表达式融进一个纯 Vector（AIV）kernel，中间量留在 UB，一次读 `x`、一次写 `y`。
- SnakeBeta 以 `alpha` 参数化频率、以 `inv_beta = 1/beta` 参数化幅度，因此学习参数存为 `inv_beta`。
- 计算公式：

  $$
  y[b, c, t] = x[b, c, t] + inv\_beta[c] \times \sin(alpha[c] \times x[b, c, t])^2
  $$

## 参数说明

<table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 120px">
  <col style="width: 120px">
  <col style="width: 380px">
  <col style="width: 240px">
  <col style="width: 120px">
  </colgroup>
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
      <td>x</td>
      <td>输入</td>
      <td>通道主序输入序列，shape 为 <code>[B, C, T]</code>，公式中的 x。</td>
      <td>FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>输入</td>
      <td>逐通道频率参数，shape 为 <code>[C]</code>，公式中的 alpha[c]。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>inv_beta</td>
      <td>输入</td>
      <td>逐通道幅度参数（1/beta），shape 为 <code>[C]</code>，公式中的 inv_beta[c]。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>激活输出，shape 为 <code>[B, C, T]</code>，公式中的 y；全部算术在 fp32 上完成后单次舍入得到。</td>
      <td>FLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- `x` 必须为 3 维 `[B, C, T]`；`alpha`、`inv_beta` 必须为 1 维且长度都等于 `C == x.dim1`，长度不符时在接口校验层返回 `ACLNN_ERR_PARAM_INVALID`（161002）拒绝。
- `y` 的 shape 必须与 `x` 相同；`x`、`y` 必须 FLOAT16，`alpha`、`inv_beta` 必须 FLOAT。
- `B`、`C`、`T` 均需大于 0；`T` 不要求是 16 的倍数，非 16 倍数的真实音频 `T`（如 308）由 kernel 内部 32B 对齐的逐通道 stride 处理。
- `T` 可任意大（含 `INT32_MAX`）：大 `T` 走通道内 chunking，此时不计算 `rowLenAlign`（该字段在大 T 分支不使用，填 16 作为占位），避免 `T + 16` 的 int32 溢出。
- `C` 上限取决于 `T`，因为 kernel 有两条拷贝通路、每元素 UB 占用不同：
  - **整行单缓冲**（`T` 能整行装进一个小 tile，且每核只有 1 个 tile）：每元素 `2 + 4 + 4 = 10` 字节，`C` 上限 **22392**；
  - **流水双缓冲**（大 `T` 通道内 chunking，或每核 ≥2 个 tile）：每元素 `2*2 + 2*2 + 4 + 4 = 16` 字节，`C` 上限 **22368**。
  - 两条通路都常驻 `alpha`/`inv_beta` 两份逐通道系数（`8*C` 字节）。Sin 临时空间按 `AscendC::GetSinMaxMinTmpSize` 的真实返回值分配（不是固定倍数），UB 预算为 `8*C + perElem*tileElems + SinTmp(tileElems) <= GetCoreMemSize(UB) - 16KB`（平台 UB 大小在 tiling 时查询，不硬编码；910B / 910_93 上为 `192KB - 16KB`），最小 tile 为 32 元素（Sin 的最小可用 chunk）。`C` 再大时无法容纳一个可用 tile，tiling 层返回 `ge::GRAPH_FAILED` 并在 plog 中给出 `C = ... leaves no usable tile` 诊断（远端表现为 `aclnnSnakeBetaGetWorkspaceSize` 返回 `561103`）。
- 通路选择由 tiling 按 `T` 与「每核 tile 数」确定性推导并写入 tiling 结构（`smallTPath`），kernel 不重复推导：每核仅 1 个 tile 时双缓冲没有可重叠对象，单缓冲更快；每核 ≥2 个 tile 时双缓冲让 MTE2/V/MTE3 重叠。实测 `1x128x308` 单缓冲 6.80us（双缓冲 7.18us），`1x512x4096` 双缓冲 28.60us（单缓冲 29.28us）。
- 全部算术在 fp32 上完成，出向只舍入一次到 FLOAT16。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :-- | :-- | :-- |
| aclnn 接口 | [test_aclnn_snake_beta.cpp](examples/test_aclnn_snake_beta.cpp) | 通过 [aclnnSnakeBeta](docs/aclnnSnakeBeta.md) 接口方式调用 SnakeBeta 算子。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :-- | :-- | :-- | :-- | :-- |
| boddyw | 个人开发者 | SnakeBeta | 2026/12/08 | 新增SnakeBeta算子 |
