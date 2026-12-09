# aclnnConv1dLongKDeterministic

## 产品支持情况

- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持
- 其余产品：不支持

## 功能说明

- 接口功能：stride-1、k-tap、对称零填充的 1D 卷积，归约长度 `K = taps * C_in` 通常很大，
  用 **逐位确定（bitwise-deterministic）** 的 fp32 归约计算。输出为原始 **fp32 累加器**，
  bias + fp16 舍入由调用方组合的 epilogue 完成，使其在 fp32 上叠加、仅舍入一次。

- 计算公式：

$$
acc[t, co] = \sum_{tap=0}^{k-1}\sum_{ci=0}^{C_{in}-1} x[t+tap-pad, ci]\cdot w[tap\cdot C_{in}+ci, co]
$$

## 函数原型

每个算子分为两段式接口，必须先调用 `aclnnConv1dLongKDeterministicGetWorkspaceSize` 获取 workspace 与执行器，
再调用 `aclnnConv1dLongKDeterministic` 执行计算。

```Cpp
aclnnStatus aclnnConv1dLongKDeterministicGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *weight,
  const aclTensor *bias,
  int64_t          pad,
  bool             biasPresent,
  aclTensor       *acc,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnConv1dLongKDeterministic(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  const aclrtStream  stream)
```

## aclnnConv1dLongKDeterministicGetWorkspaceSize

- **参数说明：**

| 参数名 | 输入/输出 | 描述 | 数据类型 |
|---|---|---|---|
| x | 输入 | 待卷积的输入，shape `[T, C_in]`，维度=2，ND | FLOAT16 |
| weight | 输入 | tap-major 权重，shape `[taps*C_in, C_out]`，维度=2，ND | FLOAT16 |
| bias | 输入 | epilogue 偏置，shape `[C_out]`，维度=1，ND（本 kernel 不消费，供组合 epilogue） | FLOAT |
| pad | 输入 | 对称零填充大小，须 `0 <= pad <= taps` | int64 |
| biasPresent | 输入 | 是否加 bias（组合 epilogue 使用） | bool |
| acc | 输出 | fp32 累加器，shape `[T, C_out]`，维度=2，ND | FLOAT |
| workspaceSize | 输出 | 返回需在 device 侧申请的 workspace 大小 | uint64_t |
| executor | 输出 | 返回 op 执行器 | aclOpExecutor** |

- **约束说明：**
  - `x`、`weight` 必须是 FLOAT16，`acc` 必须是 FLOAT。
  - `x`、`weight` 必须为 2 维；`bias` 必须为 1 维。
  - `weight` 行数必须是 `C_in` 的整数倍，`taps = wRows / C_in`。
  - `0 <= pad <= taps`，`bias` 长度必须等于 `C_out`。
  - `acc` 形状必须为 `[T, C_out]`。

## 确定性说明

`K = taps*C_in` 拆为 `taps` 个 tap GEMM，按严格递增 tap 顺序累加进同一 fp32 累加器；输出行按核分区，
每个 `(row, col)` 只有一个写者。故 fp32 累加顺序与 blockDim / tile / 核数无关，对任意 tiling 结果逐位相同。

## 累加器初始化（输出语义）

内核以原子加（`enAtomic=1`）把各 tap 的部分和累加进 fp32 累加器，因此**累加器必须在首次累加前为全零**。
`acc` 中的某些行在数学上可能完全没有 tap 命中（例如 `pad == taps` 时输出第 0 行的所有
`shift = tap - pad <= -1`），这些行不会被任何 tap 写入，其输出值等于初始化值。

清零由 **aclnn 接口层**保证：`aclnnConv1dLongKDeterministicGetWorkspaceSize` 在执行
`Conv1dLongKDeterministic` 之前，先通过 `l0op::Fill` 生成全零的 fp32 累加器张量并把它作为内核输出，
两者在同一 executor 队列中严格按入队顺序执行，因此内核执行原子加时 `acc` 必然已是全零。
调用方无需（也无法）通过 `acc` 传入初值——该参数仅用于接收结果，其原有内容会被完整覆盖。

> 若直接调用底层 `l0op::Conv1dLongKDeterministic`（绕过 aclnn 接口），调用方必须自行保证传入的
> acc 张量为全零，否则原子累加会叠加脏数据。

## 调用示例

```Cpp
// 见 examples/test_aclnn_conv1d_long_k_deterministic.cpp
```

## 使用说明

- 输出为 fp32 原始累加器，若需 fp16 输出：`out = (acc + bias.view(1, -1)).to(torch.float16)`（仅舍入一次）。
