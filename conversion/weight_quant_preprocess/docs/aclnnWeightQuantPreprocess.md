# aclnnWeightQuantPreprocess

<!-- codespell:ignore outWeight -->

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

完成伪量化Matmul（包括QuantBatchMatmulV4、GroupedMatmul-伪量化、WeightQuantBatchMatmulV2）的参数预处理，支持的数据流如下：

- MM_MX_A8W4数据流：QuantBatchMatmulV4算子的MX量化场景（x为FLOAT8_E4M3FN，weight为FLOAT4_E2M1紧凑4-bit），weight由ND转换为FRACTAL_NZ格式，weightScale由ND转换为FRACTAL_NZ_C0_2格式（ScaleNZ）。
- GMM_MX_A8W4数据流：GroupedMatmul算子的MX量化场景（x为FLOAT8_E4M3FN，weight为FLOAT4_E2M1紧凑4-bit），weight由ND转换为FRACTAL_NZ格式。
- MM_A16S4数据流：WeightQuantBatchMatmulV2算子的pertensor/perchannel/pergroup量化场景（x为FLOAT16/BFLOAT16，weight为INT4紧凑4-bit）；pertensor（转置/非转置）与perchannel/pergroup转置场景为ND直拷透传，perchannel/pergroup非转置场景由ND转换为FRACTAL_NZ格式。
- MM_A16F4数据流：WeightQuantBatchMatmulV2算子的pergroup量化场景（x为FLOAT16/BFLOAT16，weight为FLOAT4_E2M1紧凑4-bit）；仅支持非转置，weight由ND转换为FRACTAL_NZ格式。
- MM_A16MXF4数据流：WeightQuantBatchMatmulV2算子的MX量化场景（x为FLOAT16/BFLOAT16，weight为FLOAT4_E2M1紧凑4-bit）；转置场景为ND直拷透传，非转置场景由ND转换为FRACTAL_NZ格式。
- MM_A16INT8数据流：WeightQuantBatchMatmulV2算子的pertensor/perchannel/pergroup量化场景（x为FLOAT16/BFLOAT16，weight为INT8）；pertensor/perchannel/pergroup的转置与非转置场景均为ND直拷透传。
- MM_A16FP8HIF8数据流：WeightQuantBatchMatmulV2算子的perchannel量化场景（x为FLOAT16/BFLOAT16，weight为FLOAT8_E4M3FN或HIFLOAT8）；perchannel的转置与非转置场景均为ND直拷透传。
- MM_A8F4_TCG数据流：QuantBatchMatmulV4算子的T-CG伪量化场景（x为FLOAT8_E4M3FN，weight为FLOAT4_E2M1紧凑4-bit），仅支持pergroup量化；转置场景为ND直拷透传，非转置场景由ND转换为FRACTAL_NZ格式。

转换过程中在需要时对weightScale、weightOffsetOptional、biasOptional进行同步处理。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)：

1. 调用`aclnnWeightQuantPreprocessGetWorkspaceSize`获取workspace大小及执行器。
2. 调用`aclnnWeightQuantPreprocess`执行计算。

**注意**：用户需自行构造输出张量，参考约束说明中的shape计算公式。

```cpp
aclnnStatus aclnnWeightQuantPreprocessGetWorkspaceSize(
    const aclTensor  *weight,
    const aclTensor  *weightScale,
    const aclTensor  *weightOffsetOptional,
    const aclTensor  *biasOptional,
    const aclDataType xDtype,
    const aclDataType xScaleDtype,
    const int64_t     kGroupSize,
    aclTensor        *outWeight,
    aclTensor        *outWeightScale,
    aclTensor        *outWeightOffsetOptional,
    aclTensor        *outBiasOptional,
    uint64_t         *workspaceSize,
    aclOpExecutor   **executor)

aclnnStatus aclnnWeightQuantPreprocess(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnWeightQuantPreprocessGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1195px"><colgroup>
  <col style="width: 220px">
  <col style="width: 90px">
  <col style="width: 160px">
  <col style="width: 270px">
  <col style="width: 180px">
  <col style="width: 95px">
  <col style="width: 120px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度（shape）</th>
      <th>非连续Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>weight(aclTensor *)</td>
      <td>输入</td>
      <td>Matmul的权重矩阵</td>
      <td>不支持空Tensor</td>
      <td>float4_e2m1/INT4/INT8/float8_e4m3fn/hifloat8</td>
      <td>ND</td>
      <td>2-3</td>
      <td>仅转置场景支持</td>
    </tr>
    <tr>
      <td>weightScale(aclTensor *)</td>
      <td>输入</td>
      <td>权重的反量化scale参数</td>
      <td>不支持空Tensor</td>
      <td>float8_e8m0/FLOAT16/BFLOAT16</td>
      <td>ND/NCL/NCHW</td>
      <td>1-4</td>
      <td>仅转置场景支持</td>
    </tr>
    <tr>
      <td>weightOffsetOptional(aclTensor *)</td>
      <td>可选输入</td>
      <td>权重的反量化offset参数</td>
      <td>MM_A16S4/MM_A16INT8数据流支持透传（要求与weightScale同viewShape、同数据类型）；MM_A8F4_TCG数据流支持透传（offset语义约束由下游QuantBatchMatmulV4校验，下游T-CG场景当前不支持非空offset，建议传nullptr）；其余数据流不支持，必须为nullptr</td>
      <td>FLOAT16/BFLOAT16</td>
      <td>ND</td>
      <td>1-2</td>
      <td>仅转置场景支持</td>
    </tr>
    <tr>
      <td>biasOptional(aclTensor *)</td>
      <td>可选输入</td>
      <td>Matmul的偏置矩阵</td>
      <td>不支持空Tensor，必须contiguous</td>
      <td>FLOAT16/BFLOAT16</td>
      <td>ND</td>
      <td>1-2</td>
      <td>不支持</td>
    </tr>
    <tr>
      <td>xDtype(aclDataType)</td>
      <td>输入</td>
      <td>Matmul的激活矩阵的数据类型</td>
      <td>-</td>
      <td>aclDataType</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>xScaleDtype(aclDataType)</td>
      <td>输入</td>
      <td>激活的量化scale参数的数据类型</td>
      <td>-</td>
      <td>aclDataType</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>kGroupSize(int64_t)</td>
      <td>输入</td>
      <td>权重在pergroup量化时K维度的group的大小</td>
      <td>-</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outWeight(aclTensor *)</td>
      <td>输出</td>
      <td>预处理后的weight</td>
      <td>-</td>
      <td>INT8/INT4/float8_e4m3fn/hifloat8/float4_e2m1</td>
      <td>ND/NZ</td>
      <td>2-5</td>
      <td>仅转置场景支持</td>
    </tr>
    <tr>
      <td>outWeightScale(aclTensor *)</td>
      <td>输出</td>
      <td>预处理后的weightScale</td>
      <td>-</td>
      <td>FLOAT16/BFLOAT16/FLOAT8_E8M0</td>
      <td>ND/NCL/NCHW、FRACTAL_NZ_C0_2</td>
      <td>1-4</td>
      <td>仅转置场景支持</td>
    </tr>
    <tr>
      <td>outWeightOffsetOptional(aclTensor *)</td>
      <td>输出</td>
      <td>预处理后的weightOffset</td>
      <td>weightOffsetOptional非空时不可为nullptr，且要求与weightOffsetOptional同viewShape、同storageShape、同数据类型；其余场景必须为nullptr</td>
      <td>FLOAT16/BFLOAT16</td>
      <td>ND</td>
      <td>1-2</td>
      <td>仅转置场景支持</td>
    </tr>
    <tr>
      <td>outBiasOptional(aclTensor *)</td>
      <td>输出</td>
      <td>预处理后的bias</td>
      <td>必须contiguous</td>
      <td>FLOAT16/BFLOAT16</td>
      <td>ND</td>
      <td>1-2</td>
      <td>不支持</td>
    </tr>
    <tr>
      <td>workspaceSize(uint64_t *)</td>
      <td>输出</td>
      <td>计算所需的workspace大小</td>
      <td>-</td>
      <td>UINT64*</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor(aclOpExecutor **)</td>
      <td>输出</td>
      <td>包含算子计算流程的执行器</td>
      <td>-</td>
      <td>aclOpExecutor**</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：
  <table style="table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 291px">
  <col style="width: 135px">
  <col style="width: 724px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>weight、weightScale、outWeight或outWeightScale是空指针；或biasOptional非空但outBiasOptional是空指针。</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>输入的数据类型组合不支持，无法匹配当前支持的任何数据流（MM_MX_A8W4/GMM_MX_A8W4/MM_A16S4/MM_A16F4/MM_A16MXF4/MM_A16INT8/MM_A16FP8HIF8/MM_A8F4_TCG）。</td>
    </tr>
    <tr>
      <td>weight、weightScale、outWeight或outWeightScale是空tensor；或biasOptional/outBiasOptional在提供时为空tensor。</td>
    </tr>
    <tr>
      <td>weight、weightScale、biasOptional、outWeight、outWeightScale或outBiasOptional的数据类型和数据格式不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>weight、weightScale、biasOptional、outWeight、outWeightScale或outBiasOptional的shape或storage shape不满足校验条件。</td>
    </tr>
    <tr>
      <td>weight或weightScale的stride不满足转置要求，或biasOptional/outBiasOptional在提供时不连续。</td>
    </tr>
    <tr>
      <td>weightOffsetOptional或outWeightOffsetOptional非空（MM_MX_A8W4/GMM_MX_A8W4/MM_A16F4/MM_A16MXF4数据流；MM_A16FP8HIF8数据流offset不透传，weightOffsetOptional与outWeightOffsetOptional须同时为空或同时非空，否则报错），或kGroupSize不等于32（MM_MX_A8W4/GMM_MX_A8W4/MM_A16MXF4数据流）；MM_A16S4/MM_A16F4/MM_A16INT8/MM_A16FP8HIF8数据流kGroupSize与weightScale量化粒度的匹配约束不在本算子拦截，由下游WeightQuantBatchMatmulV2校验；MM_A8F4_TCG数据流kGroupSize取值（须为32）及与weightScale量化粒度的匹配约束由下游QuantBatchMatmulV4校验，本算子不拦截。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>产品型号不支持。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_CREATE_EXECUTOR</td>
      <td>561101</td>
      <td>内部错误，执行器创建失败。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>workspaceSize或executor是空指针，或API内部构图接口返回空指针。</td>
    </tr>
  </tbody>
  </table>

## aclnnWeightQuantPreprocess

- **参数说明**

  | 参数名        | 输入/输出 | 描述                                                         |
  | ------------- | --------- | ------------------------------------------------------------ |
  | workspace     | 输入      | 在Device侧申请的workspace内存地址。                          |
  | workspaceSize | 输入      | 在Device侧申请的workspace大小，由第一段接口aclnnWeightQuantPreprocessGetWorkspaceSize获取。 |
  | executor      | 输入      | op执行器，包含了算子计算流程。                               |
  | stream        | 输入      | 指定执行任务的Stream。                                       |

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性说明：aclnnWeightQuantPreprocess默认确定性实现。

<details>
<summary><strong>MM_MX_A8W4数据流</strong>（MM表示Matmul；MX_A8W4表示x的数据类型为FLOAT8_E4M3FN，weight的数据类型为FLOAT4_E2M1，MX量化模式）</summary>

- **weight**
  - 数据类型：FLOAT4_E2M1
  - 格式：ND
  - K % kGroupSize == 0
  - view shape：2-D `{K, N}`
  - storage shape：`{N, K}`（transposed）
  - stride：`[1, K]`（最后两维transposed）
  - 不支持空Tensor

- **weightScale**
  - 数据类型：FLOAT8_E8M0
  - 格式：ND/NCL
  - view shape：3-D `{ceildiv(K, 64), N, 2}`
  - storage shape：`{N, ceildiv(K, 64), 2}`（transposed）
  - stride：`[2, 2*ceildiv(K,64), 1]`（维度0和1交换）
  - 不支持空Tensor

- **weightOffsetOptional**
  - 当前不支持，必须为nullptr
  - outWeightOffsetOptional也必须为nullptr

- **biasOptional**
  - 数据类型：FLOAT16/BFLOAT16
  - 格式：ND
  - 必须为contiguous
  - 不支持空Tensor（若提供）

- **kGroupSize**
  - 必须等于32

- **xDtype**
  - FLOAT8_E4M3FN

- **xScaleDtype**
  - FLOAT8_E8M0

- **outWeight**
  - 数据类型：与weight相同
  - 格式：FRACTAL_NZ_C0_32
  - view shape：与weight view shape相同 `{K, N}`
  - storage shape：4-D `{ceildiv(K, 32), ceildiv(N, 16), 16, 32}`

- **outWeightScale**
  - 数据类型：与weightScale相同
  - 格式：FRACTAL_NZ_C0_2
  - view shape：与weightScale view shape相同 `{ceildiv(K, 64), N, 2}`，且必须为contiguous
  - storage shape：4-D `{ceildiv(N, 16), ceildiv(K, 64), 16, 2}`

- **outBiasOptional**
  - 数据类型：与biasOptional相同
  - 格式：ND
  - 必须为contiguous
  - view shape：与biasOptional相同
  - storage shape：与biasOptional相同

</details>

<details>
<summary><strong>GMM_MX_A8W4数据流</strong>（GMM表示GroupedMatmul；MX_A8W4表示x的数据类型为FLOAT8_E4M3FN，weight的数据类型为FLOAT4_E2M1，MX量化模式）</summary>

- **weight**
  - 数据类型：FLOAT4_E2M1
  - 格式：ND
  - K % kGroupSize == 0
  - view shape：3-D `{G, K, N}`
  - storage shape：`{G, N, K}`（transposed，最后两维交换）
  - stride：`[K*N, 1, K]`（维度1和2 transposed）
  - 不支持空Tensor

- **weightScale**
  - 数据类型：FLOAT8_E8M0
  - 格式：ND/NCL/NCHW
  - view shape：4-D `{G, ceildiv(K, 64), N, 2}`
  - storage shape：`{G, N, ceildiv(K, 64), 2}`（transposed，维度2和3交换）
  - stride：`[2*ceildiv(K,64)*N, 2, 2*ceildiv(K,64), 1]`（维度2和3交换）
  - 不支持空Tensor

- **weightOffsetOptional**
  - 当前不支持，必须为nullptr
  - outWeightOffsetOptional也必须为nullptr

- **biasOptional**
  - 数据类型：FLOAT16/BFLOAT16
  - 格式：ND
  - 必须为contiguous
  - 不支持空Tensor（若提供）

- **kGroupSize**
  - 必须等于32

- **xDtype**
  - FLOAT8_E4M3FN

- **xScaleDtype**
  - FLOAT8_E8M0

- **outWeight**
  - 数据类型：与weight相同
  - 格式：FRACTAL_NZ_C0_32
  - view shape：与weight view shape相同 `{G, K, N}`
  - storage shape：5-D `{G, ceildiv(K, 32), ceildiv(N, 16), 16, 32}`

- **outWeightScale**
  - 数据类型：与weightScale相同
  - 格式：ND
  - view shape：与weightScale view shape相同
  - storage shape：与weightScale storage shape相同

- **outBiasOptional**
  - 数据类型：与biasOptional相同
  - 格式：ND
  - 必须为contiguous
  - view shape：与biasOptional相同
  - storage shape：与biasOptional相同

</details>

<details>
<summary><strong>MM_A16S4数据流</strong>（MM表示Matmul；A16S4表示x的数据类型为FLOAT16/BFLOAT16，weight的数据类型为INT4（紧凑4-bit，每字节打包2个值），支持pertensor/perchannel/pergroup量化模式）</summary>

- **weight**
  - 数据类型：INT4
  - 格式：ND
  - view shape：2-D `{K, N}`（K为reduction维，N为输出维）
  - 支持连续或末两维严格转置（stride `[1, K]`）
  - 紧凑4-bit打包维（连续维）必须为偶数：非转置时N为偶数，转置时K为偶数
  - 不支持空Tensor

- **weightScale**
  - 数据类型：FLOAT16/BFLOAT16
  - 格式：ND
  - view shape按量化粒度区分：
    - pertensor：单元素，`{1}`或`{1, 1}`
    - perchannel：`{N}`或`{1, N}`
    - pergroup：2-D `{ceildiv(K, kGroupSize), N}`，且分组数大于1；weight转置输入时，weightScale需与weight布局一致（同为转置视图）
  - 不支持空Tensor

- **weightOffsetOptional**
  - 可选；若提供，数据类型与view shape必须与weightScale相同，格式为ND，不支持空Tensor
  - outWeightOffsetOptional同步要求：与weightOffsetOptional同view shape、同storage shape、同数据类型

- **biasOptional**
  - 格式：ND
  - view shape：`{N}`或`{1, N}`
  - 必须为contiguous
  - 不支持空Tensor（若提供）

- **kGroupSize**
  - pertensor/perchannel：必须等于0
  - pergroup：必须大于0，且weightScale第0维等于ceildiv(K, kGroupSize)

- **xDtype**
  - FLOAT16/BFLOAT16

- **xScaleDtype**
  - 必须为ACL_DT_UNDEFINED

- **outWeight**
  - 数据类型：与weight相同
  - 格式：pertensor（转置/非转置）与perchannel/pergroup转置场景为ND直拷（物理透传）；perchannel/pergroup非转置场景为FRACTAL_NZ_C0_16（ND→NZ分形转换）
  - view shape：与weight view shape相同 `{K, N}`
  - storage shape：FRACTAL_NZ_C0_16时为4-D `{ceildiv(N, 16), ceildiv(K, 16), 16, 16}`（N块在前，区别于A8W4 NZ_C0_32的K块在前）；ND直拷场景与输入weight保持相同的view shape/strides（属纯透传）

- **outWeightScale**
  - 数据类型：与weightScale相同
  - 格式：ND
  - view shape：与weightScale view shape相同
  - storage shape：与weightScale storage shape相同

- **outBiasOptional**
  - 数据类型：与biasOptional相同
  - 格式：ND
  - 必须为contiguous
  - view shape：与biasOptional相同
  - storage shape：与biasOptional相同

</details>

<details>
<summary><strong>MM_A16INT8数据流</strong>（MM表示Matmul；A16INT8表示x的数据类型为FLOAT16/BFLOAT16，weight的数据类型为INT8，支持pertensor/perchannel/pergroup量化模式）</summary>

- **weight**
  - 数据类型：INT8
  - 格式：ND
  - view shape：2-D `{K, N}`（K为reduction维，N为输出维）
  - 支持连续或末两维严格转置（stride `[1, K]`）
  - 不支持空Tensor

- **weightScale**
  - 数据类型：FLOAT16/BFLOAT16
  - 格式：ND
  - view shape按量化粒度区分：
    - pertensor：单元素，`{1}`或`{1, 1}`
    - perchannel：`{N}`或`{1, N}`
    - pergroup：2-D `{ceildiv(K, kGroupSize), N}`，且分组数大于1；weight转置输入时，weightScale需与weight布局一致（同为转置视图）
  - 不支持空Tensor

- **weightOffsetOptional**
  - 可选；若提供，数据类型与view shape必须与weightScale相同，格式为ND，不支持空Tensor
  - outWeightOffsetOptional同步要求：与weightOffsetOptional同view shape、同storage shape、同数据类型

- **biasOptional**
  - 格式：ND
  - view shape：`{N}`或`{1, N}`
  - 必须为contiguous
  - 不支持空Tensor

- **kGroupSize**
  - pertensor/perchannel：必须等于0
  - pergroup：必须大于0，且weightScale第0维等于ceildiv(K, kGroupSize)

- **xDtype**
  - FLOAT16/BFLOAT16

- **xScaleDtype**
  - 必须为ACL_DT_UNDEFINED

- **outWeight**
  - 数据类型：与weight相同
  - 格式：pertensor/perchannel/pergroup（转置/非转置）所有场景均为ND直拷（物理透传）
  - view shape：与weight view shape相同 `{K, N}`
  - storage shape：与输入weight保持相同的view shape/strides（属纯透传）

- **outWeightScale**
  - 数据类型：与weightScale相同
  - 格式：ND
  - view shape：与weightScale view shape相同
  - storage shape：与weightScale storage shape相同

- **outBiasOptional**
  - 数据类型：与biasOptional相同
  - 格式：ND
  - 必须为contiguous
  - view shape：与biasOptional相同
  - storage shape：与biasOptional相同

</details>

<details>
<summary><strong>MM_A16FP8HIF8数据流</strong>（MM表示Matmul；A16FP8HIF8表示x的数据类型为FLOAT16/BFLOAT16，weight的数据类型为FLOAT8_E4M3FN或HIFLOAT8，仅支持perchannel量化模式）</summary>

- **weight**
  - 数据类型：FLOAT8_E4M3FN/HIFLOAT8
  - 格式：ND
  - view shape：2-D `{K, N}`（K为reduction维，N为输出维）
  - 支持连续或末两维严格转置（stride `[1, K]`）
  - 不支持空Tensor

- **weightScale**
  - 数据类型：FLOAT16/BFLOAT16
  - 格式：ND
  - view shape：perchannel：`{N}`或`{1, N}`
  - 不支持空Tensor

- **weightOffsetOptional**
  - 当前不支持，必须为nullptr
  - outWeightOffsetOptional也必须为nullptr

- **biasOptional**
  - 格式：ND
  - view shape：`{N}`或`{1, N}`
  - 必须为contiguous
  - 不支持空Tensor（若提供）

- **kGroupSize**
  - 必须等于0

- **xDtype**
  - FLOAT16/BFLOAT16

- **xScaleDtype**
  - 必须为ACL_DT_UNDEFINED

- **outWeight**
  - 数据类型：与weight相同
  - 格式：ND
  - view shape：与weight view shape相同 `{K, N}`
  - storage shape：与输入weight保持相同的view shape/strides（属纯透传）

- **outWeightScale**
  - 数据类型：与weightScale相同
  - 格式：ND
  - view shape：与weightScale view shape相同
  - storage shape：与weightScale storage shape相同

- **outBiasOptional**
  - 数据类型：与biasOptional相同
  - 格式：ND
  - 必须为contiguous
  - view shape：与biasOptional相同
  - storage shape：与biasOptional相同

</details>

<details>
<summary><strong>MM_A8F4_TCG数据流</strong>（MM表示Matmul；A8F4_TCG表示x的数据类型为FLOAT8_E4M3FN，weight的数据类型为FLOAT4_E2M1（紧凑4-bit，每字节打包2个值），T-CG伪量化模式，仅支持pergroup量化）</summary>

- **weight**
  - 数据类型：FLOAT4_E2M1
  - 格式：ND
  - view shape：2-D `{K, N}`（K为reduction维，N为输出维）
  - 转置场景：stride `[1, K]`（末两维严格转置），ND直拷透传；非转置场景：连续（stride `[N, 1]`），ND→NZ分形转换
  - 紧凑4-bit打包维必须为偶数：非转置时N为偶数（本算子拦截）；转置时K为偶数（由下游QuantBatchMatmulV4校验）
  - 不支持空Tensor

- **weightScale**
  - 数据类型：FLOAT16/BFLOAT16
  - 格式：ND
  - view shape：pergroup 2-D `{ceildiv(K, kGroupSize), N}`，且分组数大于1；weight转置输入时，weightScale需与weight布局一致（同为转置视图）
  - 不支持空Tensor

- **weightOffsetOptional**
  - 支持透传；outWeightOffsetOptional须与weightOffsetOptional同时为空或同时非空，非空时同view shape、同storage shape、同数据类型
  - offset的语义约束由下游QuantBatchMatmulV4校验（下游T-CG场景当前不支持非空offset，建议传nullptr）

- **biasOptional**
  - 格式：ND
  - view shape：`{N}`或`{1, N}`
  - 必须为contiguous
  - 不支持空Tensor（若提供）

- **kGroupSize**
  - 必须等于32（取值及与weightScale量化粒度的匹配约束由下游QuantBatchMatmulV4校验，本算子不拦截）

- **xDtype**
  - FLOAT8_E4M3FN

- **xScaleDtype**
  - 必须为ACL_DT_UNDEFINED

- **outWeight**
  - 数据类型：与weight相同
  - 格式：转置场景为ND（直拷透传，与输入weight保持相同的view shape/strides）；非转置场景为FRACTAL_NZ_C0_32（ND→NZ分形转换）
  - view shape：与weight view shape相同 `{K, N}`
  - storage shape：非转置场景为4-D `{ceildiv(N, 32), ceildiv(K, 16), 16, 32}`（N块在前，区别于MM_MX_A8W4转置NZ的K块在前）

- **outWeightScale**
  - 数据类型：与weightScale相同
  - 格式：ND
  - view shape：与weightScale view shape相同
  - storage shape：与weightScale storage shape相同

- **outBiasOptional**
  - 数据类型：与biasOptional相同
  - 格式：ND
  - 必须为contiguous
  - view shape：与biasOptional相同
  - storage shape：与biasOptional相同

</details>

<details>
<summary><strong>MM_A16F4数据流</strong>（MM表示Matmul；A16F4表示x的数据类型为FLOAT16/BFLOAT16，weight的数据类型为FLOAT4_E2M1（紧凑4-bit，每字节打包2个值），仅支持pergroup量化模式）</summary>

- **weight**
  - 数据类型：FLOAT4_E2M1
  - 格式：ND
  - view shape：2-D `{K, N}`（K为reduction维，N为输出维）
  - 仅支持连续（非转置，stride `[N, 1]`）；转置weight一律返回ACLNN_ERR_PARAM_INVALID
  - 紧凑4-bit打包维（连续维）必须为偶数：非转置时N为偶数
  - 不支持空Tensor

- **weightScale**
  - 数据类型：FLOAT16/BFLOAT16
  - 格式：ND
  - view shape：pergroup 2-D `{ceildiv(K, kGroupSize), N}`，且分组数大于1
  - 不支持空Tensor

- **weightOffsetOptional**
  - 当前不支持，必须为nullptr
  - outWeightOffsetOptional也必须为nullptr

- **biasOptional**
  - 格式：ND
  - view shape：`{N}`或`{1, N}`
  - 必须为contiguous
  - 不支持空Tensor（若提供）

- **kGroupSize**
  - 必须大于0，且weightScale第0维等于ceildiv(K, kGroupSize)

- **xDtype**
  - FLOAT16/BFLOAT16

- **xScaleDtype**
  - 必须为ACL_DT_UNDEFINED

- **outWeight**
  - 数据类型：与weight相同
  - 格式：FRACTAL_NZ_C0_16（ND→NZ分形转换）
  - view shape：与weight view shape相同 `{K, N}`
  - storage shape：4-D `{ceildiv(N, 16), ceildiv(K, 16), 16, 16}`（N块在前，区别于A8W4 NZ_C0_32的K块在前）

- **outWeightScale**
  - 数据类型：与weightScale相同
  - 格式：ND
  - view shape：与weightScale view shape相同
  - storage shape：与weightScale storage shape相同

- **outBiasOptional**
  - 数据类型：与biasOptional相同
  - 格式：ND
  - 必须为contiguous
  - view shape：与biasOptional相同
  - storage shape：与biasOptional相同

</details>

<details>
<summary><strong>MM_A16MXF4数据流</strong>（MM表示Matmul；A16MXF4表示x的数据类型为FLOAT16/BFLOAT16，weight的数据类型为FLOAT4_E2M1（紧凑4-bit，每字节打包2个值），MX（Microscaling）量化模式）</summary>

- **weight**
  - 数据类型：FLOAT4_E2M1
  - 格式：ND
  - view shape：2-D `{K, N}`（K为reduction维，N为输出维）
  - 支持连续或末两维严格转置（stride `[1, K]`）
  - 紧凑4-bit打包维（连续维）必须为偶数：非转置时N为偶数，转置时K为偶数
  - 不支持空Tensor

- **weightScale**
  - 数据类型：FLOAT8_E8M0
  - 格式：ND
  - view shape：2-D `{ceildiv(K, 32), N}`；weight转置输入时，weightScale需与weight布局一致（同为转置视图，stride `[1, ceildiv(K, 32)]`）
  - 不支持空Tensor

- **weightOffsetOptional**
  - 当前不支持，必须为nullptr
  - outWeightOffsetOptional也必须为nullptr

- **biasOptional**
  - 格式：ND
  - view shape：`{N}`或`{1, N}`
  - 必须为contiguous
  - 不支持空Tensor（若提供）

- **kGroupSize**
  - 必须等于32

- **xDtype**
  - FLOAT16/BFLOAT16

- **xScaleDtype**
  - 必须为ACL_DT_UNDEFINED

- **outWeight**
  - 数据类型：与weight相同
  - 格式：非转置场景为FRACTAL_NZ_C0_16（ND→NZ分形转换）；转置场景为ND直拷（物理透传）
  - view shape：与weight view shape相同 `{K, N}`
  - storage shape：FRACTAL_NZ_C0_16时为4-D `{ceildiv(N, 16), ceildiv(K, 16), 16, 16}`（N块在前，区别于A8W4 NZ_C0_32的K块在前）；ND直拷场景与输入weight保持相同的view shape/strides（属纯透传）

- **outWeightScale**
  - 数据类型：与weightScale相同
  - 格式：ND
  - view shape：与weightScale view shape相同
  - storage shape：与weightScale storage shape相同

- **outBiasOptional**
  - 数据类型：与biasOptional相同
  - 格式：ND
  - 必须为contiguous
  - view shape：与biasOptional相同
  - storage shape：与biasOptional相同

</details>

- 除上述数据流外的数据类型与shape组合为预留接口，当前调用将返回ACLNN_ERR_PARAM_INVALID

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

**注意**：用户需自行计算并构造输出张量shape，参考约束说明中的公式。以下示例为MM_MX_A8W4数据流：

- outWeight viewShape：与weight viewShape相同
- outWeight storageShape：`{CeilDiv(K, 32), CeilDiv(N, 16), 16, 32}`
- outWeight format：`ACL_FORMAT_FRACTAL_NZ_C0_32`
- outWeightScale viewShape：与weightScale viewShape相同，且必须为contiguous
- outWeightScale storageShape：`{CeilDiv(N, 16), CeilDiv(K, 64), 16, 2}`
- outWeightScale format：`ACL_FORMAT_FRACTAL_NZ_C0_2`

```cpp
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_weight_quant_preprocess.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto d : shape)
        size *= d;
    return size;
}

class AclRuntimeGuard {
public:
    explicit AclRuntimeGuard(int32_t deviceId) : deviceId_(deviceId) {}

    ~AclRuntimeGuard()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
            deviceSet_ = false;
        }
        if (aclInited_) {
            aclFinalize();
            aclInited_ = false;
        }
    }

    int Init(aclrtStream* stream)
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        stream_ = *stream;
        return ACL_SUCCESS;
    }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    AclRuntimeGuard aclGuard(deviceId);
    auto ret = aclGuard.Init(&stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Init failed" << std::endl; return ret);

    // weight: FLOAT4_E2M1, transposed (MM_MX_A8W4)
    int64_t k = 64;
    int64_t n = 128;
    int64_t C0 = 32; // FLOAT4_E2M1 对应 C0=32

    std::vector<int64_t> weightViewShape = {k, n};
    std::vector<int64_t> weightStorageShape = {n, k};
    std::vector<int64_t> weightStrides = {1, k};
    int64_t weightStorageSize = GetShapeSize(weightStorageShape);
    int64_t weightBytes = weightStorageSize / 2; // FP4: 4 bits = 0.5 bytes per element

    std::vector<int8_t> weightHostData(weightBytes, 0);
    void* weightDeviceAddr = nullptr;
    ret = aclrtMalloc(&weightDeviceAddr, weightBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc weight failed" << std::endl; return ret);
    std::unique_ptr<void, aclError (*)(void*)> weightDeviceAddrPtr(weightDeviceAddr, aclrtFree);
    ret = aclrtMemcpy(weightDeviceAddr, weightBytes, weightHostData.data(), weightBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Memcpy weight failed" << std::endl; return ret);
    aclTensor* weight = aclCreateTensor(weightViewShape.data(), weightViewShape.size(), ACL_FLOAT4_E2M1,
                                        weightStrides.data(), 0, ACL_FORMAT_ND, weightStorageShape.data(),
                                        weightStorageShape.size(), weightDeviceAddr);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> weightPtr(weight, aclDestroyTensor);
    CHECK_RET(weight != nullptr, std::cout << "Create weight tensor failed" << std::endl; return ACL_ERROR_FAILURE);

    // weightScale: FLOAT8_E8M0, 3-D transposed (MM_MX_A8W4)
    // viewShape: {ceildiv(K,64), N, 2} = {1, 128, 2}
    // storageShape: {N, ceildiv(K,64), 2} = {128, 1, 2}
    // transposed stride: {2, 2, 1} (dim0 <-> dim1)
    std::vector<int64_t> scaleViewShape = {k / 64, n, 2};
    std::vector<int64_t> scaleStorageShape = {n, k / 64, 2};
    std::vector<int64_t> scaleStrides = {2, 2, 1};
    int64_t scaleStorageSize = GetShapeSize(scaleStorageShape);
    int64_t scaleBytes = scaleStorageSize; // FP8: 1 byte per element

    std::vector<int8_t> scaleHostData(scaleBytes, 0);
    void* scaleDeviceAddr = nullptr;
    ret = aclrtMalloc(&scaleDeviceAddr, scaleBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc weightScale failed" << std::endl; return ret);
    std::unique_ptr<void, aclError (*)(void*)> scaleDeviceAddrPtr(scaleDeviceAddr, aclrtFree);
    ret = aclrtMemcpy(scaleDeviceAddr, scaleBytes, scaleHostData.data(), scaleBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Memcpy weightScale failed" << std::endl; return ret);
    aclTensor* weightScale = aclCreateTensor(scaleViewShape.data(), scaleViewShape.size(), ACL_FLOAT8_E8M0,
                                             scaleStrides.data(), 0, ACL_FORMAT_ND, scaleStorageShape.data(),
                                             scaleStorageShape.size(), scaleDeviceAddr);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> weightScalePtr(weightScale, aclDestroyTensor);
    CHECK_RET(weightScale != nullptr, std::cout << "Create weightScale tensor failed" << std::endl;
              return ACL_ERROR_FAILURE);

    // 用户自行构造 outWeight (FRACTAL_NZ_C0_32)
    // viewShape 与 weight viewShape 相同，storageShape 按公式计算
    std::vector<int64_t> outWeightViewShape = {k, n};
    std::vector<int64_t> outWeightStorageShape = {CEIL_DIV(k, C0), CEIL_DIV(n, 16), 16, C0};
    int64_t outWeightStorageSize = GetShapeSize(outWeightStorageShape);
    int64_t outWeightBytes = outWeightStorageSize / 2; // FP4

    void* outWeightDeviceAddr = nullptr;
    ret = aclrtMalloc(&outWeightDeviceAddr, outWeightBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc outWeight failed" << std::endl; return ret);
    std::unique_ptr<void, aclError (*)(void*)> outWeightDeviceAddrPtr(outWeightDeviceAddr, aclrtFree);
    aclTensor* outWeight = aclCreateTensor(outWeightViewShape.data(), outWeightViewShape.size(), ACL_FLOAT4_E2M1,
                                           nullptr, 0, ACL_FORMAT_FRACTAL_NZ_C0_32, outWeightStorageShape.data(),
                                           outWeightStorageShape.size(), outWeightDeviceAddr);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> outWeightPtr(outWeight, aclDestroyTensor);
    CHECK_RET(outWeight != nullptr, std::cout << "Create outWeight tensor failed" << std::endl;
              return ACL_ERROR_FAILURE);

    // 用户自行构造 outWeightScale (FRACTAL_NZ_C0_2，ScaleNZ)
    // viewShape 与 weightScale viewShape 相同且为contiguous；storageShape 按公式计算
    std::vector<int64_t> outScaleStorageShape = {CEIL_DIV(n, 16), k / 64, 16, 2};
    int64_t outScaleBytes = GetShapeSize(outScaleStorageShape); // FP8: 1 byte per element

    void* outScaleDeviceAddr = nullptr;
    ret = aclrtMalloc(&outScaleDeviceAddr, outScaleBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc outWeightScale failed" << std::endl; return ret);
    std::unique_ptr<void, aclError (*)(void*)> outScaleDeviceAddrPtr(outScaleDeviceAddr, aclrtFree);
    aclTensor* outWeightScale = aclCreateTensor(scaleViewShape.data(), scaleViewShape.size(), ACL_FLOAT8_E8M0,
                                                nullptr, 0, ACL_FORMAT_FRACTAL_NZ_C0_2, outScaleStorageShape.data(),
                                                outScaleStorageShape.size(), outScaleDeviceAddr);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> outWeightScalePtr(outWeightScale, aclDestroyTensor);
    CHECK_RET(outWeightScale != nullptr, std::cout << "Create outWeightScale tensor failed" << std::endl;
              return ACL_ERROR_FAILURE);

    aclDataType xDtype = ACL_FLOAT8_E4M3FN;
    aclDataType xScaleDtype = ACL_FLOAT8_E8M0;
    int64_t kGroupSize = 32;

    // 1. 获取 workspace 与执行器
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnWeightQuantPreprocessGetWorkspaceSize(
        weight, weightScale, nullptr, nullptr, // weightOffsetOptional, biasOptional
        xDtype, xScaleDtype, kGroupSize, outWeight, outWeightScale, nullptr, nullptr, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "GetWorkspaceSize failed" << std::endl; return ret);

    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc workspace failed" << std::endl; return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }

    // 2. 执行计算
    ret = aclnnWeightQuantPreprocess(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Preprocess failed" << std::endl; return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Synchronize failed" << std::endl; return ret);

    // 3. 释放资源
    workspaceAddrPtr.reset();
    outWeightScalePtr.reset();
    outWeightPtr.reset();
    weightScalePtr.reset();
    weightPtr.reset();
    outScaleDeviceAddrPtr.reset();
    outWeightDeviceAddrPtr.reset();
    scaleDeviceAddrPtr.reset();
    weightDeviceAddrPtr.reset();
    return 0;
}

```

MM_A16S4数据流调用示例如下（x为FLOAT16，weight为INT4紧凑排布；包含perchannel非转置NZ_C0_16输出与pertensor ND直拷两个场景）：

- outWeight viewShape：与weight viewShape相同
- outWeight storageShape：FRACTAL_NZ_C0_16输出场景为`{CeilDiv(N, 16), CeilDiv(K, 16), 16, 16}`（N块在前，区别于MM_MX_A8W4的`{CeilDiv(K, 32), CeilDiv(N, 16), 16, 32}`）；ND直拷场景与输入weight保持相同的view shape/strides
- outWeight format：perchannel/pergroup非转置场景为`ACL_FORMAT_FRACTAL_NZ_C0_16`，pertensor及perchannel/pergroup转置场景为`ACL_FORMAT_ND`

```cpp
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_weight_quant_preprocess.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto d : shape)
        size *= d;
    return size;
}

class AclRuntimeGuard {
public:
    explicit AclRuntimeGuard(int32_t deviceId) : deviceId_(deviceId) {}

    ~AclRuntimeGuard()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
            deviceSet_ = false;
        }
        if (aclInited_) {
            aclFinalize();
            aclInited_ = false;
        }
    }

    int Init(aclrtStream* stream)
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        stream_ = *stream;
        return ACL_SUCCESS;
    }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

// 设备侧 Tensor 持有者：析构时按创建逆序自动释放 tensor 与 device 内存
class DeviceTensor {
public:
    // bytesPerElem=0.5 表示 4-bit 紧凑打包（INT4/FP4，每字节 2 个值），内存按 numel/2 字节申请
    DeviceTensor(const std::vector<int64_t>& viewShape, const std::vector<int64_t>& storageShape,
                 const std::vector<int64_t>& strides, aclDataType dtype, aclFormat format, double bytesPerElem)
    {
        int64_t storageSize = GetShapeSize(storageShape);
        bytes_ = static_cast<int64_t>(storageSize * bytesPerElem);

        std::vector<int8_t> hostData(bytes_, 0);
        auto ret = aclrtMalloc(&deviceAddr_, bytes_, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc device memory failed" << std::endl; return);
        ret = aclrtMemcpy(deviceAddr_, bytes_, hostData.data(), bytes_, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Memcpy H2D failed" << std::endl; return);
        const int64_t* stridesData = strides.empty() ? nullptr : strides.data();
        tensor_ = aclCreateTensor(viewShape.data(), viewShape.size(), dtype, stridesData, 0, format,
                                  storageShape.data(), storageShape.size(), deviceAddr_);
        CHECK_RET(tensor_ != nullptr, std::cout << "Create tensor failed" << std::endl; return);
    }

    ~DeviceTensor()
    {
        if (tensor_ != nullptr) {
            aclDestroyTensor(tensor_);
            tensor_ = nullptr;
        }
        if (deviceAddr_ != nullptr) {
            aclrtFree(deviceAddr_);
            deviceAddr_ = nullptr;
        }
    }

    aclTensor* Get() const { return tensor_; }
    bool IsValid() const { return tensor_ != nullptr && deviceAddr_ != nullptr; }

private:
    aclTensor* tensor_ = nullptr;
    void* deviceAddr_ = nullptr;
    int64_t bytes_ = 0;
};

int RunPreprocess(aclTensor* weight, aclTensor* weightScale, aclTensor* weightOffset, aclDataType xDtype,
                  int64_t kGroupSize, aclTensor* outWeight, aclTensor* outWeightScale, aclTensor* outWeightOffset,
                  aclrtStream stream)
{
    // A16W4 数据流无 xScale 语义，xScaleDtype 固定传 ACL_DT_UNDEFINED
    aclDataType xScaleDtype = ACL_DT_UNDEFINED;

    // 1. 获取 workspace 与执行器
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(weight, weightScale, weightOffset, nullptr, // biasOptional
                                                          xDtype, xScaleDtype, kGroupSize, outWeight, outWeightScale,
                                                          outWeightOffset, nullptr, // outBiasOptional
                                                          &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "GetWorkspaceSize failed, ret=" << ret << std::endl; return ret);

    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc workspace failed" << std::endl; return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }

    // 2. 执行计算
    ret = aclnnWeightQuantPreprocess(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Preprocess failed, ret=" << ret << std::endl; return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Synchronize failed" << std::endl; return ret);
    return ACL_SUCCESS;
}

// 场景一：MM_A16S4_PERCHANNEL（INT4 perchannel，非转置 weight -> FRACTAL_NZ_C0_16 输出，offset 直拷透传）
int TestA16S4PerChannelNz(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 256;

    // weight: INT4，非转置连续 [K, N]；紧凑 4-bit 打包维（N）须为偶数
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_INT4, ACL_FORMAT_ND, 0.5);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: perchannel {N}，FP16；perchannel 场景 kGroupSize 必须为 0
    DeviceTensor weightScale({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // weightOffsetOptional: A16S4 各数据流支持透传，要求与 weightScale 同形同 dtype
    DeviceTensor weightOffset({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightOffset.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: 用户自行构造，viewShape 与 weight 相同；NZ_C0_16 的 storageShape 为
    // {ceildiv(N, 16), ceildiv(K, 16), 16, 16}（N 块在前，区别于 A8W4 NZ_C0_32 的 K 块在前）
    std::vector<int64_t> outStorageShape = {CEIL_DIV(n, 16), CEIL_DIV(k, 16), 16, 16};
    DeviceTensor outWeight({k, n}, outStorageShape, {}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ_C0_16, 0.5);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    // outWeightScale/outWeightOffset: viewShape、storageShape、dtype 均与输入相同（直拷）
    DeviceTensor outWeightScale({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);
    DeviceTensor outWeightOffset({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightOffset.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), weightOffset.Get(), ACL_FLOAT16, 0, outWeight.Get(),
                             outWeightScale.Get(), outWeightOffset.Get(), stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA16S4PerChannelNz failed" << std::endl; return ret);
    std::cout << "TestA16S4PerChannelNz success" << std::endl;
    return ACL_SUCCESS;
}

// 场景二：MM_A16S4_PERTENSOR（INT4 pertensor，一律 ND 直拷，与转置无关）
int TestA16S4PerTensorNd(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 256;

    // weight: INT4，连续 [K, N]（pertensor 对转置/非转置均按字节直拷）
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_INT4, ACL_FORMAT_ND, 0.5);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: pertensor 单元素 {1}，FP16；kGroupSize 必须为 0
    DeviceTensor weightScale({1}, {1}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);
    DeviceTensor weightOffset({1}, {1}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightOffset.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: ND 直拷，format 为 ND，storageShape 与 viewShape 相同
    DeviceTensor outWeight({k, n}, {k, n}, {}, ACL_INT4, ACL_FORMAT_ND, 0.5);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeightScale({1}, {1}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);
    DeviceTensor outWeightOffset({1}, {1}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightOffset.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), weightOffset.Get(), ACL_FLOAT16, 0, outWeight.Get(),
                             outWeightScale.Get(), outWeightOffset.Get(), stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA16S4PerTensorNd failed" << std::endl; return ret);
    std::cout << "TestA16S4PerTensorNd success" << std::endl;
    return ACL_SUCCESS;
}

// WeightQuantPreprocess currently supports Ascend 950 only.
int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    AclRuntimeGuard aclGuard(deviceId);
    auto ret = aclGuard.Init(&stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Init failed" << std::endl; return ret);

    ret = TestA16S4PerChannelNz(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = TestA16S4PerTensorNd(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::cout << "All A16S4 examples run success" << std::endl;
    return 0;
}
```

MM_A16F4/MM_A16MXF4数据流调用示例如下（x为FLOAT16，weight为FLOAT4_E2M1紧凑排布；包含A16F4 pergroup非转置NZ_C0_16输出、A16MXF4非转置NZ_C0_16输出与A16MXF4转置ND直拷三个场景）：

- outWeight viewShape：与weight viewShape相同
- outWeight storageShape：FRACTAL_NZ_C0_16输出场景为`{CeilDiv(N, 16), CeilDiv(K, 16), 16, 16}`（N块在前，区别于MM_MX_A8W4的`{CeilDiv(K, 32), CeilDiv(N, 16), 16, 32}`）；ND直拷场景与输入weight保持相同的view shape/strides
- outWeight format：非转置场景为`ACL_FORMAT_FRACTAL_NZ_C0_16`，A16MXF4转置场景为`ACL_FORMAT_ND`

```cpp
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_weight_quant_preprocess.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto d : shape)
        size *= d;
    return size;
}

uint16_t FloatToFp16(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    return ((x >> 16) & 0x8000) | ((((x & 0x7f800000) - 0x38000000) >> 13) & 0x7c00) | ((x >> 13) & 0x03ff);
}

class AclRuntimeGuard {
public:
    explicit AclRuntimeGuard(int32_t deviceId) : deviceId_(deviceId) {}

    ~AclRuntimeGuard()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
            deviceSet_ = false;
        }
        if (aclInited_) {
            aclFinalize();
            aclInited_ = false;
        }
    }

    int Init(aclrtStream* stream)
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        stream_ = *stream;
        return ACL_SUCCESS;
    }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

// 设备侧 Tensor 持有者：析构时按创建逆序自动释放 tensor 与 device 内存
class DeviceTensor {
public:
    // bytesPerElem=0.5 表示 4-bit 紧凑打包（INT4/FP4，每字节 2 个值），内存按 numel/2 字节申请；
    // hostData 非空时以其实际内容初始化 device 内存，否则零填充
    DeviceTensor(const std::vector<int64_t>& viewShape, const std::vector<int64_t>& storageShape,
                 const std::vector<int64_t>& strides, aclDataType dtype, aclFormat format, double bytesPerElem,
                 const void* hostData = nullptr)
    {
        int64_t storageSize = GetShapeSize(storageShape);
        bytes_ = static_cast<int64_t>(storageSize * bytesPerElem);

        std::vector<uint8_t> zeroData;
        const void* src = hostData;
        if (src == nullptr) {
            zeroData.assign(bytes_, 0);
            src = zeroData.data();
        }
        auto ret = aclrtMalloc(&deviceAddr_, bytes_, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc device memory failed" << std::endl; return);
        ret = aclrtMemcpy(deviceAddr_, bytes_, src, bytes_, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Memcpy H2D failed" << std::endl; return);
        const int64_t* stridesData = strides.empty() ? nullptr : strides.data();
        tensor_ = aclCreateTensor(viewShape.data(), viewShape.size(), dtype, stridesData, 0, format,
                                  storageShape.data(), storageShape.size(), deviceAddr_);
        CHECK_RET(tensor_ != nullptr, std::cout << "Create tensor failed" << std::endl; return);
    }

    ~DeviceTensor()
    {
        if (tensor_ != nullptr) {
            aclDestroyTensor(tensor_);
            tensor_ = nullptr;
        }
        if (deviceAddr_ != nullptr) {
            aclrtFree(deviceAddr_);
            deviceAddr_ = nullptr;
        }
    }

    aclTensor* Get() const { return tensor_; }
    bool IsValid() const { return tensor_ != nullptr && deviceAddr_ != nullptr; }
    int64_t Bytes() const { return bytes_; }

    // 将 device 内存回拷到 host 缓冲区（用于 golden 比对）
    int CopyToHost(void* dst, int64_t bytes) const
    {
        auto ret = aclrtMemcpy(dst, bytes, deviceAddr_, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Memcpy D2H failed" << std::endl; return ret);
        return ACL_SUCCESS;
    }

private:
    aclTensor* tensor_ = nullptr;
    void* deviceAddr_ = nullptr;
    int64_t bytes_ = 0;
};

int RunPreprocess(aclTensor* weight, aclTensor* weightScale, aclDataType xDtype, int64_t kGroupSize,
                  aclTensor* outWeight, aclTensor* outWeightScale, aclrtStream stream)
{
    // A16W4 数据流无 xScale 语义，xScaleDtype 固定传 ACL_DT_UNDEFINED；
    // A16F4/A16MXF4 不支持 offset，weightOffsetOptional/outWeightOffsetOptional 必须传 nullptr
    aclDataType xScaleDtype = ACL_DT_UNDEFINED;

    // 1. 获取 workspace 与执行器
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(weight, weightScale, nullptr, // weightOffsetOptional
                                                          nullptr,                      // biasOptional
                                                          xDtype, xScaleDtype, kGroupSize, outWeight, outWeightScale,
                                                          nullptr, // outWeightOffsetOptional
                                                          nullptr, // outBiasOptional
                                                          &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "GetWorkspaceSize failed, ret=" << ret << std::endl; return ret);

    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc workspace failed" << std::endl; return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }

    // 2. 执行计算
    ret = aclnnWeightQuantPreprocess(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Preprocess failed, ret=" << ret << std::endl; return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Synchronize failed" << std::endl; return ret);
    return ACL_SUCCESS;
}

// 与输入逐字节比对（scale/ND 直拷 weight 为物理透传，要求 bit-wise 一致）
bool VerifyBitWise(const char* tag, const DeviceTensor& out, const void* expected, int64_t bytes)
{
    std::vector<uint8_t> actual(bytes);
    auto ret = out.CopyToHost(actual.data(), bytes);
    CHECK_RET(ret == ACL_SUCCESS, return false);
    if (std::memcmp(actual.data(), expected, bytes) != 0) {
        std::cout << tag << " bit-wise compare FAIL" << std::endl;
        return false;
    }
    std::cout << tag << " bit-wise compare PASS" << std::endl;
    return true;
}

// NZ_C0_16 紧凑 4-bit 物理布局校验：storage 为 {ceildiv(N,16), ceildiv(K,16), 16, 16}（N 块在前），
// nibble 线性下标 p = ((n1 * kBlocks + k1) * 16 + k0) * 16 + n0，低 nibble 为偶数 p
bool VerifyNzC016(const char* tag, const DeviceTensor& out, const std::vector<uint8_t>& weightNibbles, int64_t k,
                  int64_t n)
{
    int64_t kBlocks = CEIL_DIV(k, 16);
    int64_t nBlocks = CEIL_DIV(n, 16);
    std::vector<uint8_t> expected(k * n / 2, 0);
    for (int64_t n1 = 0; n1 < nBlocks; n1++) {
        for (int64_t k1 = 0; k1 < kBlocks; k1++) {
            for (int64_t k0 = 0; k0 < 16; k0++) {
                for (int64_t n0 = 0; n0 < 16; n0++) {
                    int64_t kk = k1 * 16 + k0;
                    int64_t nn = n1 * 16 + n0;
                    uint8_t nib = (kk < k && nn < n) ? weightNibbles[kk * n + nn] : 0;
                    int64_t p = ((n1 * kBlocks + k1) * 16 + k0) * 16 + n0;
                    expected[p / 2] |= static_cast<uint8_t>(nib << ((p % 2) * 4));
                }
            }
        }
    }
    return VerifyBitWise(tag, out, expected.data(), k * n / 2);
}

// 公共输入：逻辑 weight {K,N} nibbles、非转置物理打包（沿 N，低 nibble = 偶数 n）
void MakeWeight(int64_t k, int64_t n, std::vector<uint8_t>& weightNibbles, std::vector<uint8_t>& weightPacked)
{
    weightNibbles.resize(k * n);
    for (int64_t i = 0; i < k * n; i++) {
        weightNibbles[i] = static_cast<uint8_t>((i * 7 + 3) % 15);
    }
    weightPacked.assign(k * n / 2, 0);
    for (int64_t kk = 0; kk < k; kk++) {
        for (int64_t nn = 0; nn + 1 < n; nn += 2) {
            weightPacked[(kk * n + nn) / 2] = (weightNibbles[kk * n + nn + 1] << 4) | weightNibbles[kk * n + nn];
        }
    }
}

// 场景一：MM_A16F4_PERGROUP（FP4 pergroup，非转置 weight -> FRACTAL_NZ_C0_16 输出，scale 直拷透传）
int TestA16F4PerGroupNz(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 128;
    int64_t kGroupSize = 64; // pergroup：必须大于 0，且 weightScale 第 0 维等于 ceildiv(K, kGroupSize)
    int64_t g = CEIL_DIV(k, kGroupSize);

    // weight: FLOAT4_E2M1，非转置连续 [K, N]；紧凑 4-bit 打包维（N）须为偶数
    std::vector<uint8_t> weightNibbles, weightPacked;
    MakeWeight(k, n, weightNibbles, weightPacked);
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5, weightPacked.data());
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: pergroup 2-D {ceildiv(K, kGroupSize), N}（分组数大于 1），FP16
    std::vector<uint16_t> scale(g * n);
    for (int64_t i = 0; i < g * n; i++) {
        scale[i] = FloatToFp16(0.5f + 0.5f * static_cast<float>(i % 4));
    }
    DeviceTensor weightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2, scale.data());
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: 用户自行构造，viewShape 与 weight 相同；NZ_C0_16 的 storageShape 为
    // {ceildiv(N, 16), ceildiv(K, 16), 16, 16}（N 块在前，区别于 A8W4 NZ_C0_32 的 K 块在前）
    std::vector<int64_t> outStorageShape = {CEIL_DIV(n, 16), CEIL_DIV(k, 16), 16, 16};
    DeviceTensor outWeight({k, n}, outStorageShape, {}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_16, 0.5);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    // outWeightScale: viewShape、storageShape、dtype 均与输入相同（直拷）
    DeviceTensor outWeightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), ACL_FLOAT16, kGroupSize, outWeight.Get(),
                             outWeightScale.Get(), stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA16F4PerGroupNz failed" << std::endl; return ret);

    // golden 比对：NZ_C0_16 转换结果与 host 侧期望布局逐字节一致；scale 直拷透传
    bool ok = VerifyNzC016("  outWeight(NZ_C0_16)", outWeight, weightNibbles, k, n);
    ok = VerifyBitWise("  outWeightScale", outWeightScale, scale.data(), g * n * 2) && ok;
    CHECK_RET(ok, std::cout << "TestA16F4PerGroupNz verify failed" << std::endl; return ACL_ERROR_FAILURE);
    std::cout << "TestA16F4PerGroupNz success" << std::endl;
    return ACL_SUCCESS;
}

// 场景二：MM_A16MXF4 非转置（FP4 + E8M0 MX scale，非转置 weight -> FRACTAL_NZ_C0_16 输出）
int TestA16MXF4NonTransNz(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 128;
    int64_t kGroupSize = 32; // MX 场景 kGroupSize 固定为 32
    int64_t g = CEIL_DIV(k, kGroupSize);

    std::vector<uint8_t> weightNibbles, weightPacked;
    MakeWeight(k, n, weightNibbles, weightPacked);
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5, weightPacked.data());
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: MX 2-D {ceildiv(K, 32), N}，FLOAT8_E8M0（每元素 1 字节）
    std::vector<uint8_t> scale(g * n);
    for (int64_t i = 0; i < g * n; i++) {
        scale[i] = static_cast<uint8_t>(0x7E + (i % 4)); // 0.5 / 1 / 2 / 4
    }
    DeviceTensor weightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, 1, scale.data());
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    std::vector<int64_t> outStorageShape = {CEIL_DIV(n, 16), CEIL_DIV(k, 16), 16, 16};
    DeviceTensor outWeight({k, n}, outStorageShape, {}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_16, 0.5);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, 1);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), ACL_FLOAT16, kGroupSize, outWeight.Get(),
                             outWeightScale.Get(), stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA16MXF4NonTransNz failed" << std::endl; return ret);

    bool ok = VerifyNzC016("  outWeight(NZ_C0_16)", outWeight, weightNibbles, k, n);
    ok = VerifyBitWise("  outWeightScale", outWeightScale, scale.data(), g * n) && ok;
    CHECK_RET(ok, std::cout << "TestA16MXF4NonTransNz verify failed" << std::endl; return ACL_ERROR_FAILURE);
    std::cout << "TestA16MXF4NonTransNz success" << std::endl;
    return ACL_SUCCESS;
}

// 场景三：MM_A16MXF4 转置（末两维严格转置 stride [1, K] -> ND 直拷透传，out 与入同 view shape/strides）
int TestA16MXF4TransNd(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 128;
    int64_t kGroupSize = 32;
    int64_t g = CEIL_DIV(k, kGroupSize);

    std::vector<uint8_t> weightNibbles, weightPackedNonTrans;
    MakeWeight(k, n, weightNibbles, weightPackedNonTrans);

    // 转置 weight：view {K, N} strides {1, K}，物理 {N, K/2} 沿 K 打包（低 nibble = 偶数 k），K 须为偶数
    std::vector<uint8_t> weightPacked(k * n / 2, 0);
    for (int64_t nn = 0; nn < n; nn++) {
        for (int64_t kk = 0; kk + 1 < k; kk += 2) {
            weightPacked[(nn * k + kk) / 2] = (weightNibbles[(kk + 1) * n + nn] << 4) | weightNibbles[kk * n + nn];
        }
    }
    DeviceTensor weight({k, n}, {k, n}, {1, k}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5, weightPacked.data());
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale 转置视图：view {G, N} strides {1, G}，物理 {N, G}
    std::vector<uint8_t> scale(g * n);
    for (int64_t i = 0; i < g * n; i++) {
        scale[i] = static_cast<uint8_t>(0x7E + (i % 4));
    }
    std::vector<uint8_t> scalePhys(n * g);
    for (int64_t nn = 0; nn < n; nn++) {
        for (int64_t gg = 0; gg < g; gg++) {
            scalePhys[nn * g + gg] = scale[gg * n + nn];
        }
    }
    DeviceTensor weightScale({g, n}, {g, n}, {1, g}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, 1, scalePhys.data());
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: ND 直拷，format 为 ND，view shape/strides 与输入 weight 相同（属纯透传）
    DeviceTensor outWeight({k, n}, {k, n}, {1, k}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeightScale({g, n}, {g, n}, {1, g}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, 1);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), ACL_FLOAT16, kGroupSize, outWeight.Get(),
                             outWeightScale.Get(), stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA16MXF4TransNd failed" << std::endl; return ret);

    // ND 直拷为物理透传：outWeight/outWeightScale 与输入 buffer 逐字节一致
    bool ok = VerifyBitWise("  outWeight(ND direct copy)", outWeight, weightPacked.data(), k * n / 2);
    ok = VerifyBitWise("  outWeightScale", outWeightScale, scalePhys.data(), g * n) && ok;
    CHECK_RET(ok, std::cout << "TestA16MXF4TransNd verify failed" << std::endl; return ACL_ERROR_FAILURE);
    std::cout << "TestA16MXF4TransNd success" << std::endl;
    return ACL_SUCCESS;
}

// WeightQuantPreprocess currently supports Ascend 950 only.
int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    AclRuntimeGuard aclGuard(deviceId);
    auto ret = aclGuard.Init(&stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Init failed" << std::endl; return ret);

    ret = TestA16F4PerGroupNz(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = TestA16MXF4NonTransNz(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = TestA16MXF4TransNd(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::cout << "All A16F4 examples run success" << std::endl;
    return 0;
}
```

MM_A16INT8/MM_A16FP8HIF8数据流调用示例如下（共10个场景：A16INT8 pertensor/perchannel/pergroup × 转置/非转置、A16FP8HIF8 E4M3FN/HIFLOAT8 perchannel × 转置/非转置）：

- outWeight viewShape：与weight viewShape相同
- outWeight storageShape：所有场景均为ND直拷，与输入weight保持相同的view shape/strides
- outWeight format：所有场景为`ACL_FORMAT_ND`
- A16W8数据流无xScale语义，xScaleDtype固定传`ACL_DT_UNDEFINED`
- A16FP8HIF8数据流不支持weightOffset，必须传nullptr；A16INT8数据流weightOffsetOptional支持与weightScale同形同dtype透传

```cpp
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_weight_quant_preprocess.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto d : shape)
        size *= d;
    return size;
}

class AclRuntimeGuard {
public:
    explicit AclRuntimeGuard(int32_t deviceId) : deviceId_(deviceId) {}

    ~AclRuntimeGuard()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
            deviceSet_ = false;
        }
        if (aclInited_) {
            aclFinalize();
            aclInited_ = false;
        }
    }

    int Init(aclrtStream* stream)
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        stream_ = *stream;
        return ACL_SUCCESS;
    }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

// 设备侧 Tensor 持有者：析构时按创建逆序自动释放 tensor 与 device 内存
// A16W8 weight 均为 1 字节元素（INT8/FP8），bytesPerElem 固定为 1
class DeviceTensor {
public:
    DeviceTensor(const std::vector<int64_t>& viewShape, const std::vector<int64_t>& storageShape,
                 const std::vector<int64_t>& strides, aclDataType dtype, aclFormat format, double bytesPerElem)
    {
        int64_t storageSize = GetShapeSize(storageShape);
        bytes_ = static_cast<int64_t>(storageSize * bytesPerElem);

        std::vector<int8_t> hostData(bytes_, 0);
        auto ret = aclrtMalloc(&deviceAddr_, bytes_, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc device memory failed" << std::endl; return);
        ret = aclrtMemcpy(deviceAddr_, bytes_, hostData.data(), bytes_, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Memcpy H2D failed" << std::endl; return);
        const int64_t* stridesData = strides.empty() ? nullptr : strides.data();
        tensor_ = aclCreateTensor(viewShape.data(), viewShape.size(), dtype, stridesData, 0, format,
                                  storageShape.data(), storageShape.size(), deviceAddr_);
        CHECK_RET(tensor_ != nullptr, std::cout << "Create tensor failed" << std::endl; return);
    }

    ~DeviceTensor()
    {
        if (tensor_ != nullptr) {
            aclDestroyTensor(tensor_);
            tensor_ = nullptr;
        }
        if (deviceAddr_ != nullptr) {
            aclrtFree(deviceAddr_);
            deviceAddr_ = nullptr;
        }
    }

    aclTensor* Get() const { return tensor_; }
    bool IsValid() const { return tensor_ != nullptr && deviceAddr_ != nullptr; }

private:
    aclTensor* tensor_ = nullptr;
    void* deviceAddr_ = nullptr;
    int64_t bytes_ = 0;
};

int RunPreprocess(aclTensor* weight, aclTensor* weightScale, aclTensor* weightOffset, aclDataType xDtype,
                  int64_t kGroupSize, aclTensor* outWeight, aclTensor* outWeightScale, aclTensor* outWeightOffset,
                  aclTensor* bias, aclTensor* outBias, aclrtStream stream)
{
    // A16W8 数据流无 xScale 语义，xScaleDtype 固定传 ACL_DT_UNDEFINED
    aclDataType xScaleDtype = ACL_DT_UNDEFINED;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(weight, weightScale, weightOffset, bias, xDtype,
                                                          xScaleDtype, kGroupSize, outWeight, outWeightScale,
                                                          outWeightOffset, outBias, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "GetWorkspaceSize failed, ret=" << ret << std::endl; return ret);

    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc workspace failed" << std::endl; return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }

    ret = aclnnWeightQuantPreprocess(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Preprocess failed, ret=" << ret << std::endl; return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Synchronize failed" << std::endl; return ret);
    return ACL_SUCCESS;
}

// 场景一：MM_A16INT8_PERTENSOR（INT8 pertensor，非转置 weight，ND 直拷，offset/bias 透传）
int TestA16INT8PerTensorNd(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 256;

    // weight: INT8，非转置连续 [K, N]；1 字节元素无打包约束
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_INT8, ACL_FORMAT_ND, 1);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: pertensor 单元素 {1}，FP16；pertensor 场景 kGroupSize 必须为 0
    DeviceTensor weightScale({1}, {1}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // weightOffsetOptional: A16INT8 数据流支持透传，要求与 weightScale 同形同 dtype
    DeviceTensor weightOffset({1}, {1}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightOffset.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor bias({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(bias.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: ND 直拷，format 为 ND，viewShape/storageShape 与 weight 相同
    DeviceTensor outWeight({k, n}, {k, n}, {}, ACL_INT8, ACL_FORMAT_ND, 1);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeightScale({1}, {1}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);
    DeviceTensor outWeightOffset({1}, {1}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightOffset.IsValid(), return ACL_ERROR_FAILURE);
    DeviceTensor outBias({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outBias.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), weightOffset.Get(), ACL_FLOAT16, 0, outWeight.Get(),
                             outWeightScale.Get(), outWeightOffset.Get(), bias.Get(), outBias.Get(), stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA16INT8PerTensorNd failed" << std::endl; return ret);
    std::cout << "TestA16INT8PerTensorNd success" << std::endl;
    return ACL_SUCCESS;
}

// 场景三：MM_A16INT8_PERCHANNEL（INT8 perchannel，非转置 weight，ND 直拷）
int TestA16INT8PerChannelNd(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 256;

    // weight: INT8，非转置连续 [K, N]
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_INT8, ACL_FORMAT_ND, 1);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: perchannel {N}，FP16；perchannel 场景 kGroupSize 必须为 0
    DeviceTensor weightScale({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // weightOffsetOptional: 与 weightScale 同形同 dtype 透传
    DeviceTensor weightOffset({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightOffset.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: ND 直拷，与 weight 保持相同 viewShape/strides
    DeviceTensor outWeight({k, n}, {k, n}, {n, 1}, ACL_INT8, ACL_FORMAT_ND, 1);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeightScale({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);
    DeviceTensor outWeightOffset({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightOffset.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), weightOffset.Get(), ACL_FLOAT16, 0, outWeight.Get(),
                             outWeightScale.Get(), outWeightOffset.Get(), nullptr, nullptr, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA16INT8PerChannelNd failed" << std::endl; return ret);
    std::cout << "TestA16INT8PerChannelNd success" << std::endl;
    return ACL_SUCCESS;
}

// 场景五：MM_A16INT8_PERGROUP（INT8 pergroup，非转置 weight，ND 直拷）
int TestA16INT8PerGroupNd(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 128;
    int64_t kGroupSize = 64;
    int64_t g = CEIL_DIV(k, kGroupSize);

    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_INT8, ACL_FORMAT_ND, 1);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: pergroup {ceildiv(K, kGroupSize), N}，FP16
    DeviceTensor weightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeight({k, n}, {k, n}, {}, ACL_INT8, ACL_FORMAT_ND, 1);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), nullptr, ACL_FLOAT16, kGroupSize, outWeight.Get(),
                             outWeightScale.Get(), nullptr, nullptr, nullptr, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA16INT8PerGroupNd failed" << std::endl; return ret);
    std::cout << "TestA16INT8PerGroupNd success" << std::endl;
    return ACL_SUCCESS;
}

// 场景七：MM_A16FP8HIF8_PERCHANNEL（FP8_E4M3FN perchannel，非转置 weight，ND 直拷）
int TestA16FP8HIF8PerChannelE4M3Nd(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 256;

    // weight: FLOAT8_E4M3FN，非转置连续 [K, N]
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, 1);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: perchannel {N}，FP16；FP8 场景 kGroupSize 必须为 0，offset 必须为 nullptr
    DeviceTensor weightScale({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor bias({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(bias.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeight({k, n}, {k, n}, {}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, 1);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeightScale({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outBias({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outBias.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), nullptr, ACL_FLOAT16, 0, outWeight.Get(),
                             outWeightScale.Get(), nullptr, bias.Get(), outBias.Get(), stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA16FP8HIF8PerChannelE4M3Nd failed" << std::endl; return ret);
    std::cout << "TestA16FP8HIF8PerChannelE4M3Nd success" << std::endl;
    return ACL_SUCCESS;
}

// 场景九：MM_A16FP8HIF8_PERCHANNEL（HIFLOAT8 perchannel，非转置 weight，ND 直拷）
int TestA16FP8HIF8PerChannelHif8Nd(aclrtStream stream)
{
    int64_t k = 128;
    int64_t n = 128;

    // weight: HIFLOAT8，非转置连续 [K, N]
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_HIFLOAT8, ACL_FORMAT_ND, 1);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: perchannel {N}，BF16（x 为 BF16）
    DeviceTensor weightScale({n}, {n}, {1}, ACL_BF16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeight({k, n}, {k, n}, {}, ACL_HIFLOAT8, ACL_FORMAT_ND, 1);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeightScale({n}, {n}, {1}, ACL_BF16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), nullptr, ACL_BF16, 0, outWeight.Get(),
                             outWeightScale.Get(), nullptr, nullptr, nullptr, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA16FP8HIF8PerChannelHif8Nd failed" << std::endl; return ret);
    std::cout << "TestA16FP8HIF8PerChannelHif8Nd success" << std::endl;
    return ACL_SUCCESS;
}

// WeightQuantPreprocess A16W8 currently supports Ascend 950 only.
// 完整 10 场景示例见 examples/arch35/test_aclnn_weight_quant_preprocess_a16w8.cpp
// （另含场景二/四/六：INT8 pertensor/perchannel/pergroup 转置 ND 直拷；
//   场景八/十：FP8 E4M3FN/HIF8 perchannel 转置 ND 直拷）
int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    AclRuntimeGuard aclGuard(deviceId);
    auto ret = aclGuard.Init(&stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Init failed" << std::endl; return ret);

    ret = TestA16INT8PerTensorNd(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = TestA16INT8PerChannelNd(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = TestA16INT8PerGroupNd(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = TestA16FP8HIF8PerChannelE4M3Nd(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = TestA16FP8HIF8PerChannelHif8Nd(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::cout << "All A16W8 examples run success" << std::endl;
    return 0;
}
```

MM_A8F4_TCG数据流调用示例如下（共2个场景：转置 × ND直拷、非转置 × ND→FRACTAL_NZ_C0_32分形转换）：

- 转置场景：outWeight为ND直拷（物理透传），与输入weight保持相同的view shape/strides，format为`ACL_FORMAT_ND`
- 非转置场景：outWeight format为`ACL_FORMAT_FRACTAL_NZ_C0_32`，storageShape为`{ceildiv(N, 32), ceildiv(K, 16), 16, 32}`（N块在前，区别于MM_MX_A8W4转置NZ的K块在前）
- weight为紧凑4-bit（FLOAT4_E2M1），内存按numel/2字节申请；非转置时N须为偶数，转置时K须为偶数
- T-CG数据流无xScale语义，xScaleDtype固定传`ACL_DT_UNDEFINED`；kGroupSize固定为32

```cpp
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_weight_quant_preprocess.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto d : shape)
        size *= d;
    return size;
}

uint16_t FloatToFp16(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    return ((x >> 16) & 0x8000) | ((((x & 0x7f800000) - 0x38000000) >> 13) & 0x7c00) | ((x >> 13) & 0x03ff);
}

class AclRuntimeGuard {
public:
    explicit AclRuntimeGuard(int32_t deviceId) : deviceId_(deviceId) {}

    ~AclRuntimeGuard()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
            deviceSet_ = false;
        }
        if (aclInited_) {
            aclFinalize();
            aclInited_ = false;
        }
    }

    int Init(aclrtStream* stream)
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        stream_ = *stream;
        return ACL_SUCCESS;
    }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

// 设备侧 Tensor 持有者：析构时按创建逆序自动释放 tensor 与 device 内存
class DeviceTensor {
public:
    // bytesPerElem=0.5 表示 4-bit 紧凑打包（FP4，每字节 2 个值），内存按 numel/2 字节申请；
    // hostData 非空时以其实际内容初始化 device 内存，否则零填充
    DeviceTensor(const std::vector<int64_t>& viewShape, const std::vector<int64_t>& storageShape,
                 const std::vector<int64_t>& strides, aclDataType dtype, aclFormat format, double bytesPerElem,
                 const void* hostData = nullptr)
    {
        int64_t storageSize = GetShapeSize(storageShape);
        bytes_ = static_cast<int64_t>(storageSize * bytesPerElem);

        std::vector<uint8_t> zeroData;
        const void* src = hostData;
        if (src == nullptr) {
            zeroData.assign(bytes_, 0);
            src = zeroData.data();
        }
        auto ret = aclrtMalloc(&deviceAddr_, bytes_, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc device memory failed" << std::endl; return);
        ret = aclrtMemcpy(deviceAddr_, bytes_, src, bytes_, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Memcpy H2D failed" << std::endl; return);
        const int64_t* stridesData = strides.empty() ? nullptr : strides.data();
        tensor_ = aclCreateTensor(viewShape.data(), viewShape.size(), dtype, stridesData, 0, format,
                                  storageShape.data(), storageShape.size(), deviceAddr_);
        CHECK_RET(tensor_ != nullptr, std::cout << "Create tensor failed" << std::endl; return);
    }

    ~DeviceTensor()
    {
        if (tensor_ != nullptr) {
            aclDestroyTensor(tensor_);
            tensor_ = nullptr;
        }
        if (deviceAddr_ != nullptr) {
            aclrtFree(deviceAddr_);
            deviceAddr_ = nullptr;
        }
    }

    aclTensor* Get() const { return tensor_; }
    bool IsValid() const { return tensor_ != nullptr && deviceAddr_ != nullptr; }

    int CopyToHost(void* dst, int64_t bytes) const
    {
        auto ret = aclrtMemcpy(dst, bytes, deviceAddr_, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Memcpy D2H failed" << std::endl; return ret);
        return ACL_SUCCESS;
    }

private:
    aclTensor* tensor_ = nullptr;
    void* deviceAddr_ = nullptr;
    int64_t bytes_ = 0;
};

int RunPreprocess(aclTensor* weight, aclTensor* weightScale, int64_t kGroupSize, aclTensor* outWeight,
                  aclTensor* outWeightScale, aclrtStream stream)
{
    // A8F4 T-CG：x 固定 FP8_E4M3FN；preprocess 无 xScale 语义，xScaleDtype 固定传 ACL_DT_UNDEFINED
    aclDataType xDtype = ACL_FLOAT8_E4M3FN;
    aclDataType xScaleDtype = ACL_DT_UNDEFINED;

    // 1. 获取 workspace 与执行器
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(weight, weightScale, nullptr, // weightOffsetOptional
                                                          nullptr,                      // biasOptional
                                                          xDtype, xScaleDtype, kGroupSize, outWeight, outWeightScale,
                                                          nullptr, // outWeightOffsetOptional
                                                          nullptr, // outBiasOptional
                                                          &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "GetWorkspaceSize failed, ret=" << ret << std::endl; return ret);

    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, std::cout << "Malloc workspace failed" << std::endl; return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }

    // 2. 执行计算
    ret = aclnnWeightQuantPreprocess(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Preprocess failed, ret=" << ret << std::endl; return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Synchronize failed" << std::endl; return ret);
    return ACL_SUCCESS;
}

// 与期望 buffer 逐字节比对（ND 直拷 weight / scale 为物理透传，要求 bit-wise 一致）
bool VerifyBitWise(const char* tag, const DeviceTensor& out, const void* expected, int64_t bytes)
{
    std::vector<uint8_t> actual(bytes);
    auto ret = out.CopyToHost(actual.data(), bytes);
    CHECK_RET(ret == ACL_SUCCESS, return false);
    if (std::memcmp(actual.data(), expected, bytes) != 0) {
        std::cout << tag << " bit-wise compare FAIL" << std::endl;
        return false;
    }
    std::cout << tag << " bit-wise compare PASS" << std::endl;
    return true;
}

// NZ_C0_32 紧凑 4-bit 物理布局校验（非转置 N 块在前）：storage 为 {ceildiv(N,32), ceildiv(K,16), 16, 32}，
// nibble 线性下标 p = ((n1 * kBlocks + k1) * 16 + k0) * 32 + n0，低 nibble 为偶数 p
bool VerifyNzC032(const char* tag, const DeviceTensor& out, const std::vector<uint8_t>& weightNibbles, int64_t k,
                  int64_t n)
{
    int64_t kBlocks = CEIL_DIV(k, 16);
    int64_t nBlocks = CEIL_DIV(n, 32);
    std::vector<uint8_t> expected(kBlocks * 16 * nBlocks * 32 / 2, 0);
    for (int64_t n1 = 0; n1 < nBlocks; n1++) {
        for (int64_t k1 = 0; k1 < kBlocks; k1++) {
            for (int64_t k0 = 0; k0 < 16; k0++) {
                for (int64_t n0 = 0; n0 < 32; n0++) {
                    int64_t kk = k1 * 16 + k0;
                    int64_t nn = n1 * 32 + n0;
                    uint8_t nib = (kk < k && nn < n) ? weightNibbles[kk * n + nn] : 0;
                    int64_t p = ((n1 * kBlocks + k1) * 16 + k0) * 32 + n0;
                    expected[p / 2] |= static_cast<uint8_t>(nib << ((p % 2) * 4));
                }
            }
        }
    }
    return VerifyBitWise(tag, out, expected.data(), kBlocks * 16 * nBlocks * 32 / 2);
}

// 公共输入：逻辑 weight {K,N} nibbles、非转置物理打包（沿 N，低 nibble = 偶数 n）
void MakeWeight(int64_t k, int64_t n, std::vector<uint8_t>& weightNibbles, std::vector<uint8_t>& weightPacked)
{
    weightNibbles.resize(k * n);
    for (int64_t i = 0; i < k * n; i++) {
        weightNibbles[i] = static_cast<uint8_t>((i * 7 + 3) % 15);
    }
    weightPacked.assign(k * n / 2, 0);
    for (int64_t kk = 0; kk < k; kk++) {
        for (int64_t nn = 0; nn + 1 < n; nn += 2) {
            weightPacked[(kk * n + nn) / 2] = (weightNibbles[kk * n + nn + 1] << 4) | weightNibbles[kk * n + nn];
        }
    }
}

// per-group FP16 scale：{ceildiv(K, kGroupSize), N}，连续
void MakeScaleFp16(int64_t g, int64_t n, std::vector<uint16_t>& scale)
{
    scale.resize(g * n);
    for (int64_t i = 0; i < g * n; i++) {
        scale[i] = FloatToFp16(0.5f + 0.5f * static_cast<float>(i % 4));
    }
}

// 场景一：MM_A8F4_TCG 转置（末两维严格转置 stride [1, K] -> ND 直拷透传，out 与入同 view shape/strides）
int TestA8F4TcgTransNd(aclrtStream stream)
{
    int64_t k = 64;
    int64_t n = 128;
    int64_t kGroupSize = 32; // T-CG 场景 kGroupSize 固定为 32
    int64_t g = CEIL_DIV(k, kGroupSize);

    std::vector<uint8_t> weightNibbles, weightPackedNonTrans;
    MakeWeight(k, n, weightNibbles, weightPackedNonTrans);

    // 转置 weight：view {K, N} strides {1, K}，物理 {N, K/2} 沿 K 打包（低 nibble = 偶数 k），K 须为偶数
    std::vector<uint8_t> weightPacked(k * n / 2, 0);
    for (int64_t nn = 0; nn < n; nn++) {
        for (int64_t kk = 0; kk + 1 < k; kk += 2) {
            weightPacked[(nn * k + kk) / 2] = (weightNibbles[(kk + 1) * n + nn] << 4) | weightNibbles[kk * n + nn];
        }
    }
    DeviceTensor weight({k, n}, {n, k}, {1, k}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5, weightPacked.data());
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: per-group 2-D {ceildiv(K, 32), N}（分组数须大于 1），FP16
    std::vector<uint16_t> scale;
    MakeScaleFp16(g, n, scale);
    DeviceTensor weightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2, scale.data());
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: ND 直拷，view shape/strides/storageShape 与输入 weight 完全一致（纯透传）
    DeviceTensor outWeight({k, n}, {n, k}, {1, k}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), kGroupSize, outWeight.Get(), outWeightScale.Get(),
                             stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA8F4TcgTransNd failed" << std::endl; return ret);

    // ND 直拷为物理透传：outWeight/outWeightScale 与输入 buffer 逐字节一致
    bool ok = VerifyBitWise("  outWeight(ND direct copy)", outWeight, weightPacked.data(), k * n / 2);
    ok = VerifyBitWise("  outWeightScale", outWeightScale, scale.data(), g * n * 2) && ok;
    CHECK_RET(ok, std::cout << "TestA8F4TcgTransNd verify failed" << std::endl; return ACL_ERROR_FAILURE);
    std::cout << "TestA8F4TcgTransNd success" << std::endl;
    return ACL_SUCCESS;
}

// 场景二：MM_A8F4_TCG 非转置（连续 [K, N] -> FRACTAL_NZ_C0_32 输出，N 块在前，scale 直拷透传）
int TestA8F4TcgNonTransNz(aclrtStream stream)
{
    int64_t k = 64;
    int64_t n = 128;
    int64_t kGroupSize = 32;
    int64_t g = CEIL_DIV(k, kGroupSize);

    // weight: FLOAT4_E2M1，非转置连续 [K, N]；紧凑 4-bit 打包维（N）须为偶数
    std::vector<uint8_t> weightNibbles, weightPacked;
    MakeWeight(k, n, weightNibbles, weightPacked);
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5, weightPacked.data());
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    std::vector<uint16_t> scale;
    MakeScaleFp16(g, n, scale);
    DeviceTensor weightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2, scale.data());
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: viewShape 与 weight 相同；NZ_C0_32 非转置为 N 块在前
    // {ceildiv(N, 32), ceildiv(K, 16), 16, 32}（区别于 MX A8W4 转置的 K 块在前）
    std::vector<int64_t> outStorageShape = {CEIL_DIV(n, 32), CEIL_DIV(k, 16), 16, 32};
    DeviceTensor outWeight({k, n}, outStorageShape, {}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32, 0.5);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), kGroupSize, outWeight.Get(), outWeightScale.Get(),
                             stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA8F4TcgNonTransNz failed" << std::endl; return ret);

    bool ok = VerifyNzC032("  outWeight(NZ_C0_32)", outWeight, weightNibbles, k, n);
    ok = VerifyBitWise("  outWeightScale", outWeightScale, scale.data(), g * n * 2) && ok;
    CHECK_RET(ok, std::cout << "TestA8F4TcgNonTransNz verify failed" << std::endl; return ACL_ERROR_FAILURE);
    std::cout << "TestA8F4TcgNonTransNz success" << std::endl;
    return ACL_SUCCESS;
}

// WeightQuantPreprocess A8F4 T-CG currently supports Ascend 950 only.
int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    AclRuntimeGuard aclGuard(deviceId);
    auto ret = aclGuard.Init(&stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Init failed" << std::endl; return ret);

    ret = TestA8F4TcgTransNd(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = TestA8F4TcgNonTransNz(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::cout << "All A8F4 T-CG examples run success" << std::endl;
    return 0;
}
```
