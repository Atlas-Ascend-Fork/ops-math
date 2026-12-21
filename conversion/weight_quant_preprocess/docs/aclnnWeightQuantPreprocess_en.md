# aclnnWeightQuantPreprocess

<!-- codespell:ignore outWeight -->
<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:42:50.449Z pushedAt=2026-11-25T07:56:49.798Z nl=1 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

Completes parameter preprocessing for pseudo-quantization Matmul (including QuantBatchMatmulV5, GroupedMatmul-pseudo-quantization, and WeightQuantBatchMatmulV2). The supported data flows are as follows:

- MM_MX_A8W4 data flow: the MX quantization scenario of the QuantBatchMatmulV4 operator (x is FLOAT8_E4M3FN, weight is FLOAT4_E2M1 packed 4-bit). weight is converted from ND to FRACTAL_NZ format, and weightScale is converted from ND to FRACTAL_NZ_C0_2 format (ScaleNZ).
- GMM_MX_A8W4 data flow: the MX quantization scenario of the GroupedMatmul operator (x is FLOAT8_E4M3FN, weight is FLOAT4_E2M1 packed 4-bit). weight is converted from ND to FRACTAL_NZ format.
- MM_A16S4 data flow: the pertensor/perchannel/pergroup quantization scenario of the WeightQuantBatchMatmulV2 operator (x is FLOAT16/BFLOAT16, weight is INT4 packed 4-bit). The pertensor (transposed/non-transposed) and perchannel/pergroup transposed scenarios are direct ND copy pass-through. The perchannel/pergroup non-transposed scenario is converted from ND to FRACTAL_NZ format.
- MM_A16F4 data flow: the pergroup quantization scenario of the WeightQuantBatchMatmulV2 operator (x is FLOAT16/BFLOAT16, weight is FLOAT4_E2M1 packed 4-bit). Only non-transpose is supported. weight is converted from ND to FRACTAL_NZ format.
- MM_A16MXF4 data flow: the MX quantization scenario of the WeightQuantBatchMatmulV2 operator (x is FLOAT16/BFLOAT16, weight is FLOAT4_E2M1 packed 4-bit). The transposed scenario is direct ND copy pass-through. The non-transposed scenario is converted from ND to FRACTAL_NZ format.
- MM_A16INT8 data flow: the pertensor/perchannel/pergroup quantization scenario of the WeightQuantBatchMatmulV2 operator (x is FLOAT16/BFLOAT16, weight is INT8). The transposed and non-transposed scenarios of pertensor/perchannel/pergroup are all direct ND copy pass-through.
- MM_A16FP8HIF8 data flow: the perchannel quantization scenario of the WeightQuantBatchMatmulV2 operator (x is FLOAT16/BFLOAT16, weight is FLOAT8_E4M3FN or HIFLOAT8). The transposed and non-transposed scenarios of perchannel are all direct ND copy pass-through.
- MM_A8F4_TCG data flow: the T-CG pseudo-quantization scenario of the QuantBatchMatmulV4 operator (x is FLOAT8_E4M3FN, weight is FLOAT4_E2M1 packed 4-bit). Only pergroup quantization is supported. The transposed scenario is direct ND copy pass-through. The non-transposed scenario is converted from ND to FRACTAL_NZ format.

During the conversion, weightScale, weightOffsetOptional, and biasOptional are processed synchronously when needed.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md):

1. Call `aclnnWeightQuantPreprocessGetWorkspaceSize` to obtain the workspace size and executor.
2. Call `aclnnWeightQuantPreprocess` to perform the computation.

**Note**: You need to construct the output tensor by yourself. For details, see the shape calculation formula in Constraints.

```c++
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

- **Parameters**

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
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>weight(aclTensor *)</td>
      <td>Input</td>
      <td>Weight matrix of Matmul.</td>
      <td>Does not support empty tensor.</td>
      <td>float4_e2m1/int4/int8/float8_e4m3fn/hifloat8</td>
      <td>ND</td>
      <td>2-3</td>
      <td>Supported only in transpose scenarios.</td>
    </tr>
    <tr>
      <td>weightScale(aclTensor *)</td>
      <td>Input</td>
      <td>Dequantization scale parameter of the weight.</td>
      <td>Does not support empty tensor.</td>
      <td>float8_e8m0/float16/bfloat16</td>
      <td>ND/NCL/NCHW</td>
      <td>1-4</td>
      <td>Supported only in transpose scenarios.</td>
    </tr>
    <tr>
      <td>weightOffsetOptional(aclTensor *)</td>
      <td>Optional input</td>
      <td>Dequantization offset parameter of the weight.</td>
      <td>The MM_A16S4/MM_A16INT8 data flows support pass-through (the requirement is consistent with weightScale in viewShape and data type). The MM_A8F4_TCG data flow supports pass-through (the offset semantic constraints are imposed by the downstream QuantBatchMatmulV4; the downstream T-CG scenario currently does not support a non-empty offset, so nullptr is recommended). The remaining data flows do not support it and it must be nullptr.</td>
      <td>float16/bfloat16</td>
      <td>ND</td>
      <td>1-2</td>
      <td>Supported only in transpose scenarios.</td>
    </tr>
    <tr>
      <td>biasOptional(aclTensor *)</td>
      <td>Optional input</td>
      <td>Bias matrix of Matmul.</td>
      <td>Does not support empty tensor and must be contiguous.</td>
      <td>float16/bfloat16</td>
      <td>ND</td>
      <td>1-2</td>
      <td>Not support</td>
    </tr>
    <tr>
      <td>xDtype(aclDataType)</td>
      <td>Input</td>
      <td>Data type of the activation matrix of Matmul.</td>
      <td>-</td>
      <td>aclDataType</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>xScaleDtype(aclDataType)</td>
      <td>Input</td>
      <td>Data type of the activation quantization scale parameter</td>
      <td>-</td>
      <td>aclDataType</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>kGroupSize(int64_t)</td>
      <td>Input</td>
      <td>Size of the K-dimension group when the weight uses pergroup quantization</td>
      <td>-</td>
      <td>int64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outWeight(aclTensor *)</td>
      <td>Output</td>
      <td>Preprocessed weight</td>
      <td>-</td>
      <td>int8/int4/float8_e4m3fn/hifloat8/float4_e2m1</td>
      <td>ND/NZ</td>
      <td>2-5</td>
      <td>Supported only in transpose scenarios</td>
    </tr>
    <tr>
      <td>outWeightScale(aclTensor *)</td>
      <td>Output</td>
      <td>Preprocessed weightScale</td>
      <td>-</td>
      <td>float16/bfloat16/fp8_e8m0</td>
      <td>ND/NCL/NCHW, FRACTAL_NZ_C0_2</td>
      <td>1-4</td>
      <td>Supported only in transpose scenarios</td>
    </tr>
    <tr>
      <td>outWeightOffsetOptional(aclTensor *)</td>
      <td>Output</td>
      <td>Preprocessed weightOffset</td>
      <td>When weightOffsetOptional is non-empty, it must not be nullptr and must have the same viewShape, storageShape, and data type as weightOffsetOptional. In other scenarios, it must be nullptr.</td>
      <td>float16/bfloat16</td>
      <td>ND</td>
      <td>1-2</td>
      <td>Supported only in transpose scenarios</td>
    </tr>
    <tr>
      <td>outBiasOptional(aclTensor *)</td>
      <td>Output</td>
      <td>Preprocessed bias</td>
      <td>Must be contiguous.</td>
      <td>float16/bfloat16</td>
      <td>ND</td>
      <td>1-2</td>
      <td>Not supported.</td>
    </tr>
    <tr>
      <td>workspaceSize(uint64_t *)</td>
      <td>Output</td>
      <td>Workspace size required for computation.</td>
      <td>-</td>
      <td>uint64*</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor(aclOpExecutor **)</td>
      <td>Output</td>
      <td>Executor that contains the operator computation flow.</td>
      <td>-</td>
      <td>aclOpExecutor**</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:
  <table style="table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 291px">
  <col style="width: 135px">
  <col style="width: 724px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>weight, weightScale, outWeight, or outWeightScale is a null pointer; or biasOptional is non-empty but outBiasOptional is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>The input data type combination is not supported and does not match any supported data flow (MM_MX_A8W4/GMM_MX_A8W4/MM_A16S4/MM_A16F4/MM_A16MXF4/MM_A16INT8/MM_A16FP8HIF8/MM_A8F4_TCG).</td>
    </tr>
    <tr>
      <td>weight, weightScale, outWeight, or outWeightScale is an empty tensor; or biasOptional/outBiasOptional is an empty tensor when provided.</td>
    </tr>
    <tr>
      <td>The data type and data format of weight, weightScale, biasOptional, outWeight, outWeightScale, or outBiasOptional are not in the supported range.</td>
    </tr>
    <tr>
      <td>The shape or storage shape of weight, weightScale, biasOptional, outWeight, outWeightScale, or outBiasOptional does not satisfy the verification condition.</td>
    </tr>
    <tr>
      <td>The stride of weight or weightScale does not satisfy the transpose requirement, or biasOptional/outBiasOptional is not contiguous when provided.</td>
    </tr>
    <tr>
      <td>weightOffsetOptional or outWeightOffsetOptional is non-empty (for the MM_MX_A8W4/GMM_MX_A8W4/MM_A16F4/MM_A16MXF4 data flows; for the MM_A16FP8HIF8 data flow, offset is not passed through, and weightOffsetOptional and outWeightOffsetOptional must be both empty or both non-empty, otherwise an error is reported), or kGroupSize is not equal to 32 (for the MM_MX_A8W4/GMM_MX_A8W4/MM_A16MXF4 data flows). For the MM_A16S4/MM_A16F4/MM_A16INT8/MM_A16FP8HIF8 data flows, the matching constraint of kGroupSize and weightScale quantization granularity is not intercepted by this operator and is validated by the downstream WeightQuantBatchMatmulV2. For the MM_A8F4_TCG data flow, the kGroupSize value (must be 32) and the matching constraint with weightScale quantization granularity are validated by the downstream QuantBatchMatmulV4, and this operator does not intercept them.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>The product model is not supported.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_CREATE_EXECUTOR</td>
      <td>561101</td>
      <td>Internal error. Failed to create the executor.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>workspaceSize or executor is a null pointer, or the API internal graph construction interface returns a null pointer.</td>
    </tr>
  </tbody>
  </table>

## aclnnWeightQuantPreprocess

- **Parameters**

  | Parameter     | Input/Output | Description                                                  |
  | ------------- | ------------ | ------------------------------------------------------------ |
  | workspace     | Input        | Device-side allocated workspace memory address.     |
  | workspaceSize | Input        | Size of the workspace allocated on the Device, obtained by calling the first-phase API aclnnWeightQuantPreprocessGetWorkspaceSize. |
  | executor      | Input        | Op executor that contains the operator computation flow. |
  | stream        | Input        | The execution stream where the dump occurs.                   |

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Determinism description: aclnnWeightQuantPreprocess defaults to a deterministic implementation.

<details>
<summary><strong>MM_MX_A8W4 data flow</strong> (MM indicates Matmul; MX_A8W4 indicates that the data type of x is FLOAT8_E4M3FN, the data type of weight is FLOAT4_E2M1, and the quantization mode is Mx)</summary>

- **weight**
  - Data type: FLOAT4_E2M1.
  - format: ND
  - K % kGroupSize == 0
  - view shape: 2-D `{K, N}`
  - storage shape: `{N, K}` (transposed)
  - stride: `[1, K]` (last two dimensions transposed)
  - Does not support null tensors

- **weightScale**
  - Data type: FLOAT8_E8M0.
  - Format: ND/NCL
  - view shape: 3-D `{ceildiv(K, 64), N, 2}`
  - storage shape: `{N, ceildiv(K, 64), 2}` (transposed)
  - stride: `[2, 2*ceildiv(K,64), 1]` (dimensions 0 and 1 swapped)
  - Does not support null tensors

- **weightOffsetOptional**
  - Currently does not support; must be nullptr
  - outWeightOffsetOptional must also be nullptr

- **biasOptional**
  - Data type: float16/bfloat16
  - format: ND
  - Must be contiguous
  - Does not support null tensors (if provided)

- **kGroupSize**
  - Must be equal to 32.

- **xDtype**
  - FLOAT8_E4M3FN

- **xScaleDtype**
  - FLOAT8_E8M0

- **outWeight**
  - Data type: same as weight
  - Format: FRACTAL_NZ_C0_32
  - view shape: same as the weight view shape `{K, N}`
  - storage shape: 4-D `{ceildiv(K, 32), ceildiv(N, 16), 16, 32}`

- **outWeightScale**
  - data type: same as weightScale
  - Format: FRACTAL_NZ_C0_2
  - View shape: same as the weightScale view shape `{ceildiv(K, 64), N, 2}`, and must be contiguous.
  - Storage shape: 4-D `{ceildiv(N, 16), ceildiv(K, 64), 16, 2}`

- **outBiasOptional**
  - data type: same as biasOptional
  - format: ND
  - Must be contiguous
  - view shape: same as biasOptional
  - storage shape: same as biasOptional

</details>

<details>
<summary><strong>GMM_MX_A8W4 data flow</strong> (GMM indicates GroupedMatmul; MX_A8W4 indicates that the data type of x is FLOAT8_E4M3FN, the data type of weight is FLOAT4_E2M1, and Mx quantization mode is used)</summary>

- **weight**
  - Data type: FLOAT4_E2M1.
  - format: ND
  - K % kGroupSize == 0
  - view shape: 3-D `{G, K, N}`
  - storage shape: `{G, N, K}` (transposed, the last two dimensions are swapped)
  - stride: `[K*N, 1, K]` (dimensions 1 and 2 are transposed)
  - Does not support null tensors

- **weightScale**
  - Data type: FLOAT8_E8M0.
  - Format: ND/NCL/NCHW
  - view shape: 4-D `{G, ceildiv(K, 64), N, 2}`
  - storage shape: `{G, N, ceildiv(K, 64), 2}` (transposed, dimensions 2 and 3 are swapped)
  - stride: `[2*ceildiv(K,64)*N, 2, 2*ceildiv(K,64), 1]` (dimensions 2 and 3 are swapped)
  - Does not support null tensors

- **weightOffsetOptional**
  - Currently does not support; must be nullptr
  - outWeightOffsetOptional must also be nullptr

- **biasOptional**
  - Data type: float16/bfloat16
  - format: ND
  - Must be contiguous
  - Does not support null tensors (if provided)

- **kGroupSize**
  - Must be equal to 32.

- **xDtype**
  - FLOAT8_E4M3FN

- **xScaleDtype**
  - FLOAT8_E8M0

- **outWeight**
  - Data type: same as weight
  - Format: FRACTAL_NZ_C0_32
  - view shape: same as weight view shape `{G, K, N}`
  - storage shape: 5-D `{G, ceildiv(K, 32), ceildiv(N, 16), 16, 32}`

- **outWeightScale**
  - data type: same as weightScale
  - format: ND
  - view shape: same as the weightScale view shape
  - storage shape: same as the weightScale storage shape

- **outBiasOptional**
  - data type: same as biasOptional
  - format: ND
  - Must be contiguous
  - view shape: same as biasOptional
  - storage shape: same as biasOptional

</details>

<details>
<summary><strong>MM_A16S4 data flow</strong> (MM indicates Matmul; A16S4 indicates that the data type of x is FLOAT16/BFLOAT16, the data type of weight is INT4 (compact 4-bit, per-byte packing of 2 values), and pertensor/perchannel/pergroup quantization modes are supported)</summary>

- **weight**
  - Data type: INT4
  - format: ND
  - View shape: 2-D `{K, N}` (with K as the reduction dimension and N as the output dimension).
  - Supports contiguous layout or strict transposition of the last two dimensions (stride `[1, K]`).
  - The packed dimension (contiguous dimension) of compact 4-bit data must be even: N must be even when non-transposed, and K must be even when transposed.
  - Does not support null tensors

- **weightScale**
  - Data type: FLOAT16/BFLOAT16
  - format: ND
  - View shape varies with quantization granularity:
    - pertensor: single element, `{1}` or `{1, 1}`
    - perchannel: `{N}` or `{1, N}`
    - pergroup: 2-D `{ceildiv(K, kGroupSize), N}`, and the number of groups must be greater than 1; when weight is a transposed input, weightScale must be consistent with the weight layout (both are transposed views)
  - Does not support null tensors

- **weightOffsetOptional**
  - Optional; if provided, the data type and view shape must be the same as those of weightScale, the format is ND, and it does not support null tensor
  - outWeightOffsetOptional synchronization requirement: the view shape, storage shape, and data type must be the same as those of weightOffsetOptional

- **biasOptional**
  - format: ND
  - view shape: `{N}` or `{1, N}`
  - Must be contiguous
  - Does not support null tensors (if provided)

- **kGroupSize**
  - pertensor/perchannel: must be equal to 0.
  - pergroup: must be greater than 0, and dimension 0 of weightScale must be equal to ceildiv(K, kGroupSize).

- **xDtype**
  - FLOAT16/BFLOAT16

- **xScaleDtype**
  - Must be ACL_DT_UNDEFINED

- **outWeight**
  - Data type: same as weight
  - Format: ND direct copy (physical pass-through) for pertensor (transpose/non-transpose) and perchannel/pergroup transpose scenarios; FRACTAL_NZ_C0_16 (ND→NZ fractal transformation) for perchannel/pergroup non-transpose scenarios.
  - view shape: same as the weight view shape `{K, N}`
  - storage shape: 4-D `{ceildiv(N, 16), ceildiv(K, 16), 16, 16}` when the format is FRACTAL_NZ_C0_16 (N block-first, different from the K block-first of A8W4 NZ_C0_32); in the ND direct copy scenario, the view shape/strides remain the same as the input weight (pure pass-through)

- **outWeightScale**
  - data type: same as weightScale
  - format: ND
  - view shape: same as the weightScale view shape
  - storage shape: same as the weightScale storage shape

- **outBiasOptional**
  - data type: same as biasOptional
  - format: ND
  - Must be contiguous
  - view shape: same as biasOptional
  - storage shape: same as biasOptional

</details>

<details>
<summary><strong>MM_A16INT8 data flow</strong> (MM indicates Matmul; A16INT8 indicates that the data type of x is FLOAT16/BFLOAT16 and the data type of weight is INT8, supporting pertensor/perchannel/pergroup quantization modes)</summary>

- **weight**
  - Data type: INT8
  - format: ND
  - View shape: 2-D `{K, N}` (with K as the reduction dimension and N as the output dimension).
  - Supports contiguous layout or strict transposition of the last two dimensions (stride `[1, K]`).
  - Does not support null tensors

- **weightScale**
  - Data type: FLOAT16/BFLOAT16
  - format: ND
  - View shape varies with quantization granularity:
    - pertensor: single element, `{1}` or `{1, 1}`
    - perchannel: `{N}` or `{1, N}`
    - pergroup: 2-D `{ceildiv(K, kGroupSize), N}`, and the number of groups must be greater than 1; when weight is a transposed input, weightScale must be consistent with the weight layout (both are transposed views)
  - Does not support null tensors

- **weightOffsetOptional**
  - Optional; if provided, the data type and view shape must be the same as those of weightScale, the format is ND, and it does not support null tensor
  - outWeightOffsetOptional synchronization requirement: the view shape, storage shape, and data type must be the same as those of weightOffsetOptional

- **biasOptional**
  - format: ND
  - view shape: `{N}` or `{1, N}`
  - Must be contiguous
  - Does not support null tensors

- **kGroupSize**
  - pertensor/perchannel: must be equal to 0.
  - pergroup: must be greater than 0, and dimension 0 of weightScale must be equal to ceildiv(K, kGroupSize).

- **xDtype**
  - FLOAT16/BFLOAT16

- **xScaleDtype**
  - Must be ACL_DT_UNDEFINED

- **outWeight**
  - Data type: same as weight
  - Format: pertensor/perchannel/pergroup (transpose/non-transpose) all scenarios are ND direct copy (physical pass-through).
  - view shape: same as the weight view shape `{K, N}`
  - Storage shape: keep the same view shape/strides with input weight (is pure pass-through).

- **outWeightScale**
  - data type: same as weightScale
  - format: ND
  - view shape: same as the weightScale view shape
  - storage shape: same as the weightScale storage shape

- **outBiasOptional**
  - data type: same as biasOptional
  - format: ND
  - Must be contiguous
  - view shape: same as biasOptional
  - storage shape: same as biasOptional

</details>

<details>
<summary><strong>MM_A16FP8HIF8 data flow</strong> (MM indicates Matmul; A16FP8HIF8 indicates that the data type of x is FLOAT16/BFLOAT16, the data type of weight is FLOAT8_E4M3FN or HIFLOAT8, and only perchannel quantization mode is supported)</summary>

- **weight**
  - Data type: FLOAT8_E4M3FN/HIFLOAT8
  - format: ND
  - View shape: 2-D `{K, N}` (with K as the reduction dimension and N as the output dimension).
  - Supports contiguous layout or strict transposition of the last two dimensions (stride `[1, K]`).
  - Does not support null tensors

- **weightScale**
  - Data type: FLOAT16/BFLOAT16
  - format: ND
  - View shape: perchannel: `{N}` or `{1, N}`
  - Does not support null tensors

- **weightOffsetOptional**
  - Currently does not support; must be nullptr
  - outWeightOffsetOptional must also be nullptr

- **biasOptional**
  - format: ND
  - view shape: `{N}` or `{1, N}`
  - Must be contiguous
  - Does not support null tensors (if provided)

- **kGroupSize**
  - Must be equal to 0.

- **xDtype**
  - FLOAT16/BFLOAT16

- **xScaleDtype**
  - Must be ACL_DT_UNDEFINED

- **outWeight**
  - Data type: same as weight
  - format: ND
  - view shape: same as the weight view shape `{K, N}`
  - Storage shape: keep the same view shape/strides with input weight (is pure pass-through).

- **outWeightScale**
  - data type: same as weightScale
  - format: ND
  - view shape: same as the weightScale view shape
  - storage shape: same as the weightScale storage shape

- **outBiasOptional**
  - data type: same as biasOptional
  - format: ND
  - Must be contiguous
  - view shape: same as biasOptional
  - storage shape: same as biasOptional

</details>

<details>
<summary><strong>MM_A8F4_TCG data flow</strong> (MM indicates Matmul; A8F4_TCG indicates that the data type of x is FLOAT8_E4M3FN, the data type of weight is FLOAT4_E2M1 (packed 4-bit, two values packed per byte), T-CG pseudo-quantization mode, and only pergroup quantization is supported)</summary>

- **weight**
  - Data type: FLOAT4_E2M1.
  - format: ND
  - View shape: 2-D `{K, N}` (with K as the reduction dimension and N as the output dimension).
  - Transpose scenario: stride `[1, K]` (strict transpose of the last two dimensions), ND direct copy pass-through; non-transpose scenario: contiguous (stride `[N, 1]`), ND to NZ fractal conversion.
  - The packing dimension of packed 4-bit must be an even number: in non-transpose cases N must be an even number (this operator intercepts); when transposing K must be an even number (validated by downstream QuantBatchMatmulV4).
  - Does not support null tensors

- **weightScale**
  - Data type: FLOAT16/BFLOAT16
  - format: ND
  - View shape: pergroup 2-D `{ceildiv(K, kGroupSize), N}`, and the number of groups is greater than 1; when transposing weight input, weightScale must be consistent with the weight layout (both are transpose views).
  - Does not support null tensors

- **weightOffsetOptional**
  - Support pass-through; outWeightOffsetOptional must be empty or non-empty at the same time as weightOffsetOptional, and when non-empty they must have the same view shape, same storage shape, and same data type.
  - The semantic constraints of offset are imposed by the downstream QuantBatchMatmulV4 (the downstream T-CG scenario currently does not support non-empty offset, nullptr is recommended).

- **biasOptional**
  - format: ND
  - view shape: `{N}` or `{1, N}`
  - Must be contiguous
  - Does not support null tensors (if provided)

- **kGroupSize**
  - Must be equal to 32 (the value and the matching constraint of quantization granularity with weightScale are determined by the downstream QuantBatchMatmulV4, this operator does not intercept).

- **xDtype**
  - FLOAT8_E4M3FN

- **xScaleDtype**
  - Must be ACL_DT_UNDEFINED

- **outWeight**
  - Data type: same as weight
  - Format: transpose scenario is ND (direct copy pass-through, keep the same view shape/strides with input weight); non-transpose scenario is FRACTAL_NZ_C0_32 (ND to NZ fractal conversion).
  - view shape: same as the weight view shape `{K, N}`
  - Storage shape: non-transpose scenario is 4-D `{ceildiv(N, 32), ceildiv(K, 16), 16, 32}` (N block first, different from the K block first of MM_MX_A8W4 transpose NZ).

- **outWeightScale**
  - data type: same as weightScale
  - format: ND
  - view shape: same as the weightScale view shape
  - storage shape: same as the weightScale storage shape

- **outBiasOptional**
  - data type: same as biasOptional
  - format: ND
  - Must be contiguous
  - view shape: same as biasOptional
  - storage shape: same as biasOptional

</details>

<details>
<summary><strong>MM_A16F4 data flow</strong> (MM indicates Matmul. A16F4 indicates that the data type of x is FLOAT16/BFLOAT16, and the data type of weight is FLOAT4_E2M1 (packed 4-bit, two values packed per byte). Only the pergroup quantization mode is supported.)</summary>

- **weight**
  - Data type: FLOAT4_E2M1.
  - format: ND
  - View shape: 2-D `{K, N}` (with K as the reduction dimension and N as the output dimension).
  - Only contiguous is supported (non-transpose, stride `[N, 1]`). Transposed weight uniformly returns ACLNN_ERR_PARAM_INVALID.
  - The packed 4-bit packing dimension (consecutive dimensions) must be an even number. In non-transpose cases, N must be an even number.
  - Does not support null tensors

- **weightScale**
  - Data type: FLOAT16/BFLOAT16
  - format: ND
  - view shape: pergroup 2-D `{ceildiv(K, kGroupSize), N}`, and the number of groups is greater than 1.
  - Does not support null tensors

- **weightOffsetOptional**
  - Currently does not support; must be nullptr
  - outWeightOffsetOptional must also be nullptr

- **biasOptional**
  - format: ND
  - view shape: `{N}` or `{1, N}`
  - Must be contiguous
  - Does not support null tensors (if provided)

- **kGroupSize**
  - Must be greater than 0, and dimension 0 of weightScale equals ceildiv(K, kGroupSize).

- **xDtype**
  - FLOAT16/BFLOAT16

- **xScaleDtype**
  - Must be ACL_DT_UNDEFINED

- **outWeight**
  - Data type: same as weight
  - Format: FRACTAL_NZ_C0_16 (ND to NZ fractal conversion).
  - view shape: same as the weight view shape `{K, N}`
  - storage shape: 4-D `{ceildiv(N, 16), ceildiv(K, 16), 16, 16}` (N block first, different from the K block first of A8W4 NZ_C0_32).

- **outWeightScale**
  - data type: same as weightScale
  - format: ND
  - view shape: same as the weightScale view shape
  - storage shape: same as the weightScale storage shape

- **outBiasOptional**
  - data type: same as biasOptional
  - format: ND
  - Must be contiguous
  - view shape: same as biasOptional
  - storage shape: same as biasOptional

</details>

<details>
<summary><strong>MM_A16MXF4 data flow</strong> (MM indicates Matmul. A16MXF4 indicates that the data type of x is FLOAT16/BFLOAT16, the data type of weight is FLOAT4_E2M1 (packed 4-bit, two values packed per byte), and the MX (MicroScaling) quantization mode.)</summary>

- **weight**
  - Data type: FLOAT4_E2M1.
  - format: ND
  - View shape: 2-D `{K, N}` (with K as the reduction dimension and N as the output dimension).
  - Supports contiguous layout or strict transposition of the last two dimensions (stride `[1, K]`).
  - The packed dimension (contiguous dimension) of compact 4-bit data must be even: N must be even when non-transposed, and K must be even when transposed.
  - Does not support null tensors

- **weightScale**
  - Data type: FLOAT8_E8M0.
  - format: ND
  - view shape: 2-D `{ceildiv(K, 32), N}`. When transposing input weight, weightScale must be consistent with the weight layout (both are transpose views, stride `[1, ceildiv(K, 32)]`).
  - Does not support null tensors

- **weightOffsetOptional**
  - Currently does not support; must be nullptr
  - outWeightOffsetOptional must also be nullptr

- **biasOptional**
  - format: ND
  - view shape: `{N}` or `{1, N}`
  - Must be contiguous
  - Does not support null tensors (if provided)

- **kGroupSize**
  - Must be equal to 32.

- **xDtype**
  - FLOAT16/BFLOAT16

- **xScaleDtype**
  - Must be ACL_DT_UNDEFINED

- **outWeight**
  - Data type: same as weight
  - Format: FRACTAL_NZ_C0_16 in the non-transpose scenario (ND to NZ fractal conversion). ND direct copy (physical pass-through) in the transpose scenario.
  - view shape: same as the weight view shape `{K, N}`
  - storage shape: 4-D `{ceildiv(N, 16), ceildiv(K, 16), 16, 16}` when the format is FRACTAL_NZ_C0_16 (N block-first, different from the K block-first of A8W4 NZ_C0_32); in the ND direct copy scenario, the view shape/strides remain the same as the input weight (pure pass-through)

- **outWeightScale**
  - data type: same as weightScale
  - format: ND
  - view shape: same as the weightScale view shape
  - storage shape: same as the weightScale storage shape

- **outBiasOptional**
  - data type: same as biasOptional
  - format: ND
  - Must be contiguous
  - view shape: same as biasOptional
  - storage shape: same as biasOptional

</details>

- Data type and shape combinations other than the above data flows are reserved APIs. The current call returns ACLNN_ERR_PARAM_INVALID.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

**NOTE**: Calculate and construct the output tensor shape by yourself. For details, see the formulas in Constraints. The following example uses the MM_MX_A8W4 data flow:

- outWeight viewShape: same as the weight viewShape
- outWeight storageShape: `{CeilDiv(K, 32), CeilDiv(N, 16), 16, 32}`
- outWeight format: `ACL_FORMAT_FRACTAL_NZ_C0_32`
- outWeightScale viewShape: same as the weightScale viewShape, and must be contiguous.
- outWeightScale storageShape: `{CeilDiv(N, 16), CeilDiv(K, 64), 16, 2}`
- outWeightScale format: `ACL_FORMAT_FRACTAL_NZ_C0_2`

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
    int64_t C0 = 32; // FLOAT4_E2M1 corresponds to C0=32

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

    // Construct outWeight (FRACTAL_NZ_C0_32) by yourself.
    // viewShape is the same as the weight viewShape. storageShape is calculated according to the formula.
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

    // Construct outWeightScale (FRACTAL_NZ_C0_2, ScaleNZ) by yourself.
    // viewShape is the same as the weightScale viewShape and is contiguous. storageShape is calculated according to the formula.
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

    // 1. Obtain the workspace and executor.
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

    // 2. Perform computation.
    ret = aclnnWeightQuantPreprocess(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Preprocess failed" << std::endl; return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Synchronize failed" << std::endl; return ret);

    // 3. Release resources.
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

Call example for the MM_A16S4 data flow (x is FLOAT16, and weight is INT4 in compact layout; includes two use cases: perchannel non-transpose NZ_C0_16 output and pertensor ND direct copy):

- outWeight viewShape: same as the weight viewShape
- outWeight storageShape: For the FRACTAL_NZ_C0_16 output use case, the shape is `{CeilDiv(N, 16), CeilDiv(K, 16), 16, 16}` (N is block-first, different from the `{CeilDiv(K, 32), CeilDiv(N, 16), 16, 32}` of MM_MX_A8W4); in the ND direct copy scenario, the view shape/strides remain the same as those of the input weight
- outWeight format: `ACL_FORMAT_FRACTAL_NZ_C0_16` for the perchannel/pergroup non-transpose scenario, and `ACL_FORMAT_ND` for the pertensor and perchannel/pergroup transpose scenario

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

// Device-side Tensor holder: tensor and device memory are automatically released in reverse order of creation during destruction.
class DeviceTensor {
public:
    // bytesPerElem=0.5 indicates packed 4-bit (INT4/FP4, two values per byte). Memory is allocated by numel/2 bytes.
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
    // The A16W4 data flow has no xScale semantics. Fixedly pass ACL_DT_UNDEFINED for xScaleDtype.
    aclDataType xScaleDtype = ACL_DT_UNDEFINED;

    // 1. Obtain the workspace and the executor.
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

    // 2. Perform computation.
    ret = aclnnWeightQuantPreprocess(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Preprocess failed, ret=" << ret << std::endl; return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Synchronize failed" << std::endl; return ret);
    return ACL_SUCCESS;
}

// Scenario 1: MM_A16S4_PERCHANNEL (INT4 perchannel, non-transposed weight -> FRACTAL_NZ_C0_16 output, offset direct copy pass-through)
int TestA16S4PerChannelNz(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 256;

    // weight: INT4, non-transpose contiguous [K, N]. The compact 4-bit packing dimension (N) must be an even number.
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_INT4, ACL_FORMAT_ND, 0.5);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: perchannel {N}, FP16. In the perchannel scenario, kGroupSize must be 0.
    DeviceTensor weightScale({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // weightOffsetOptional: each A16S4 data flow supports pass-through. The requirement is consistent with weightScale in shape and dtype.
    DeviceTensor weightOffset({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightOffset.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: constructed by the user. viewShape is the same as weight. The storageShape of NZ_C0_16 is
    // {ceildiv(N, 16), ceildiv(K, 16), 16, 16} (N block first, different from the K block first of A8W4 NZ_C0_32).
    std::vector<int64_t> outStorageShape = {CEIL_DIV(n, 16), CEIL_DIV(k, 16), 16, 16};
    DeviceTensor outWeight({k, n}, outStorageShape, {}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ_C0_16, 0.5);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    // outWeightScale/outWeightOffset: viewShape, storageShape, and dtype are all the same as the input (direct copy).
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

// Scenario 2: MM_A16S4_PERTENSOR (INT4 pertensor, uniformly ND direct copy, independent of transpose)
int TestA16S4PerTensorNd(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 256;

    // weight: INT4, contiguous [K, N] (pertensor performs byte-by-byte direct copy for both transposed and non-transposed).
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_INT4, ACL_FORMAT_ND, 0.5);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: pertensor single element {1}, FP16. kGroupSize must be 0.
    DeviceTensor weightScale({1}, {1}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);
    DeviceTensor weightOffset({1}, {1}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightOffset.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: ND direct copy, format is ND, storageShape is the same as viewShape.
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

The MM_A16F4/MM_A16MXF4 data flow example usage is as follows (x is FLOAT16, weight is FLOAT4_E2M1 in compact arrangement; it contains three scenarios: A16F4 pergroup non-transposed NZ_C0_16 output, A16MXF4 non-transposed NZ_C0_16 output, and A16MXF4 transposed ND direct copy):

- outWeight viewShape: same as the weight viewShape
- outWeight storageShape: For the FRACTAL_NZ_C0_16 output use case, the shape is `{CeilDiv(N, 16), CeilDiv(K, 16), 16, 16}` (N is block-first, different from the `{CeilDiv(K, 32), CeilDiv(N, 16), 16, 32}` of MM_MX_A8W4); in the ND direct copy scenario, the view shape/strides remain the same as those of the input weight
- outWeight format: `ACL_FORMAT_FRACTAL_NZ_C0_16` in the non-transpose scenario, and `ACL_FORMAT_ND` in the A16MXF4 transpose scenario.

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

// Device-side Tensor holder: the tensor and device memory are automatically released in reverse order of creation during destruction.
class DeviceTensor {
public:
    // bytesPerElem=0.5 indicates compact 4-bit packing (INT4/FP4, two values per byte). Memory is allocated by numel/2 bytes.
    // When hostData is non-empty, the device memory is initialized with its actual content. Otherwise it is zero-padded.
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

    // Copy the device memory back to the host buffer (for golden comparison).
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
    // The A16W4 data flow has no xScale semantics. Fixedly pass ACL_DT_UNDEFINED for xScaleDtype.
    // A16F4/A16MXF4 does not support offset. weightOffsetOptional/outWeightOffsetOptional must pass nullptr.
    aclDataType xScaleDtype = ACL_DT_UNDEFINED;

    // 1. Obtain the workspace and the executor.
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

    // 2. Perform computation.
    ret = aclnnWeightQuantPreprocess(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Preprocess failed, ret=" << ret << std::endl; return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Synchronize failed" << std::endl; return ret);
    return ACL_SUCCESS;
}

// Byte-by-byte comparison with the input (scale/ND direct copy weight is physical passthrough, requiring bit-wise identity).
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

// NZ_C0_16 compact 4-bit physical layout validation: storage is {ceildiv(N,16), ceildiv(K,16), 16, 16} (N block first),
// nibble linear index p = ((n1 * kBlocks + k1) * 16 + k0) * 16 + n0, the low nibble is even p.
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

// Common input: logical weight {K,N} nibbles, non-transposed physical packing (along N, low nibble = even n).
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

// Scenario 1: MM_A16F4_PERGROUP (FP4 pergroup, non-transposed weight -> FRACTAL_NZ_C0_16 output, scale direct copy pass-through)
int TestA16F4PerGroupNz(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 128;
    int64_t kGroupSize = 64; // pergroup: must be greater than 0, and dimension 0 of weightScale equals ceildiv(K, kGroupSize).
    int64_t g = CEIL_DIV(k, kGroupSize);

    // weight: FLOAT4_E2M1, non-transpose contiguous [K, N]. The compact 4-bit packing dimension (N) must be an even number.
    std::vector<uint8_t> weightNibbles, weightPacked;
    MakeWeight(k, n, weightNibbles, weightPacked);
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5, weightPacked.data());
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: pergroup 2-D {ceildiv(K, kGroupSize), N} (number of groups greater than 1), FP16.
    std::vector<uint16_t> scale(g * n);
    for (int64_t i = 0; i < g * n; i++) {
        scale[i] = FloatToFp16(0.5f + 0.5f * static_cast<float>(i % 4));
    }
    DeviceTensor weightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2, scale.data());
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: constructed by the user. viewShape is the same as weight. The storageShape of NZ_C0_16 is
    // {ceildiv(N, 16), ceildiv(K, 16), 16, 16} (N block first, different from the K block first of A8W4 NZ_C0_32).
    std::vector<int64_t> outStorageShape = {CEIL_DIV(n, 16), CEIL_DIV(k, 16), 16, 16};
    DeviceTensor outWeight({k, n}, outStorageShape, {}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_16, 0.5);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    // outWeightScale: viewShape, storageShape, and dtype are all the same as the input (direct copy).
    DeviceTensor outWeightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), ACL_FLOAT16, kGroupSize, outWeight.Get(),
                             outWeightScale.Get(), stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA16F4PerGroupNz failed" << std::endl; return ret);

    // Golden comparison: the NZ_C0_16 conversion result is byte-by-byte identical to the expected host-side layout. Scale is direct copy pass-through.
    bool ok = VerifyNzC016("  outWeight(NZ_C0_16)", outWeight, weightNibbles, k, n);
    ok = VerifyBitWise("  outWeightScale", outWeightScale, scale.data(), g * n * 2) && ok;
    CHECK_RET(ok, std::cout << "TestA16F4PerGroupNz verify failed" << std::endl; return ACL_ERROR_FAILURE);
    std::cout << "TestA16F4PerGroupNz success" << std::endl;
    return ACL_SUCCESS;
}

// Scenario 2: MM_A16MXF4 non-transpose (FP4 + E8M0 MX scale, non-transposed weight -> FRACTAL_NZ_C0_16 output)
int TestA16MXF4NonTransNz(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 128;
    int64_t kGroupSize = 32; // In the MX scenario, kGroupSize is fixed to 32.
    int64_t g = CEIL_DIV(k, kGroupSize);

    std::vector<uint8_t> weightNibbles, weightPacked;
    MakeWeight(k, n, weightNibbles, weightPacked);
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5, weightPacked.data());
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: MX 2-D {ceildiv(K, 32), N}, FLOAT8_E8M0 (1 byte per element).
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

// Scenario 3: MM_A16MXF4 transpose (strict transpose of the last two dimensions, stride [1, K] -> ND direct copy pass-through, out has the same view shape/strides as the input)
int TestA16MXF4TransNd(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 128;
    int64_t kGroupSize = 32;
    int64_t g = CEIL_DIV(k, kGroupSize);

    std::vector<uint8_t> weightNibbles, weightPackedNonTrans;
    MakeWeight(k, n, weightNibbles, weightPackedNonTrans);

    // Transposed weight: view {K, N} strides {1, K}, physical {N, K/2} packed along K (low nibble = even k), K must be an even number.
    std::vector<uint8_t> weightPacked(k * n / 2, 0);
    for (int64_t nn = 0; nn < n; nn++) {
        for (int64_t kk = 0; kk + 1 < k; kk += 2) {
            weightPacked[(nn * k + kk) / 2] = (weightNibbles[(kk + 1) * n + nn] << 4) | weightNibbles[kk * n + nn];
        }
    }
    DeviceTensor weight({k, n}, {k, n}, {1, k}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5, weightPacked.data());
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale transpose view: view {G, N} strides {1, G}, physical {N, G}.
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

    // outWeight: ND direct copy, format is ND, view shape/strides are the same as the input weight (is pure pass-through).
    DeviceTensor outWeight({k, n}, {k, n}, {1, k}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeightScale({g, n}, {g, n}, {1, g}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, 1);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), ACL_FLOAT16, kGroupSize, outWeight.Get(),
                             outWeightScale.Get(), stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA16MXF4TransNd failed" << std::endl; return ret);

    // ND direct copy is physical passthrough: outWeight/outWeightScale are byte-by-byte identical to the input buffer.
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

The MM_A16INT8/MM_A16FP8HIF8 data flow example usage is as follows (10 scenarios in total: A16INT8 pertensor/perchannel/pergroup × transposed/non-transposed, A16FP8HIF8 E4M3FN/HIFLOAT8 perchannel × transposed/non-transposed):

- outWeight viewShape: same as the weight viewShape
- outWeight storageShape: all scenarios are ND direct copy, keeping the same view shape/strides as the input weight.
- outWeight format: `ACL_FORMAT_ND` in all scenarios.
- The A16W8 data flow has no xScale semantics. Fixedly pass `ACL_DT_UNDEFINED` for xScaleDtype.
- The A16FP8HIF8 data flow does not support weightOffset and must pass nullptr. The A16INT8 data flow weightOffsetOptional supports pass-through with the same shape and dtype as weightScale.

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

// Device-side Tensor holder: the tensor and device memory are automatically released in reverse order of creation during destruction.
// A16W8 weight are all 1-byte elements (INT8/FP8), bytesPerElem is fixed to 1.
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
    // A16W8 data flow has no xScale semantics. xScaleDtype is fixedly passed as ACL_DT_UNDEFINED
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

// Scenario 1: MM_A16INT8_PERTENSOR (INT8 pertensor, non-transpose weight, ND direct copy, offset/bias pass-through)
int TestA16INT8PerTensorNd(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 256;

    // weight: INT8, non-transpose contiguous [K, N]; 1-byte element with no packing constraint
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_INT8, ACL_FORMAT_ND, 1);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: pertensor single element {1}, FP16; in the pertensor scenario kGroupSize must be 0
    DeviceTensor weightScale({1}, {1}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // weightOffsetOptional: the A16INT8 data flow supports pass-through. The requirement is consistent with weightScale, same shape and same dtype
    DeviceTensor weightOffset({1}, {1}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightOffset.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor bias({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(bias.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: ND direct copy, format is ND, viewShape/storageShape same as weight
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

// Scenario 3: MM_A16INT8_PERCHANNEL (INT8 perchannel, non-transpose weight, ND direct copy)
int TestA16INT8PerChannelNd(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 256;

    // weight: INT8, non-transpose contiguous [K, N]
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_INT8, ACL_FORMAT_ND, 1);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: perchannel {N}, FP16; in the perchannel scenario kGroupSize must be 0
    DeviceTensor weightScale({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // weightOffsetOptional: pass-through with the same shape and dtype as weightScale
    DeviceTensor weightOffset({n}, {n}, {1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(weightOffset.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: ND direct copy, keep the same viewShape/strides as weight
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

// Scenario 5: MM_A16INT8_PERGROUP (INT8 pergroup, non-transpose weight, ND direct copy)
int TestA16INT8PerGroupNd(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 128;
    int64_t kGroupSize = 64;
    int64_t g = CEIL_DIV(k, kGroupSize);

    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_INT8, ACL_FORMAT_ND, 1);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: pergroup {ceildiv(K, kGroupSize), N}, FP16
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

// Scenario 7: MM_A16FP8HIF8_PERCHANNEL (FP8_E4M3FN perchannel, non-transpose weight, ND direct copy)
int TestA16FP8HIF8PerChannelE4M3Nd(aclrtStream stream)
{
    int64_t k = 256;
    int64_t n = 256;

    // weight: FLOAT8_E4M3FN, non-transpose contiguous [K, N]
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, 1);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: perchannel {N}, FP16; in the FP8 scenario kGroupSize must be 0 and offset must be nullptr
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

// Scenario 9: MM_A16FP8HIF8_PERCHANNEL (HIFLOAT8 perchannel, non-transpose weight, ND direct copy)
int TestA16FP8HIF8PerChannelHif8Nd(aclrtStream stream)
{
    int64_t k = 128;
    int64_t n = 128;

    // weight: HIFLOAT8, non-transpose contiguous [K, N]
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_HIFLOAT8, ACL_FORMAT_ND, 1);
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: perchannel {N}, BF16 (x is BF16)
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
// For the complete 10-scenario example, see examples/arch35/test_aclnn_weight_quant_preprocess_a16w8.cpp
// (also includes Scenarios 2/4/6: INT8 pertensor/perchannel/pergroup transpose ND direct copy;
//   Scenarios 8/10: FP8 E4M3FN/HIF8 perchannel transpose ND direct copy)
int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    AclRuntimeGuard aclGuard(deviceId);
    auto ret = aclGuard.Init(&stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Init failed" << std::endl; return ret);

    ret = TestA16INT8PerTensorNd(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = TestA16INT8PerChannelNz(stream);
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

The MM_A8F4_TCG data flow call example is as follows (two scenarios in total: transpose × ND direct copy, non-transpose × ND→FRACTAL_NZ_C0_32 fractal conversion):

- Transpose scenario: outWeight is ND direct copy (physical passthrough), keeps the same view shape/strides as the input weight, and format is `ACL_FORMAT_ND`
- Non-transpose scenario: outWeight format is `ACL_FORMAT_FRACTAL_NZ_C0_32`, storageShape is `{ceildiv(N, 32), ceildiv(K, 16), 16, 32}` (N block first, different from the K block first of MM_MX_A8W4 transpose NZ)
- weight is packed 4-bit (FLOAT4_E2M1), memory is allocated by numel/2 bytes; in non-transpose cases N must be an even number, and in transpose cases K must be an even number
- The T-CG data flow has no xScale semantics. xScaleDtype is fixedly passed as `ACL_DT_UNDEFINED`; kGroupSize is fixed to 32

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

// Device-side tensor holder: tensor and device memory are automatically released in reverse order of creation during destruction
class DeviceTensor {
public:
    // bytesPerElem=0.5 indicates 4-bit compact packing (FP4, two values per byte), memory is allocated by numel/2 bytes;
    // when hostData is non-empty, device memory is initialized with its actual content, otherwise zero-padded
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
    // A8F4 T-CG: x is fixed to FP8_E4M3FN; preprocess has no xScale semantics, xScaleDtype is fixedly passed as ACL_DT_UNDEFINED
    aclDataType xDtype = ACL_FLOAT8_E4M3FN;
    aclDataType xScaleDtype = ACL_DT_UNDEFINED;

    // 1. Obtain the workspace and executor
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

    // 2. Perform computation
    ret = aclnnWeightQuantPreprocess(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Preprocess failed, ret=" << ret << std::endl; return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "Synchronize failed" << std::endl; return ret);
    return ACL_SUCCESS;
}

// Byte-by-byte comparison with the expected buffer (ND direct copy weight / scale is physical passthrough, requiring bit-wise identity)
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

// NZ_C0_32 packed 4-bit physical layout validation (non-transpose N block first): storage is {ceildiv(N,32), ceildiv(K,16), 16, 32},
// nibble linear index p = ((n1 * kBlocks + k1) * 16 + k0) * 32 + n0, low nibble is even p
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

// Common input: logical weight {K,N} nibbles, non-transposed physical packing (along N, low nibble = even n)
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

// per-group FP16 scale: {ceildiv(K, kGroupSize), N}, contiguous
void MakeScaleFp16(int64_t g, int64_t n, std::vector<uint16_t>& scale)
{
    scale.resize(g * n);
    for (int64_t i = 0; i < g * n; i++) {
        scale[i] = FloatToFp16(0.5f + 0.5f * static_cast<float>(i % 4));
    }
}

// Scenario 1: MM_A8F4_TCG transpose (strict transpose of the last two dimensions stride [1, K] -> ND direct copy pass-through, out same as the input view shape/strides)
int TestA8F4TcgTransNd(aclrtStream stream)
{
    int64_t k = 64;
    int64_t n = 128;
    int64_t kGroupSize = 32; // In the T-CG scenario kGroupSize is fixed to 32
    int64_t g = CEIL_DIV(k, kGroupSize);

    std::vector<uint8_t> weightNibbles, weightPackedNonTrans;
    MakeWeight(k, n, weightNibbles, weightPackedNonTrans);

    // transposed weight: view {K, N} strides {1, K}, physical {N, K/2} packed along K (low nibble = even k), K must be an even number
    std::vector<uint8_t> weightPacked(k * n / 2, 0);
    for (int64_t nn = 0; nn < n; nn++) {
        for (int64_t kk = 0; kk + 1 < k; kk += 2) {
            weightPacked[(nn * k + kk) / 2] = (weightNibbles[(kk + 1) * n + nn] << 4) | weightNibbles[kk * n + nn];
        }
    }
    DeviceTensor weight({k, n}, {n, k}, {1, k}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5, weightPacked.data());
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    // weightScale: per-group 2-D {ceildiv(K, 32), N} (number of groups must be greater than 1), FP16
    std::vector<uint16_t> scale;
    MakeScaleFp16(g, n, scale);
    DeviceTensor weightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2, scale.data());
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: ND direct copy, view shape/strides/storageShape completely identical to the input weight (pure pass-through)
    DeviceTensor outWeight({k, n}, {n, k}, {1, k}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5);
    CHECK_RET(outWeight.IsValid(), return ACL_ERROR_FAILURE);

    DeviceTensor outWeightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2);
    CHECK_RET(outWeightScale.IsValid(), return ACL_ERROR_FAILURE);

    auto ret = RunPreprocess(weight.Get(), weightScale.Get(), kGroupSize, outWeight.Get(), outWeightScale.Get(),
                             stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "TestA8F4TcgTransNd failed" << std::endl; return ret);

    // ND direct copy is physical passthrough: outWeight/outWeightScale are byte-by-byte identical with the input buffer
    bool ok = VerifyBitWise("  outWeight(ND direct copy)", outWeight, weightPacked.data(), k * n / 2);
    ok = VerifyBitWise("  outWeightScale", outWeightScale, scale.data(), g * n * 2) && ok;
    CHECK_RET(ok, std::cout << "TestA8F4TcgTransNd verify failed" << std::endl; return ACL_ERROR_FAILURE);
    std::cout << "TestA8F4TcgTransNd success" << std::endl;
    return ACL_SUCCESS;
}

// Scenario 2: MM_A8F4_TCG non-transpose (contiguous [K, N] -> FRACTAL_NZ_C0_32 output, N block first, scale direct copy pass-through)
int TestA8F4TcgNonTransNz(aclrtStream stream)
{
    int64_t k = 64;
    int64_t n = 128;
    int64_t kGroupSize = 32;
    int64_t g = CEIL_DIV(k, kGroupSize);

    // weight: FLOAT4_E2M1, non-transpose contiguous [K, N]; the packed 4-bit packing dimension (N) must be an even number
    std::vector<uint8_t> weightNibbles, weightPacked;
    MakeWeight(k, n, weightNibbles, weightPacked);
    DeviceTensor weight({k, n}, {k, n}, {n, 1}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, 0.5, weightPacked.data());
    CHECK_RET(weight.IsValid(), return ACL_ERROR_FAILURE);

    std::vector<uint16_t> scale;
    MakeScaleFp16(g, n, scale);
    DeviceTensor weightScale({g, n}, {g, n}, {n, 1}, ACL_FLOAT16, ACL_FORMAT_ND, 2, scale.data());
    CHECK_RET(weightScale.IsValid(), return ACL_ERROR_FAILURE);

    // outWeight: viewShape same as weight; NZ_C0_32 non-transpose is N block first
    // {ceildiv(N, 32), ceildiv(K, 16), 16, 32} (different from the K block first of MX A8W4 transpose)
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
