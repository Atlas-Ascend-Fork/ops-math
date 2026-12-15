# SelectV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：根据条件张量condition选取then或else中对应元素并返回（支持广播），兼容TensorFlow的SelectV2算子。
- 计算公式：

$$
result_i=\begin{cases}
  then_i, & \text{if condition}_i \\
  else_i, & \text{otherwise}
\end{cases}
$$

- 示例：
  - 若condition=[True, False]，then=[1, 2]，else=[3, 4]，计算结果为[1, 4]。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述                                       | 数据类型                           | 数据格式 |
| :--- | :--- | :----------------------------------------- | :--------------------------------- | :------- |
| condition | 输入 | 条件张量，公式中的condition_i，为真时选取then中对应元素。 | BOOL | ND |
| then | 输入 | 条件为真时选取的输入，公式中的then_i，shape与condition、else满足广播关系。 | UINT8、INT8、INT32、INT64、FLOAT、FLOAT16、BFLOAT16、FLOAT8_E4M3FN、FLOAT8_E5M2 | ND |
| else | 输入 | 条件为假时选取的输入，公式中的else_i，数据类型与then保持一致，shape与condition、then满足广播关系。 | UINT8、INT8、INT32、INT64、FLOAT、FLOAT16、BFLOAT16、FLOAT8_E4M3FN、FLOAT8_E5M2 | ND |
| result | 输出 | 输出张量，公式中的result_i，shape为condition、then、else广播后的shape，数据类型与then保持一致。 | UINT8、INT8、INT32、INT64、FLOAT、FLOAT16、BFLOAT16、FLOAT8_E4M3FN、FLOAT8_E5M2 | ND |

- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>、<term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：不支持FLOAT8_E4M3FN、FLOAT8_E5M2。

## 约束说明

- 数据类型为FLOAT8_E4M3FN、FLOAT8_E5M2时，then、else、result须为同一种FLOAT8，不支持与其他数据类型混合。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn API | [test_aclnn_s_where](../select/examples/test_aclnn_s_where.cpp) | 通过[aclnnSWhere](../select/docs/aclnnSWhere.md)接口方式调用SelectV2算子，接口由select目录交付。 |
| GE图模式 | [test_geir_select_v2](./examples/test_geir_select_v2.cpp) | 通过[算子IR](./op_graph/select_v2_proto.h)构图方式调用SelectV2算子，参见[算子调用](../../docs/zh/invocation/quick_op_invocation.md)完成编译和验证。默认dtype为double（触发AICPU）；传入 `fp8e4m3fn` / `fp8e5m2` 时以FLOAT8数据类型构图。 |
