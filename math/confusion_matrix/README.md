# ConfusionMatrix

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    √     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：计算分类任务的混淆矩阵。给定真实标签labels和预测标签predictions，统计每个(label, prediction)对的出现次数，生成num_classes×num_classes的矩阵。当weights不为空时，每次匹配的贡献为对应的权重值而非1。

- 计算公式：

  如果指定了weights，则：

  $$
  y[labels_i, predictions_i] = y[labels_i, predictions_i] + weights_i
  $$

  否则：

  $$
  y[labels_i, predictions_i] = y[labels_i, predictions_i] + 1
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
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
      <td>labels</td>
      <td>输入</td>
      <td>真实标签，1维tensor，取值范围[0, num_classes)。</td>
      <td>INT8、INT32、UINT8、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>predictions</td>
      <td>输入</td>
      <td>预测标签，1维tensor，shape与labels一致，dtype可与labels不同。</td>
      <td>INT8、INT32、UINT8、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weights</td>
      <td>输入</td>
      <td>每个样本的权重，可为空。shape与labels一致；非空时dtype必须与输出y的dtype一致（即与dtype属性相同）。</td>
      <td>FLOAT、FLOAT16、INT32、INT8、UINT8</td>
      <td>ND</td>
     </tr>
     <tr>
      <td>num_classes</td>
      <td>属性</td>
      <td>类别数量，取值范围[1, 4096]。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>属性</td>
      <td>输出tensor的数据类型。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>混淆矩阵，shape为[num_classes, num_classes]。</td>
      <td>FLOAT、FLOAT16、INT32、INT8、UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- labels和predictions的shape必须一致。
- labels和predictions的dtype相互独立（与TensorFlow语义一致，内部各自转换为整型索引）。当前预编译kernel覆盖labels与predictions同dtype、weights与输出同dtype的25种组合。
- weights不为空时，其shape必须与labels一致，且dtype必须与输出y的dtype（即dtype属性）一致。
- labels和predictions中的值必须在[0, num_classes)范围内；越界样本按TensorFlow语义安全丢弃（不参与累加，不报错）。
- num_classes取值范围为[1, 4096]。
- labels和predictions为1维tensor，支持的数据类型为FLOAT、FLOAT16、INT32、INT8、UINT8。
- 精度约束：输出为FLOAT16时，计数在fp16整数精确表示范围（≤2048）内为精确值；单桶计数超出该范围后存在精度损失（累加在输出精度上进行），大计数场景建议使用float32或int32输出。
- FLOAT16验收口径：单桶计数 ≤ 2048的用例按逐位/容差比对；计数 > 2048的用例不以高精度golden为真值判精度（与声明行为一致），仅用于功能连通验证或改用FLOAT32/INT32输出比对。labels/predictions以FLOAT16承载时，取值不得超过2047（fp16可精确表示的整数上界），否则舍入后可能等于num_classes而越界。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|--------|------|
| 图模式调用 | [test_geir_confusion_matrix](./examples/test_geir_confusion_matrix.cpp) | 通过[算子IR](./op_graph/confusion_matrix_proto.h)构图方式调用ConfusionMatrix算子。 |
