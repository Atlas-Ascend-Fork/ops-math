# Bincount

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

- 算子功能：计算非负整数数组中每个数的频率。minlength为输出tensor的最小size；当weights为空指针时，self中的self[i]每出现一次，则其频率加1，当weights不为空时，self[i]每出现一次，其频率加weights[i]，最后存放到out中下标为self[i]的位置；因此out大小为(self的最大值+1)与minlength中的最大值。

- 计算公式：

  如果n是self在位置i上的值，如果指定了weights，则

  $$
  out[self_i] = out[self_i] + weights_i
  $$

  否则：

  $$
  out[self_i] = out[self_i] + 1
  $$

## 参数说明

<table style="table-layout: fixed; width: 910px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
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
      <td>array</td>
      <td>输入</td>
      <td>输入tensor，公式中的self_i。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>size</td>
      <td>输入</td>
      <td>指定输出tensor最小长度。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weights</td>
      <td>输入</td>
      <td>输入tensor的权重，公式中的weights_i。</td>
      <td>FLOAT、INT32</td>
      <td>ND</td>
     </tr>
     <tr>
      <td>bins</td>
      <td>输出</td>
      <td>输出tensor，公式中的out_i。</td>
      <td>与weights一致</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入size的值必须大于或等于输入array的最大值+1
- 输出bins的长度与size的值必须相等
- 输入array的每个元素取值必须落在[0, 输出长度)区间内，该约束由调用方保证
- 输出bins的长度不得超过2147483647
- 空Tensor：array为空且bins非空时，bins各元素置0；array和bins均为空时，不执行计算

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn API | [test_aclnn_bincount](./examples/test_aclnn_bincount.cpp) | 通过[aclnnBincount](./docs/aclnnBincount.md)接口方式调用Bincount算子。 |
| GE图模式 | - | 通过[算子IR](./op_graph/bincount_proto.h)构图方式调用Bincount算子。 |

另提供TensorFlow图解析插件（[bincount_tf_plugin](./framework/bincount_tf_plugin.cpp)），
用于将TensorFlow图中的Bincount节点映射为本算子IR。
