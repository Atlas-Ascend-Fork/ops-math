# ASliceConcatV2FusionPass

## 融合模式

### 融合模式一

将ConcatV2和两个Slice从图中删除，并将ConcatV2的两个数据输入直连到对应Slice的下游节点（以该Slice的输出作为输入的节点）。该融合模式识别"先拼后拆"的冗余结构：ConcatV2将x0和x1沿某一维度拼接后，两个Slice又将其拆分回原始输入。如下图所示。

**场景一**：x0和x1经ConcatV2拼接后，Slice0切出头部区域（offsets全零），Slice1切出尾部区域，两个Slice的输出分别对应x0和x1的原始数据。

![](../../../docs/zh/figures/ASliceConcatV2FusionPass_1.png)

**场景二**：两个Slice与ConcatV2的连接顺序反转。Slice的连接顺序不影响融合结果，融合规则通过offsets值判定头部/尾部对应关系，而非两个Slice在图中的排列顺序。

![](../../../docs/zh/figures/ASliceConcatV2FusionPass_2.png)

## 使用约束

- ConcatV2的`concat_dim`输入必须为常量（编译期可求值）。
- ConcatV2的输出必须同时作为2个不同`Slice`算子的输入。
- 两个Slice的`offsets`和`size`输入必须为常量张量。
- 两个Slice中必须恰好一个的`offsets`全零（头部Slice，对应ConcatV2输入0），另一个的`offsets`不全零（尾部Slice，对应ConcatV2输入1）。
- 头部Slice的输出shape必须与ConcatV2输入0的shape一致。
- 尾部Slice的输出shape必须与ConcatV2输入1的shape一致。
- 尾部Slice的`offsets`与输出shape逐维相加后必须等于ConcatV2的输出shape（尾部恰好补到拼接结果的末尾）。

## 支持的型号

<!-- npu="960" id2 -->
Ascend 960DT系列产品
<!-- end id2 -->
<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
