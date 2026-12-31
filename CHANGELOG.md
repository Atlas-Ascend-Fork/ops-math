# CHANGELOG

> 本文档记录各版本的主要变更，正式版按版本号倒序排列。

## 正式版

| 源码标签 | 主要变更 | 版本说明 |
| --- | --- | --- |
| [v9.2.5](https://gitcode.com/cann/ops-math/tags/v9.2.5) | 与v9.2.3使用相同的ops-math源码。 | [CANN 9.2.5](https://gitcode.com/cann/release-management/blob/master/9.2.5/release-notes.md) |
| [v9.2.3](https://gitcode.com/cann/ops-math/tags/v9.2.3) | 明确了`aclnnTopk`和`aclnnTopkV2`在`sorted = false`时不保证输出顺序。 | [CANN 9.2.3](https://gitcode.com/cann/release-management/blob/master/9.2.3/release-notes.md) |
| [v9.2.2](https://gitcode.com/cann/ops-math/tags/v9.2.2) | 修复了SplitD仅推导第一个动态输出的数据类型的问题。 | [CANN 9.2.2](https://gitcode.com/cann/release-management/blob/master/9.2.2/release-notes.md) |
| [v9.2.1](https://gitcode.com/cann/ops-math/tags/v9.2.1) | 修复了Atlas A2和Atlas A3系列产品上CdistGrad在边界场景下的精度问题。 | [CANN 9.2.1](https://gitcode.com/cann/release-management/blob/master/9.2.1/release-notes.md) |
| [v9.2.0](https://gitcode.com/cann/ops-math/tags/v9.2.0) | 新增MatrixSetDiagV2算子和`aclnnDropoutV3Grad`接口。 | [CANN 9.2.0](https://gitcode.com/cann/release-management/blob/master/9.2.0/release-notes.md) |
| [v9.1.1](https://gitcode.com/cann/ops-math/tags/v9.1.1) | 补充了`aclnnInplaceUniformTensor`对`seedTensor`和`offsetTensor`的数据类型校验。 | [CANN 9.1.1](https://gitcode.com/cann/release-management/blob/master/9.1.1/release-notes.md) |
| [v9.1.0](https://gitcode.com/cann/ops-math/tags/v9.1.0) | Diag和PadV2算子支持Ascend 950PR和Ascend 950DT。 | [CANN 9.1.0](https://gitcode.com/cann/release-management/blob/master/9.1.0/release-notes.md) |
| [v9.0.1](https://gitcode.com/cann/ops-math/tags/v9.0.1) | 修复了构建时图算子原型未编入动态库的问题。 | [CANN 9.0.1](https://gitcode.com/cann/release-management/blob/master/9.0.1/release-notes.md) |
| [v9.0.0](https://gitcode.com/cann/ops-math/tags/v9.0.0) | 优化了`aclnnMul`等接口对非连续输入的处理。 | [CANN 9.0.0](https://gitcode.com/cann/release-management/blob/master/9.0.0/release-notes.md) |
| [v8.5.0](https://gitcode.com/cann/ops-math/tags/v8.5.0) | 新增快速入门指南和AsStrided图模式调用样例。 | [CANN 8.5.0](https://gitcode.com/cann/release-management/blob/master/8.5.0/release-notes.md) |

## 测试版说明

各测试版的变更请参见[CANN版本记录](https://gitcode.com/cann/release-management)。9.3.0系列已提供[CANN 9.3.0-beta.2](https://gitcode.com/cann/release-management/blob/master/9.3.0-beta.2/release-notes.md)和[CANN 9.3.0-beta.1](https://gitcode.com/cann/release-management/blob/master/9.3.0-beta.1/release-notes.md)的版本说明。

## v8.5.0-beta.1

发布日期：2025-12-30

ops-math首个Beta版本v8.5.0-beta.1现已发布。
本版本引入了多项新增特性、问题修复及性能改进，目前仍处于测试阶段。
我们诚挚欢迎社区反馈，以进一步提升ops-math的稳定性和功能完备性。
使用方式请参阅[官方文档](https://gitcode.com/cann/ops-math/blob/master/README.md)。

### 🔗 版本地址

[CANN 8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/)

```text
版本目录说明如下：
├── aarch64                 # CPU为ARM类型
│   ├── ops                  # ops算子包目录，用于归档算子子包
│   ├── ...
├── x86_64                   # CPU为X86类型
│   ├── ops                  # ops算子包目录，用于归档算子子包
│   ├── ...
```

### 📌 版本配套

**ops-math子包及相关组件与CANN版本配套关系**

| CANN子包版本 | 版本源码标签   | 配套CANN版本|
|--|--|--|
| [cann-ops-math   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/ops-math/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-ops-nn   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/ops-nn/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-ops-cv   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/ops-cv/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-ops-transformer   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/ops-transformer/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-hccl   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/hccl/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-hixl   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/hixl/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |

### 🚀 关键特性

-【工程能力】math类onnx算子插件支持。([#431](https://gitcode.com/cann/ops-math/pull/431))
-【算子实现】在多个类别中新支持算子concat([#573](https://gitcode.com/cann/ops-math/pull/573))、lerp([#519](https://gitcode.com/cann/ops-math/pull/519))、
drop_out_v3([#539](https://gitcode.com/cann/ops-math/pull/539))等。
-【资料优化】新增快速入门指南，优化贡献指南中新算子贡献流程。([#472](https://gitcode.com/cann/ops-math/pull/472))
-【易用性提升】kernel编译流程优化，开启info级别日志打屏。([#326](https://gitcode.com/cann/ops-math/pull/326))

### 🐛 问题修复

- tile算子aclnn接口与算子原型不符，内置算子调用失败。([Issue239](https://gitcode.com/cann/ops-math/issues/239))
- experimental目录算子使用代码仓自带op_api执行时报错。([Issue143](https://gitcode.com/cann/ops-math/issues/143))
- 算子部署路径与指定vendor_name不一致。([Issue86](https://gitcode.com/cann/ops-math/issues/86))
- 算子配置文件及文件夹无法自动创建。([Issue82](https://gitcode.com/cann/ops-math/issues/82))
