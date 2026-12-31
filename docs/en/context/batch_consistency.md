# Batch Consistency

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-16T12:19:02.587Z pushedAt=2026-12-17T06:38:03.179Z nl=2 -->

This document describes the definition and configuration precautions of the Batch consistency algorithm, and explains how to enable Batch consistency calculation through the aclnn API and PyTorch API. It applies to developers and debugging personnel who need to ensure that the results of multiple runs of an operator are bit-by-bit consistent.

## Introduction

During application development, to pursue higher performance, some operators may produce calculation result deviations for the same Token in scenarios with different batch sizes or different positions within the same batch.
Currently, for some operators under the same runtime environment conditions, you can configure the calculation process to use the Batch consistency algorithm, so that the calculation results remain completely consistent regardless of how the inputs are combined.
**Batch consistency algorithm**: For a given Token, the output result must be bit-by-bit completely consistent, regardless of the Token's position within the batch, the batch size, or which other Tokens are batched together with it.

## Note

- Generally, it is recommended not to enable Batch consistency, because enabling Batch consistency computation for an operator causes some performance degradation, and therefore the single-run performance of the model may decrease. However, in use cases such as experiments, debugging, and regression testing, where multiple runs must produce the same results for problem locating and algorithm testing, Batch consistency computation improves efficiency.

- The current configuration is a process-level switch configuration.

- **Version constraints**: TorchNPU 26.2.0 or later and CANN 9.2.0 or later.

## Instructions

Currently, the mainstream calling methods for CANN operators are the aclnn API or the PyTorch API (torch_npu). Some operator APIs default to a Batch consistency implementation, while some operator APIs default to a non-Batch consistency implementation. For operators with a non-Batch consistency implementation, some can be manually configured for Batch consistency.

- **Calling the aclnn API**

  In this use case, enable Batch consistency through the "Runtime Configuration>aclrtSetSysParamOpt" API (process-level) in [*Runtime API*](https://hiascend.com/en/document/redirect/CannCommunityRuntimeApi). Specifically, set `ACL_OPT_DETERMINISTIC=3` to enable Batch consistency calculation.

- **Calling the PyTorch API**

  In this use case, enable Batch consistency calculation through the `torch_npu.npu.set_deterministic_level` API in [*TorchNPU Custom APIs*](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/overview.md).

For operator APIs of different frameworks, refer to the specific aclnn API or PyTorch API documentation for the default Batch consistency computation implementation strategy.
