# ST 结果检查器的 Host 回归测试

从仓库根目录执行，仅需要 Python 标准库：

```bash
python3 -m unittest discover -s scripts/ci/tests -p test_ops_test_util.py -v
```

测试以临时 CSV 调用真实 `ops_test_util.py --action=check_precision` CLI，
检查返回值并确认输入字节保持不变。通过要求至少一个非空结果记录且每条
记录均有 `precision_status=PASS`；空结果、缺少精度字段的非空行、损坏的
引号结构均返回失败。物理空行仍被忽略，合法引号和跨行字段仍可使用。

覆盖 5 个方法、18 次 CLI 调用，不依赖 TTK、CANN SDK 或 NPU。
这验证结果检查逻辑，不代表实际算子 ST、硬件精度或性能测试已执行。
