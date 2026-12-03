# Host regression tests for the ST result checker

Run from the repository root using the Python standard library:

```bash
python3 -m unittest discover -s scripts/ci/tests -p test_ops_test_util.py -v
```

The tests invoke the real `ops_test_util.py --action=check_precision` CLI with
temporary CSV files and check its exit code and unchanged input bytes. Success
requires at least one nonempty result record and `precision_status=PASS` in
every record. Empty results, nonempty rows missing the precision field, and
broken quoting fail. Physical blank lines and valid quoted or multiline fields
remain supported.

The 5 methods make 18 CLI calls without TTK, the CANN SDK, or an NPU. They verify
the result checker; they do not run operator ST or hardware precision/performance
tests.
