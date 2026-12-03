#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------

"""Host CLI regression checks; run with unittest discover -s scripts/ci/tests."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "ops_test_util.py"
HEADER = "testcase,precision_status\n"


class PrecisionCsvTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix="cann precision csv ")
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name) / "result.csv"

    def check_cli(self, content, expected):
        self.path.write_text(content, encoding="utf-8")
        before = self.path.read_bytes()
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--action=check_precision",
                "--result_csv",
                str(self.path),
                "--op_name=is_finite",
                "--testcase_name=host_case",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertNotIn("Traceback", result.stderr)

    def test_no_precision_records_are_rejected(self):
        for content in (HEADER, HEADER + "\n\n", ""):
            with self.subTest(content=content):
                self.check_cli(content, 1)

    def test_missing_precision_field_is_not_skipped(self):
        for content in (
            HEADER + "missing\n",
            HEADER + "missing\nvalid,PASS\n",
            HEADER + "valid,PASS\nmissing\n",
        ):
            with self.subTest(content=content):
                self.check_cli(content, 1)

    def test_unclosed_quoted_pass_is_rejected(self):
        self.check_cli(HEADER + 'case,"PASS', 1)

    def test_valid_pass_csv_is_preserved(self):
        cases = (
            HEADER + "case,PASS\n",
            HEADER + '"case,with,commas","PASS"\n',
            HEADER + '"case\nwith newline",PASS\n',
            HEADER + "\ncase,PASS\n\nother,PASS\n\n",
            "precision_status,testcase\nPASS,case\n",
            "testcase,detail,precision_status\ncase,detail,PASS\n",
        )
        for content in cases:
            with self.subTest(content=content):
                self.check_cli(content, 0)

    def test_nonpass_status_and_missing_header_are_rejected(self):
        for status in ("FAIL", "SKIP", "pass", ""):
            with self.subTest(status=status):
                self.check_cli(HEADER + f"case,{status}\n", 1)
        self.check_cli("testcase,status\ncase,PASS\n", 1)


if __name__ == "__main__":
    unittest.main()
