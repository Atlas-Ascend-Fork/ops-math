# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""检查公共框架测试与真实插件的 CI 路由，不运行算子或设备。"""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "gen_ci_cmd", ROOT / "scripts/ci/gen_ci_cmd.py"
)
CI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CI)


class FrameworkRoutingTests(unittest.TestCase):
    def setUp(self):
        self.previous_directory = Path.cwd()
        os.chdir(ROOT)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(os.chdir, self.previous_directory)

    def commands(self, *paths):
        changed_files = Path(self.directory.name) / "changes.txt"
        changed_files.write_text("\n".join(paths) + "\n", encoding="utf-8")
        return CI.build_ut_commands(str(changed_files))

    def test_shared_tests_use_common_ophost(self):
        for filename in (
            "test_math_json_util_onnx_plugin.cpp",
            "test_runtime_contract_onnx_plugin.cpp",
        ):
            with self.subTest(filename=filename):
                commands = self.commands("common/tests/ut/framework/" + filename)
                self.assertEqual(len(commands), 1)
                self.assertIn("--ops=common", commands[0])
                self.assertIn("--ophost", commands[0])
                self.assertNotIn("--opkernel", commands[0])

    def test_real_common_plugin_keeps_operator_selection(self):
        for path in (
            "common/src/framework/concat_from_sequence_onnx_plugin.cpp",
            "common/tests/ut/framework/test_concat_from_sequence_onnx_plugin.cpp",
        ):
            with self.subTest(path=path):
                commands = self.commands(path)
                self.assertEqual(len(commands), 1)
                self.assertIn("--ops=concat_from_sequence", commands[0])
                self.assertIn("--ophost", commands[0])

    def test_shared_and_real_tests_merge_without_pseudo_operators(self):
        commands = self.commands(
            "common/tests/ut/framework/test_runtime_contract_onnx_plugin.cpp",
            "common/tests/ut/framework/test_math_json_util_onnx_plugin.cpp",
            "common/tests/ut/framework/test_sequence_onnx_plugin.cpp",
            "conversion/reshape/tests/ut/framework/test_reshape_onnx_plugin.cpp",
        )
        self.assertEqual(len(commands), 1)
        self.assertIn("--ops=common,reshape,sequence", commands[0])
        self.assertIn("--ophost", commands[0])


if __name__ == "__main__":
    unittest.main()
