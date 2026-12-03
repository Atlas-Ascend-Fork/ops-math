# Copyright (c) 2026 lilong555.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CI 测试命令生成器的回归测试。"""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.ci import gen_ci_cmd


SCRIPT_PATH = Path(gen_ci_cmd.__file__).resolve()
DEFAULT_UT_TYPES = ("opapi", "opgraph", "ophost", "opkernel")


class TestBuildUtCommands(unittest.TestCase):
    def setUp(self):
        temporary_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_dir.cleanup)
        self.root = Path(temporary_dir.name)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)

    def write_changes(self, paths):
        for relative_path in paths:
            path = self.root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        changes = self.root / "changes.txt"
        changes.write_text("\n".join(paths) + "\n", encoding="utf-8")
        return str(changes)

    def default_commands(self, op, experimental=False, cann_3rd_lib_path=None):
        return [
            gen_ci_cmd.make_merged_command(
                op, ut, "ascend910b", cann_3rd_lib_path, experimental
            )
            for ut in DEFAULT_UT_TYPES
        ]

    def test_cmake_changes_use_default_ut_types(self):
        for category, op in (
            ("math", "add"),
            ("conversion", "cast"),
            ("random", "drop_out_v3"),
        ):
            with self.subTest(category=category):
                changes = self.write_changes([f"{category}/{op}/CMakeLists.txt"])
                self.assertEqual(
                    gen_ci_cmd.build_ut_commands(changes), self.default_commands(op)
                )

    def test_operator_header_changes_use_default_ut_types(self):
        changes = self.write_changes(["math/add/add.h"])
        self.assertEqual(
            gen_ci_cmd.build_ut_commands(changes), self.default_commands("add")
        )

    def test_experimental_cmake_changes_use_default_ut_types(self):
        changes = self.write_changes(["experimental/math/acos/CMakeLists.txt"])
        self.assertEqual(
            gen_ci_cmd.build_ut_commands(changes, experimental=True),
            self.default_commands("acos", experimental=True),
        )

    def test_mixed_changes_keep_each_operator_in_its_test_groups(self):
        changes = self.write_changes(
            ["math/add/CMakeLists.txt", "math/mul/op_host/mul_tiling.cpp"]
        )
        expected = [
            gen_ci_cmd.make_merged_command(
                "add,mul" if ut == "ophost" else "add", ut, "ascend910b"
            )
            for ut in DEFAULT_UT_TYPES
        ]
        self.assertEqual(gen_ci_cmd.build_ut_commands(changes), expected)

    def test_recognized_module_changes_remain_targeted(self):
        for directory, ut in (
            ("op_api", "opapi"),
            ("op_graph", "opgraph"),
            ("op_host", "ophost"),
            ("op_kernel", "opkernel"),
        ):
            with self.subTest(directory=directory):
                changes = self.write_changes([f"math/add/{directory}/add.cpp"])
                self.assertEqual(
                    gen_ci_cmd.build_ut_commands(changes),
                    [gen_ci_cmd.make_merged_command("add", ut, "ascend910b")],
                )

    def test_cmake_with_known_module_keeps_detected_types(self):
        changes = self.write_changes(
            ["math/add/CMakeLists.txt", "math/add/op_host/add_tiling.cpp"]
        )
        self.assertEqual(
            gen_ci_cmd.build_ut_commands(changes),
            [gen_ci_cmd.make_merged_command("add", "ophost", "ascend910b")],
        )

    def test_common_onnx_changes_remain_host_only(self):
        for path in (
            "common/src/framework/add_onnx_plugin.cpp",
            "common/tests/ut/framework/test_add_onnx_plugin.cpp",
        ):
            with self.subTest(path=path):
                changes = self.write_changes([path])
                self.assertEqual(
                    gen_ci_cmd.build_ut_commands(changes),
                    [gen_ci_cmd.make_merged_command("add", "ophost", "ascend910b")],
                )

    def test_arch35_changes_keep_soc_split(self):
        changes = self.write_changes(
            [
                "math/add/op_host/arch35/add_tiling.cpp",
                "math/add/op_api/aclnn_add.cpp",
            ]
        )
        self.assertEqual(
            gen_ci_cmd.build_ut_commands(changes),
            [
                gen_ci_cmd.make_merged_command("add", "opapi", "ascend910b"),
                gen_ci_cmd.make_merged_command("add", "ophost", "ascend910b"),
                gen_ci_cmd.make_merged_command("add", "ophost", "ascend950"),
            ],
        )

    def test_mixed_changes_do_not_spread_soc_to_other_operators(self):
        changes = self.write_changes(
            ["math/add/CMakeLists.txt", "math/mul/op_kernel/arch35/mul.cpp"]
        )
        expected = [
            gen_ci_cmd.make_merged_command(
                "add,mul" if ut == "opkernel" else "add", ut, "ascend910b"
            )
            for ut in DEFAULT_UT_TYPES
        ]
        expected.append(gen_ci_cmd.make_merged_command("mul", "opkernel", "ascend950"))
        self.assertEqual(gen_ci_cmd.build_ut_commands(changes), expected)

    def test_third_party_path_is_preserved_as_one_argument(self):
        changes = self.write_changes(["math/add/CMakeLists.txt"])
        third_party_path = "/tmp/cann third party"
        commands = gen_ci_cmd.build_ut_commands(
            changes, cann_3rd_lib_path=third_party_path
        )
        self.assertEqual(
            commands,
            self.default_commands("add", cann_3rd_lib_path=third_party_path),
        )

    def test_empty_and_documentation_changes_keep_default_operator(self):
        for experimental, op in ((False, "is_finite"), (True, "acos")):
            for paths in ([], ["math/add/README.md"]):
                with self.subTest(experimental=experimental, paths=paths):
                    changes = self.write_changes(paths)
                    self.assertEqual(
                        gen_ci_cmd.build_ut_commands(changes, experimental),
                        [
                            gen_ci_cmd.make_command(
                                op,
                                set(DEFAULT_UT_TYPES),
                                "ascend910b",
                                is_experimental=experimental,
                            )
                        ],
                    )

    def test_cli_generates_commands_for_cmake_changes(self):
        changes = self.write_changes(["math/add/CMakeLists.txt"])
        result = subprocess.run(
            [sys.executable, "-B", str(SCRIPT_PATH), "-f", changes],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("生成 4 条命令:", result.stdout)
        for ut in DEFAULT_UT_TYPES:
            self.assertIn(f"--ops=add --{ut} --soc=ascend910b", result.stdout)


if __name__ == "__main__":
    unittest.main()
