#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "prepare_cann_env.sh"


class PrepareRepoCacheTest(unittest.TestCase):
    def test_existing_repositories_are_preserved(self):
        source = SCRIPT.read_text(encoding="utf-8")
        match = re.search(
            r"^create_spack_env_and_activate\(\) \{.*?^\}", source, re.M | re.S
        )
        self.assertIsNotNone(match, "create_spack_env_and_activate not found")
        function = match.group()
        for situation in (
            "valid",
            "empty",
            "partial",
            "missing",
            "unresolved",
            "custom",
        ):
            with (
                self.subTest(situation=situation),
                tempfile.TemporaryDirectory() as folder,
            ):
                root = Path(folder)
                cache = root / ".spack/package_repos"
                builtin = (
                    root / "custom-repo"
                    if situation == "custom"
                    else cache / "renamed-id"
                )
                other = cache / "other-repo/local-changes.txt"
                other.parent.mkdir(parents=True)
                other.write_text("keep", encoding="utf-8")
                if situation != "missing":
                    builtin.mkdir()
                if situation == "valid":
                    (builtin / "spack-repo-index.yaml").write_text(
                        "repo_index: {}", encoding="utf-8"
                    )
                if situation == "partial":
                    (builtin / "local-changes.txt").write_text("keep", encoding="utf-8")
                harness = root / "run.sh"
                harness.write_text(
                    'SPACK_INSTALL_DIR=$(cd "$(dirname "$0")" && pwd)\n'
                    'script_dir="$SPACK_INSTALL_DIR"\nENV_NAME=test-env\n'
                    + f'situation="{situation}"\n'
                    + "spack() {\n"
                    '  if [ "$1" = python ]; then\n'
                    '    [ "$situation" != unresolved ] || return 1\n'
                    '    if [ "$situation" = custom ]; then\n'
                    '      printf "%s\\n" "$SPACK_INSTALL_DIR/custom-repo"\n'
                    "    else\n"
                    '      printf "%s\\n" "$SPACK_INSTALL_DIR/.spack/package_repos/renamed-id"\n'
                    "    fi\n"
                    "  fi\n"
                    "}\n" + function + "\ncreate_spack_env_and_activate\n",
                    encoding="utf-8",
                )
                result = subprocess.run(
                    [os.environ.get("BASH", "bash"), str(harness)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual("keep", other.read_text(encoding="utf-8"))
                if situation == "valid":
                    self.assertTrue((builtin / "spack-repo-index.yaml").is_file())
                    self.assertEqual("", result.stderr)
                elif situation in ("empty", "custom"):
                    self.assertFalse(builtin.exists())
                elif situation == "partial":
                    self.assertEqual(
                        "keep",
                        (builtin / "local-changes.txt").read_text(encoding="utf-8"),
                    )
                    self.assertIn("无法移除", result.stderr)
                elif situation == "unresolved":
                    self.assertTrue(builtin.is_dir())
                    self.assertIn("无法解析", result.stderr)


if __name__ == "__main__":
    unittest.main()
