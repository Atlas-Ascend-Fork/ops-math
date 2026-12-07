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


"""Host regressions for independent dynamic groups in binary metadata."""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "scripts/kernel/binary_script/gen_binary_info_config.py"
SPEC = importlib.util.spec_from_file_location("binary_info_config", SCRIPT)
GENERATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GENERATOR)


def parameter_layout(parameters):
    return [
        [(item["name"], item["index"]) for item in parameter]
        if isinstance(parameter, list)
        else (parameter["name"], parameter["index"])
        for parameter in parameters
    ]


class DynamicGroupTests(unittest.TestCase):
    def run_cli(self, inputs, outputs):
        # This wrapper models compiler output. Parameter descriptors come from
        # checked-in operator configurations; no compiler or NPU is executed.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "ascend910b/example"
            binary.mkdir(parents=True)
            (root / "config/ascend910b").mkdir(parents=True)
            metadata = {
                "binFileName": "Example_test",
                "binFileSuffix": ".o",
                "coreType": "AiCore",
                "supportInfo": {
                    "simplifiedKey": "test-key",
                    "inputs": inputs,
                    "outputs": outputs,
                },
            }
            (binary / "Example_test.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), str(root), "ascend910b"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                completed.returncode, 0, completed.stdout + completed.stderr
            )
            result = json.loads(
                (root / "config/ascend910b/binary_info_config.json").read_text()
            )
            self.assertEqual(
                result["Example"]["binaryList"][0]["simplifiedKey"], "test-key"
            )
            return result["Example"]["params"]

    def test_checked_in_multiple_dynamic_inputs(self):
        paths = sorted(ROOT.glob("math/mul_addn/op_host/config/*/*binary.json"))
        paths += sorted(ROOT.glob("conversion/dynamic_stitch/op_host/config/*/*.json"))
        self.assertTrue(paths)
        for path in paths:
            contents = json.loads(path.read_text())
            for index, variant in enumerate(contents["op_list"]):
                with self.subTest(path=str(path.relative_to(ROOT)), variant=index):
                    parameters = self.run_cli(variant["inputs"], variant["outputs"])
                    self.assertEqual(
                        parameter_layout(parameters["inputs"]),
                        parameter_layout(variant["inputs"]),
                    )
                    self.assertEqual(
                        parameter_layout(parameters["outputs"]),
                        parameter_layout(variant["outputs"]),
                    )

    def test_multiple_dynamic_outputs(self):
        variant = self.mul_addn_variant()
        outputs = copy.deepcopy(variant["inputs"])
        for index, group in enumerate(outputs):
            group[0]["name"] = f"output{index}"
        with self.subTest(layout="multiple outputs"):
            parameters = self.run_cli(variant["outputs"], outputs)
            self.assertEqual(
                parameter_layout(parameters["outputs"]), parameter_layout(outputs)
            )

    def test_mixed_required_and_dynamic_inputs(self):
        variant = self.mul_addn_variant()
        for ordering in ("required first", "required between"):
            inputs = copy.deepcopy(variant["inputs"])
            required = copy.deepcopy(variant["outputs"][0])
            inputs.insert(0 if ordering == "required first" else 1, required)
            with self.subTest(ordering=ordering):
                parameters = self.run_cli(inputs, variant["outputs"])
                self.assertEqual(
                    parameter_layout(parameters["inputs"]), parameter_layout(inputs)
                )

    def test_dynamic_groups_do_not_share_storage(self):
        variant = self.mul_addn_variant()
        parameters = GENERATOR.gen_inputs_or_outputs_config(
            "MulAddn", variant["inputs"]
        )
        with self.subTest(check="independent group mutation"):
            second = copy.deepcopy(parameters[1])
            parameters[0].append({"name": "additional instance"})
            self.assertEqual(parameters[1], second)

    def test_single_dynamic_group_controls(self):
        paths = [
            "conversion/chunk_cat/op_host/config/ascend950/chunk_cat_binary.json",
            "conversion/dynamic_partition/op_host/config/ascend950/dynamic_partition_binary.json",
        ]
        for path in paths:
            variant = json.loads((ROOT / path).read_text())["op_list"][0]
            with self.subTest(path=path):
                parameters = self.run_cli(variant["inputs"], variant["outputs"])
                self.assertEqual(
                    parameter_layout(parameters["inputs"]),
                    parameter_layout(variant["inputs"]),
                )
                self.assertEqual(
                    parameter_layout(parameters["outputs"]),
                    parameter_layout(variant["outputs"]),
                )

    @staticmethod
    def mul_addn_variant():
        path = ROOT / "math/mul_addn/op_host/config/ascend910_93/mul_addn_binary.json"
        return json.loads(path.read_text())["op_list"][0]


if __name__ == "__main__":
    unittest.main()
