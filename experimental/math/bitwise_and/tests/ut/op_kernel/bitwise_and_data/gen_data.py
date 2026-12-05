# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
from pathlib import Path

import numpy as np


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip("(").strip(")")
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)


def gen_data_and_golden(shape_str, d_type="int16"):
    d_type_dict = {"int16": np.int16, "uint16": np.uint16, "int32": np.int32}
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)

    input_x1 = np.random.randint(-5, 5, shape).astype(np_type)
    input_x2 = np.random.randint(-5, 5, shape).astype(np_type)

    golden = np.bitwise_and(input_x1, input_x2).astype(np_type)

    outputs = (
        (input_x1, f"{d_type}_input_t1_bitwise_and.bin"),
        (input_x2, f"{d_type}_input_t2_bitwise_and.bin"),
        (golden, f"{d_type}_golden_t_bitwiese_and.bin"),
    )
    for values, filename in outputs:
        output = Path(filename)
        output.unlink(missing_ok=True)
        with output.open("xb") as stream:
            values.tofile(stream)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    gen_data_and_golden(sys.argv[1], sys.argv[2])
