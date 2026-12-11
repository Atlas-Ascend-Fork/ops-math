#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set -eu

script_dir=$(cd "$(dirname "$0")/.." && pwd)
source "$script_dir/get_threadnum_with_op.sh"
sample_dir=$(mktemp -d)
sample="$sample_dir/config with spaces.json"
trap 'rm -f "$sample"; rmdir "$sample_dir"' EXIT

cat() {
  if [[ "${1:-}" == /proc/cpuinfo ]]; then
    for ((i=0; i<simulated_cores; i++)); do printf 'processor : %s\n' "$i"; done
  else
    command cat "$@"
  fi
}

printf '{"op_list":[\n' > "$sample"
for ((j=0; j<300; j++)); do
  if ((j > 0)); then printf ',\n' >> "$sample"; fi
  printf '{"bin_filename": "bin%s"}' "$j" >> "$sample"
done
printf '\n]}\n' >> "$sample"
for simulated_cores in 1 255 256 257 512; do
  [[ "$(get_thread_num)" -eq "$simulated_cores" ]]
  expected=$simulated_cores
  if ((expected > 300)); then expected=300; fi
  [[ "$(get_thread_num_with_json_config "$sample")" -eq "$expected" ]]
done

printf '{"op_list":[{"bin_filename":"only"}]}\n' > "$sample"
simulated_cores=256
[[ "$(get_thread_num_with_json_config "$sample")" -eq 1 ]]
echo 'thread count tests passed'
