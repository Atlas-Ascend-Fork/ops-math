#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

SCRIPT_NAME_OF_GEN_OPCINFO="gen_opcinfo_for_socversion.sh"
IMPL_FILE_NAME="all_ops_impl_mode.ini"
FILE_NAME="$(basename $0)"

source get_threadnum_with_op.sh
source build_env.sh

function get_kernel_option_config_file() {
  if [ $# -ne 2 ]; then
    echo "error invalid param number:$#, must be 2" >&2
    return 1
  fi
  local workdir="$1"
  local soc_version_lower="$2"
  local topdir=$(readlink -f ${workdir}/../../..)
  local binary_config_dir=${topdir}/build/tbe/config

  local primary_pattern="${binary_config_dir}/kernel-options-${soc_version_lower}.ini"
  if [ -f "${primary_pattern}" ]; then
    echo "${primary_pattern}"
    return 0
  fi
}

function get_simplified_key_config_file() {
  if [ $# -ne 4 ]; then
    echo "error invalid param number:$#, must be 4" >&2
    return 1
  fi
  local workdir="$1"
  local op_type="$2"
  local op_file_name="$3"
  local soc_version_lower="$4"
  local topdir=$(readlink -f ${workdir}/../../..)
  local binary_config_dir=${topdir}/build/tbe/config #build dir

  # 检查并处理以 "_apt" 结尾的 op_file_name
  if [[ "$op_file_name" == *_apt ]]; then
    op_file_name="${op_file_name%_apt}"
  fi

  # 优先级1： 搜索build/tbe/config路径，后缀simplified_key.ini
  local primary_pattern="${binary_config_dir}/${soc_version_lower}/${op_file_name}/${op_file_name}_simplified_key.ini"
  if [ -f "${primary_pattern}" ]; then
    echo "${primary_pattern}"
    return 0
  fi
  # 优先级2： 搜索math/{op_file_name}/op_host/config路径，后缀simplified_key.ini
  local simplified_key_config_file=""
  for item in ${OP_CATEGORY_LIST}; do
    local cmd="find ${topdir}/${item} -name ${op_file_name}_simplified_key.ini | grep -w ${soc_version_lower}"
    simplified_key_config_file=$(bash -c "${cmd}")
    if [ ! -z "${simplified_key_config_file}" ]; then
      echo "${simplified_key_config_file[0]}"
      return 0
    fi
  done
  echo "$simplified_key_config_file"
  return 0
}

main() {
  echo "[INFO]execute file: $0"
  if [ $# -lt 9 ]; then
    echo "[ERROR]input error"
    echo "[ERROR]bash $0 {op_type} {soc_version} {output_path} {enable_mssanitizer} {enable_debug} {enable_oom} {enable_dump_cce} bisheng_flags={bisheng_flags} kernel_template_input={kernel_template_input}"
    exit 1
  fi

  local workdir=$(
    cd $(dirname $0)
    pwd
  )
  local topdir=$(readlink -f ${workdir}/../../..)
  local binary_param_dir=${topdir}/build/tbe
  local op_type=$1
  local soc_version=$2
  local soc_version_lower=${soc_version,,}
  local output_path=$3
  local enable_mssanitizer=$4
  local enable_debug=$5
  local enable_oom=$6
  local enable_dump_cce=$7
  local bisheng_flags="${8#*=}"
  local kernel_template_input="${9#*=}"
  local task_path=${output_path}/opc_cmd/
  local is_need_gen_opc_info=TRUE
  local python_arg=${HI_PYTHON}
  if [ "${python_arg}" = "" ]; then
    python_arg="python3"
  fi
  test -d "$task_path/" || mkdir -p $task_path/
  local lock_file="$output_path/.$soc_version.cleaned.lock"
  if [[ ! -f "$lock_file" ]]; then
    rm -f $task_path/*.sh
    touch "$lock_file" || {
      echo "[WARNING] Failed to create lock file"
    }
  fi
  local binary_temp_conf_dir=${binary_param_dir}/temp
  if [ ! -d ${binary_temp_conf_dir} ]; then
    mkdir -p "${binary_temp_conf_dir}"
  fi
  local opc_info_csv="${binary_temp_conf_dir}/_${soc_version_lower}_tmp.csv"

  # 拆模板分组规格前置校验: ASCEND_KERNEL_GROUPS 中每个算子键都必须能在 opc info csv 中找到,
  # 否则该分组规格会被静默忽略(整算子不拆), 导致各机器任务分配失衡, 因此直接报错退出。
  # csv 三列分别为 op_type / python 文件名 / op 名, 三者任一命中即视为存在;
  # 文件名匹配兼容 xxx_apt.py 变体(\r 去除是为兼容 Windows 换行)。
  if [[ -n "${ASCEND_KERNEL_GROUPS}" && -f "${opc_info_csv}" ]]; then
    for _kg_entry in ${ASCEND_KERNEL_GROUPS//;/ }; do
      _kg_key="${_kg_entry%%=*}"
      if ! awk -F',' -v k="${_kg_key}" '
            {sub(/\r$/, "", $3)}
            $1 == k {found = 1}
            $2 ~ ("(^|/)" k "(_apt)?\\.py$") {found = 1}
            $3 == k {found = 1}
            END {exit(found ? 0 : 1)}' "${opc_info_csv}"; then
        echo "[ERROR] op:${_kg_key} is specified in ASCEND_KERNEL_GROUPS but not found in ${opc_info_csv}, will ignore"
        exit 1
      fi
    done
  fi
  # step0: gen task
  opc_task_cmd_file="${task_path}/${OPC_TASK_NAME}"
  out_task_cmd_file="${task_path}/${OUT_TASK_NAME}"
  echo "[INFO] op:${op_type}: opc_task_cmd_file=${opc_task_cmd_file}"
  echo "[INFO] op:${op_type}: out_task_cmd_file=${out_task_cmd_file}"

  # step1: get op python file name from opc_info_csv
  cmd="sed -n "/^${op_type},/{p\;q\;}" ${opc_info_csv}"
  local opc_info_list=$(${cmd})
  echo "[INFO] op:${op_type} get the opc info from ${opc_info_csv} is ${opc_info_list}"
  if [ "${opc_info_list}" == "" ]; then
    echo "[WARNING] op:${op_type} do not get the opc info from ${opc_info_csv}, will ignore"
    exit 0
  fi

  # step2: get op function name from opc_info_csv
  local op_python_file=$(echo ${opc_info_list} | awk -F',' 'BEGIN{OFS=",";} { if (NR==1)print $2}' | tr -d '\n' | tr -d '\r')
  local op_func=$(echo ${opc_info_list} | awk -F',' 'BEGIN{OFS=",";} { if (NR==1)print $3}' | tr -d '\n' | tr -d '\r')
  local op_python_path="${binary_param_dir}/${op_python_file}" # generated dynamic python file path
  if ! test -f $op_python_path; then
    echo "[ERROR] op:${op_python_path} do not get python script, will ignore"
    exit 1
  fi
  # step 3: get binary_config_file, file with _binary.json suffix
  local op_file_name=${op_python_path##*/}
  local op_file_name_prefix=${op_file_name%.*}
  local binary_config_file
  binary_config_file=$(get_binary_config_file "${workdir}" "${soc_version_lower}" "${op_file_name_prefix}") || exit 1
  local binary_bin_path="${output_path}/${soc_version_lower}/${op_file_name_prefix}/"
  local binary_compile_json_file="${output_path}/config/${soc_version_lower}/${op_file_name_prefix}.json"
  local binary_compile_json_path="${output_path}/config/${soc_version_lower}"
  echo "[INFO] op:${op_type} python path is ${op_python_path}"
  echo "[INFO] op:${op_type} python func is ${op_func}"
  echo "[INFO] op:${op_type} binary config path is ${binary_config_file}"
  echo "[INFO] op:${op_type} binary bin path is ${binary_bin_path}"
  echo "[INFO] op:${op_type} binary json file path is ${binary_compile_json_file}"
  if [ ! -f "${binary_config_file}" ]; then
    echo "[WARNING] ${FILE_NAME} op:${op_type} do not find the binary config file for ${binary_config_file}, will ignore"
    exit 0
  fi
  if [ ! -d "${binary_bin_path}" ]; then
    echo "[INFO] op:${op_type} create binary bin path ${binary_bin_path}"
    mkdir -p ${binary_bin_path}
  fi
  if [ ! -d "${binary_compile_json_path}" ]; then
    echo "[INFO] op:${op_type} create binary json path ${binary_compile_json_path}"
    mkdir -p ${binary_compile_json_path}
  fi
  reset_binary_compile_json "${op_type}" "${binary_compile_json_file}" || exit 1

  # step 4: get simplified_key_mode from binary_simplified_key_mode.ini
  local kernel_config_file=$(get_kernel_option_config_file ${workdir} ${soc_version_lower})
  local kernel_config_file_all=$(get_kernel_option_config_file ${workdir} "ALL")

  local impl_list=""
  local key_mode=""
  local is_optional=false

  if [ -f "${kernel_config_file}" ]; then
    impl_list=$(awk -F "=" '/\['${op_type}'\]/{flag=1; next}/\[/{flag=0} flag && /impl_mode/{print $2; exit}' "$kernel_config_file")
    key_mode=$(awk -F "=" '/\['${op_type}'\]/{flag=1; next}/\[/{flag=0} flag && /simplified_key/{print $2; exit}' "$kernel_config_file")
  fi
  if [ -z "${impl_list}" ] && [ -z "${key_mode}" ]; then
    if [ -f "${kernel_config_file_all}" ]; then
      impl_list=$(awk -F "=" '/\['${op_type}'\]/{flag=1; next}/\[/{flag=0} flag && /impl_mode/{print $2; exit}' "$kernel_config_file_all")
      key_mode=$(awk -F "=" '/\['${op_type}'\]/{flag=1; next}/\[/{flag=0} flag && /simplified_key/{print $2; exit}' "$kernel_config_file_all")
    fi
  fi
  if [ -n "${impl_list}" ]; then
    if [[ "${impl_list}" == *",optional"* ]]; then
      is_optional=true
      impl_list=$(echo "${impl_list}" | sed 's/,optional$//')
    fi
  fi

  if [ -z "$key_mode" ]; then
    local simplified_key_file=$(get_simplified_key_config_file ${workdir} ${op_type} ${op_file_name_prefix} ${soc_version_lower})
    local key_mode_default=0
    if [ -z "${simplified_key_file}" ] || [ ! -f "${simplified_key_file}" ]; then
      echo "[INFO] No simplified_key_file found. Using default key_mode_default=0"
    else
      if file "$simplified_key_file" | grep -q "CRLF"; then
        if ! command -v dos2unix &> /dev/null; then
          echo "[ERROR] dos2unix is not installed. Cannot convert simplified_key_file to unix line endings !"
          exit 5
        fi
        dos2unix $simplified_key_file
      fi
      key_mode_default=$(awk -F "=" '/\['${op_type}'\]/{flag=1;next}/\[/{flag=0} flag && /default/{print $2}' $simplified_key_file)
      key_mode_default=$(echo $key_mode_default | tr -d '[:space:]')
    fi
    local ascendc_config_file="${workdir}/../binary_config/ascendc_config.json"
    local key_word_in_list="\"name\":\s*\"${op_type}\""
    local ascendc_op_conf=$(grep ${key_word_in_list} ${ascendc_config_file} | grep -w $soc_version_lower)

    if [ "$key_mode_default" != "" ]; then
      key_mode=${key_mode_default}
    else
      key_mode=0
    fi
  fi

  if [ "$key_mode" != "None" ]; then
    simplified_key_param="--simplified_key_mode=${key_mode}"
  else
    simplified_key_param=""
  fi

  # step 5: get impl_mode from all_ops_impl_mode.ini
  # ascendc_config.json 配置超过两种以上的implmode使用ascendc_config的配置，否则使用binary_implmode_default
  # 如果都没有配置，默认high_performance
  if [ -z "$impl_list" ]; then
    local impl_mode_full_path="${workdir}/../binary_config/${IMPL_FILE_NAME}"
    local impl_list=$(awk -F '=' '/^'${op_type}'=/{print $2;exit}' ${impl_mode_full_path})
    if [ "${impl_list}" = "" ]; then
      # 默认高性能模式
      impl_list="high_performance"
    fi
  fi

  # 获取 impl_mode 默认值
  local val=$(echo ${ascendc_op_conf} | awk -F "\"impl_mode\"" '{print $2}' | awk -F "\"" '{print $2}')
  if [ "${val}" = "" ]; then
    # 默认高性能模式
    val="high_performance"
  fi

  # Isolate source fallback outputs from previous runs.
  local binary_config_new_path="${binary_config_file%/*}"
  local source_fallback=false
  if [[ "${binary_config_file}" != "${binary_param_dir}/config/"* ]]; then
    source_fallback=true
    binary_config_new_path=$(mktemp -d \
      "${binary_temp_conf_dir}/${op_file_name_prefix}_${soc_version_lower}.XXXXXXXX") || exit 1
    opc_task_cmd_file="${binary_config_new_path}/${OPC_TASK_NAME}"
    out_task_cmd_file="${binary_config_new_path}/${OUT_TASK_NAME}"
  fi

  # step 6: do opc compile all kernel
  var_array=(${val//,/ })
  impl_list_array=(${impl_list//,/ })
  if [ ${#var_array[@]} -ge 2 ]; then
    impl_list_array=$val
  fi

  opc_soc_version=$(trans_soc ${soc_version})

  # 所有算子的kernel  onebyone 进行编译
  local thread_num=$(get_thread_num_with_json_config "${binary_config_file}")
  echo "[INFO] op:${op_type} thread_num = ${thread_num}"

  # 收集本算子的拆模板分组规格: ASCEND_KERNEL_GROUPS 形如 "op=N-M;op=N-M",
  # 键可能是 op_type、python 文件名前缀或去掉 _apt 后缀的前缀, 三者任一匹配即归属本算子;
  # 多个规格以逗号拼接(并集语义), 无匹配则保持为空。
  local _kg_specs=""
  if [[ -n "${ASCEND_KERNEL_GROUPS}" ]]; then
    for _kg_entry in ${ASCEND_KERNEL_GROUPS//;/ }; do
      _kg_key="${_kg_entry%%=*}"
      if [[ "${_kg_key}" != "${op_type}"  && "${_kg_key}" != "${op_file_name_prefix}" && "${_kg_key}" != "${op_file_name_prefix%_apt}" ]]; then
        continue
      fi
      _kg_specs="${_kg_specs:+${_kg_specs},}${_kg_entry#*=}"
    done
  fi
  local binary_config_name=${binary_config_file##*/}
  local binary_config_name_prefix=${binary_config_name%.*}
  local binary_config_input="${binary_config_file}"
  # 存在分组规格时, 在配置生成阶段就按 N-M 规则预先过滤出本机组负责的 kernel,
  # 写入独立的 <name>_kg.json 作为后续输入; 这样 thread_num 等于本机组实际 kernel 数,
  # 下方按 i 枚举任务时不再为其他机组的 kernel 生成空任务。
  if [[ -n "${_kg_specs}" ]]; then
    binary_config_input="${binary_config_new_path}/${binary_config_name_prefix}_kg.json"
    ${python_arg} gen_opc_json_with_kernel_groups.py ${binary_config_file} ${binary_config_input} "${_kg_specs}" || {
      echo "[ERROR] op:${op_type} failed to generate kernel group binary config for ${_kg_specs}" >&2
      exit 1
    }
    # 过滤后 kernel 数量变化, 需基于过滤后的配置重新计算线程数
    get_thread_num_with_json_config ${binary_config_input}
    thread_num=$?
    echo "[INFO] op:${op_type} thread_num after kernel group filter = ${thread_num}"
  fi

  for impl_mode in ${impl_list_array[@]}; do
    impl_mode_name=$impl_mode
    if [ ${#var_array[@]} -ge 2 ]; then
      impl_mode_name="all"
    fi
    local binary_config_new_full_path="${binary_config_new_path}/${binary_config_name_prefix}_${impl_mode_name}.json"
    if [[ "${source_fallback}" == "true" ]]; then
      generate_source_binary_config "${python_arg}" "${binary_config_input}" "${binary_config_new_full_path}" \
        "${impl_mode_name}" "${thread_num}" || {
        echo "[ERROR] op:${op_type} failed to generate source binary config for ${impl_mode_name}" >&2
        exit 1
      }
    else
      ${python_arg} gen_opc_json_with_impl_mode.py ${binary_config_input} ${binary_config_new_full_path} ${impl_mode_name}
      ${python_arg} gen_opc_json_with_threadnum.py ${binary_config_new_full_path} ${thread_num}
    fi
    # get new file with thread

    for ((i = 0; i < ${thread_num}; i = i + 1)); do
      {
        new_file="${binary_config_new_full_path}_${i}"
        if [[ "${val}" == "${impl_mode}" ]] || [[ "${is_optional}" == "true" ]]; then
          impl_mode_default="${impl_mode},optional"
          cmd="asc_opc ${op_python_path} --main_func=${op_func} --input_param=${new_file} --soc_version=${opc_soc_version} --output=${binary_bin_path} --impl_mode=${impl_mode_default} ${simplified_key_param} --op_mode=dynamic"
        else
          cmd="asc_opc ${op_python_path} --main_func=${op_func} --input_param=${new_file} --soc_version=${opc_soc_version} --output=${binary_bin_path} --impl_mode=${impl_mode} ${simplified_key_param} --op_mode=dynamic"
        fi

        echo "bisheng_flags is: ${bisheng_flags}"
        if [[ -n "$bisheng_flags" ]]; then
          cmd="${cmd} --op_debug_config=${bisheng_flags}"
        else
          op_debug_configs=()
          if [ "${enable_mssanitizer}" = "TRUE" ]; then
            op_debug_configs+=("sanitizer")
          fi
          if [ "${enable_oom}" = "TRUE" ]; then
            op_debug_configs+=("oom")
          fi
          if [ "${enable_dump_cce}" = "TRUE" ]; then
            op_debug_configs+=("dump_cce")
          fi
          if [ ${#op_debug_configs[@]} -gt 0 ]; then
              OLD_IFS="${IFS}"
              IFS=','
              cmd="${cmd} --op_debug_config=${op_debug_configs[*]}"
              IFS="$OLD_IFS"
          fi
        fi
        if [[ "$cmd" == *"dump_cce"* ]]; then
          mkdir -p "${output_path}/kernel_metas/${op_type}_${impl_mode}_${i}"
          cmd="${cmd} --debug_dir=${output_path}/kernel_metas/${op_type}_${impl_mode}_${i}"
        fi


        if [[ -n "$kernel_template_input" ]]; then
          echo "kernel-template-input is: ${kernel_template_input}"
          cmd="${cmd} --kernel-template-input='${kernel_template_input}'"
        fi

        echo "[INFO] op:${op_type} do opc cmd is ${cmd}"
        echo ${cmd} >>${opc_task_cmd_file}
        cmd="${python_arg} gen_output_json.py ${new_file} ${binary_bin_path} ${binary_compile_json_file}"
        echo "[INFO] op:${op_type} gen compile json cmd is ${cmd}"
        echo ${cmd} >>${out_task_cmd_file}
      }
    done
  done
  local task_status=$?
  if [[ "${source_fallback}" == "true" && -f "${opc_task_cmd_file}" ]]; then
    cat -- "${out_task_cmd_file}" >> "${task_path}/${OUT_TASK_NAME}" || exit 1
    cat -- "${opc_task_cmd_file}" >> "${task_path}/${OPC_TASK_NAME}" || exit 1
  fi
  return "${task_status}"
}
set -o pipefail
main "$@"
