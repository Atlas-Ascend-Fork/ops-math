# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# ops_only 共享执行依赖的公开面判定函数，与 nn 仓 cmake/private_dependencies.cmake
# 同构布局（同名函数、同调用点），便于两仓工程同步按文件级 diff 进行。

# 用编译器预处理提取 proto/def 头里的算子 OpType 名（OPS_ONLY 公开面判定用）
function(set_ops_only_preprocessor_args)
  set(compiler_flags "${CMAKE_CXX_FLAGS}")
  if(CMAKE_BUILD_TYPE)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" config)
    string(APPEND compiler_flags " ${CMAKE_CXX_FLAGS_${config}}")
  endif()
  separate_arguments(compiler_flags NATIVE_COMMAND "${compiler_flags}")
  set(args "--compiler=${CMAKE_CXX_COMPILER}")
  foreach(flag IN LISTS compiler_flags)
    list(APPEND args "--flag=${flag}")
  endforeach()
  get_directory_property(definitions COMPILE_DEFINITIONS)
  foreach(def IN LISTS definitions)
    list(APPEND args "--flag=-D${def}")
  endforeach()
  get_directory_property(include_dirs INCLUDE_DIRECTORIES)
  foreach(dir IN LISTS include_dirs OP_PROTO_INCLUDE OP_TILING_INCLUDE)
    if(IS_ABSOLUTE "${dir}")
      list(APPEND args "--flag=-I${dir}")
    endif()
  endforeach()
  # merge_proto 的过滤模式要预处理 proto 头，proto 头引用 op_const_def_math.h
  list(APPEND args "--flag=-I${PROJECT_SOURCE_DIR}/common/inc/op_host")
  set_property(GLOBAL PROPERTY OPS_MATH_PROTO_CPP_ARGS "${args}")
endfunction()

function(collect_operator_types result)
  set(headers ${ARGN})
  set(tool_dir "${PROJECT_SOURCE_DIR}/scripts/ops_only")
  get_property(args GLOBAL PROPERTY OPS_MATH_PROTO_CPP_ARGS)
  set(inputs_file "${CMAKE_CURRENT_BINARY_DIR}/ops_only_type_inputs.txt")
  execute_process(COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${tool_dir}/collect_op_types.py"
    ${args} "--inputs=${inputs_file}" ${headers}
    RESULT_VARIABLE status OUTPUT_VARIABLE types OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT status EQUAL 0)
    message(FATAL_ERROR "Failed to read OpType declarations for ${ARGN}")
  endif()
  set(${result} "${types}" PARENT_SCOPE)
endfunction()

# 收集 --ops 显式指定算子的 OpType 公开名单（ES 公开面/注册过滤用）
function(collect_requested_op_types)
  if(NOT OPS_ONLY)
    return()
  endif()
  set_ops_only_preprocessor_args()
  set(public_types "")
  foreach(requested IN LISTS ASCEND_OP_NAME)
    set(declarations "")
    set(api_sources "")
    foreach(category IN LISTS OPS_CATEGORY_LIST)
      set(op_dir "${PROJECT_SOURCE_DIR}/${category}/${requested}")
      file(GLOB headers CONFIGURE_DEPENDS "${op_dir}/op_graph/*_proto*.h" "${op_dir}/op_host/*_def*.cpp")
      list(APPEND declarations ${headers})
      # 算子无 OpType 声明且也没有 op_api 实现件时报错（算子名笔误等），
      # 有实现件但无 aclnn 声明（如 pad）属合法，types 为空不拦截
      file(GLOB sources CONFIGURE_DEPENDS "${op_dir}/op_api/*.cpp" "${op_dir}/op_host/op_api/*.cpp")
      list(APPEND api_sources ${sources})
    endforeach()
    set(types "")
    if(declarations)
      collect_operator_types(types ${declarations})
    endif()
    if(NOT types AND NOT api_sources)
      message(FATAL_ERROR "No public OpType declaration or op_api implementation found for requested operator: ${requested}")
    endif()
    list(APPEND public_types ${types})
  endforeach()
  list(REMOVE_DUPLICATES public_types)
  set_property(GLOBAL PROPERTY OPS_MATH_PUBLIC_OP_TYPES "${public_types}")
endfunction()
