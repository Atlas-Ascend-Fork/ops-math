# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 为target link依赖库 usage: add_modules(MODE SUB_LIBS EXTERNAL_LIBS) SUB_LIBS 为内部创建的target, EXTERNAL_LIBS为外部依赖的target
function(add_modules)
  set(oneValueArgs MODE)
  set(multiValueArgs TARGETS SUB_LIBS EXTERNAL_LIBS)

  cmake_parse_arguments(ARGS "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  foreach(target ${ARGS_TARGETS})
    if(TARGET ${target} AND TARGET ${ARGS_SUB_LIBS})
      target_link_libraries(${target} ${ARGS_MODE} ${ARGS_SUB_LIBS})
    endif()
    if(TARGET ${target} AND ARGS_EXTERNAL_LIBS)
      target_link_libraries(${target} ${ARGS_MODE} ${ARGS_EXTERNAL_LIBS})
    endif()
  endforeach()
endfunction()

# 添加opbase object
function(add_opbase_modules)
  if(TARGET opbase_infer_objs OR TARGET opbase_tiling_objs OR TARGET opbase_util_objs)
    return()
  endif()
  file(GLOB_RECURSE OPS_BASE_INFER_SRC
    ${OPBASE_SOURCE_PATH}/src/op_common/op_host/infershape_broadcast_util.cpp
    ${OPBASE_SOURCE_PATH}/src/op_common/op_host/infershape_elewise_util.cpp
    ${OPBASE_SOURCE_PATH}/src/op_common/op_host/infershape_reduce_util.cpp
  )

  file(GLOB_RECURSE OPS_BASE_TILING_SRC
    ${OPBASE_SOURCE_PATH}/src/op_common/atvoss/elewise/*.cpp
    ${OPBASE_SOURCE_PATH}/src/op_common/atvoss/broadcast/*.cpp
    ${OPBASE_SOURCE_PATH}/src/op_common/atvoss/reduce/*.cpp
    ${OPBASE_SOURCE_PATH}/src/op_common/op_host/tiling_util.cpp
  )

  file(GLOB_RECURSE OPS_BASE_UTIL_SRC
    ${OPBASE_SOURCE_PATH}/src/op_common/op_host/util/*.cpp
    ${OPBASE_SOURCE_PATH}/src/op_common/log/*.cpp
  )

  if(OPS_BASE_INFER_SRC)
    add_library(opbase_infer_objs OBJECT ${OPS_BASE_INFER_SRC})
    target_include_directories(opbase_infer_objs PRIVATE ${OP_PROTO_INCLUDE})
    target_compile_options(opbase_infer_objs
        PRIVATE
        $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
        -fvisibility=hidden
    )
    target_link_libraries(
      opbase_infer_objs
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
      )
  endif()

  if(OPS_BASE_TILING_SRC)
    add_library(opbase_tiling_objs OBJECT ${OPS_BASE_TILING_SRC})
    target_include_directories(opbase_tiling_objs PRIVATE ${OP_TILING_INCLUDE})
    target_compile_options(opbase_tiling_objs
        PRIVATE
        $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                                        -fvisibility=hidden -fno-strict-aliasing
    )
    target_link_libraries(
      opbase_tiling_objs
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              tiling_api
      )
  endif()

  if(OPS_BASE_UTIL_SRC)
    add_library(opbase_util_objs OBJECT ${OPS_BASE_UTIL_SRC})
    target_include_directories(opbase_util_objs PRIVATE ${OP_TILING_INCLUDE} ${ASCEND_DIR}/pkg_inc)
    target_compile_options(opbase_util_objs
        PRIVATE
        $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
        -fvisibility=hidden
    )
    target_link_libraries(
      opbase_util_objs
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
      )
  endif()
endfunction()

# 添加infer object
function(add_infer_modules)
  if(NOT TARGET ${OPHOST_NAME}_infer_obj)
    add_library(${OPHOST_NAME}_infer_obj OBJECT)
    if(ENABLE_CUSTOM)
      string(TOUPPER "${VENDOR_NAME}" UPPER_VENDOR_NAME)
      set(OP_SUBMOD_NAME "OPS_MATH_${UPPER_VENDOR_NAME}")
    else()
      set(OP_SUBMOD_NAME "OPS_MATH")
    endif()
    target_include_directories(${OPHOST_NAME}_infer_obj PRIVATE ${OP_PROTO_INCLUDE})
    target_compile_definitions(
      ${OPHOST_NAME}_infer_obj PRIVATE OPS_UTILS_LOG_SUB_MOD_NAME="OP_PROTO" OP_SUBMOD_NAME="${OP_SUBMOD_NAME}"
                                       $<$<BOOL:${ENABLE_TEST}>:ASCEND_OPSPROTO_UT>
      )
    target_compile_options(
      ${OPHOST_NAME}_infer_obj PRIVATE $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                                       -fvisibility=hidden
      )
    target_link_libraries(
      ${OPHOST_NAME}_infer_obj
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
              $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
      )
  endif()
endfunction()

# 添加tiling object
function(add_tiling_modules)
  if(NOT TARGET ${OPHOST_NAME}_tiling_obj)
    add_library(${OPHOST_NAME}_tiling_obj OBJECT)
    if(ENABLE_CUSTOM)
      string(TOUPPER "${VENDOR_NAME}" UPPER_VENDOR_NAME)
      set(OP_SUBMOD_NAME "OPS_MATH_${UPPER_VENDOR_NAME}")
    else()
      set(OP_SUBMOD_NAME "OPS_MATH")
    endif()
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${OP_TILING_INCLUDE})
    target_compile_definitions(
      ${OPHOST_NAME}_tiling_obj PRIVATE OPS_UTILS_LOG_SUB_MOD_NAME="OP_TILING" OP_SUBMOD_NAME="${OP_SUBMOD_NAME}"
                                        $<$<BOOL:${ENABLE_TEST}>:ASCEND_OPTILING_UT>
      )
    target_compile_options(
      ${OPHOST_NAME}_tiling_obj PRIVATE $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                                        -fvisibility=hidden -fno-strict-aliasing
      )
    target_link_libraries(
      ${OPHOST_NAME}_tiling_obj
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              $<$<TARGET_EXISTS:${COMMON_NAME}_obj>:$<TARGET_OBJECTS:${COMMON_NAME}_obj>>
              $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
              $<$<TARGET_EXISTS:opbase_tiling_objs>:$<TARGET_OBJECTS:opbase_tiling_objs>>
              tiling_api
      )
  endif()
endfunction()

# 添加opapi object
function(add_opapi_modules)
  if(NOT TARGET ${OPHOST_NAME}_opapi_obj)
    add_library(${OPHOST_NAME}_opapi_obj OBJECT)
    unset(opapi_ut_depends_inc)
    if(ENABLE_TEST)
      set(opapi_ut_depends_inc ${UT_PATH}/op_api/stub ${UT_PATH}/op_api/stub/dev/aicpu)
    endif()
    target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE
            ${opapi_ut_depends_inc}
            ${OPAPI_INCLUDE})
    target_compile_options(${OPHOST_NAME}_opapi_obj PRIVATE -Dgoogle=ascend_private -DACLNN_LOG_FMT_CHECK -DOP_LOG_LIBOPAPI_ONLY)
    target_link_libraries(
      ${OPHOST_NAME}_opapi_obj
      PUBLIC $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
      PRIVATE $<BUILD_INTERFACE:adump_headers> $<BUILD_INTERFACE:dlog_headers>
              $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
      )
  endif()
endfunction()

function(add_aicpu_kernel_modules)
  if(NOT TARGET ${OPHOST_NAME}_aicpu_obj)
    add_library(${OPHOST_NAME}_aicpu_obj OBJECT)
    target_include_directories(${OPHOST_NAME}_aicpu_obj PRIVATE ${AICPU_INCLUDE})
    target_compile_definitions(
      ${OPHOST_NAME}_aicpu_obj PRIVATE _FORTIFY_SOURCE=2 google=ascend_private
                                       $<$<BOOL:${ENABLE_TEST}>:ASCEND_AICPU_UT>
      )
    target_compile_options(
      ${OPHOST_NAME}_aicpu_obj PRIVATE $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                                       -fvisibility=hidden ${AICPU_DEFINITIONS}
      )
    target_link_libraries(
      ${OPHOST_NAME}_aicpu_obj
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
      )
  endif()
endfunction()

function(add_aicpu_cust_kernel_modules op_name aicpu_sources)
  set(target_name ${op_name}_obj)
  if(NOT TARGET ${target_name})
    add_library(${target_name} OBJECT)
    target_include_directories(${target_name} PRIVATE ${AICPU_INCLUDE})
    target_compile_definitions(
      ${target_name} PRIVATE
                    _FORTIFY_SOURCE=2 _GLIBCXX_USE_CXX11_ABI=1
                    google=ascend_private
                    $<$<BOOL:${ENABLE_TEST}>:ASCEND_AICPU_UT>
      )
    target_compile_options(
      ${target_name} PRIVATE
                    $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                    -fvisibility=hidden ${AICPU_DEFINITIONS}
      )
    target_link_libraries(
      ${target_name}
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              -Wl,--no-whole-archive
              Eigen3::Eigen
      )
    if (NOT (UT_TEST_ALL OR OP_KERNEL_AICPU_UT))
      set_property(TARGET ${target_name} PROPERTY
        CXX_COMPILER_LAUNCHER ${ASCEND_DIR}/toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++)
    endif()
    target_sources(${target_name} PRIVATE ${aicpu_sources})
    if (NOT ${target_name} IN_LIST AICPU_CUST_OBJ_TARGETS)
      set(AICPU_CUST_OBJ_TARGETS ${AICPU_CUST_OBJ_TARGETS} ${target_name} CACHE INTERNAL "All aicpu cust obj targets")
    endif()
  endif()
endfunction()

# Compiles aicpu source as OBJECT for host side (x86).
# Collects into AICPU_HOST_OBJ_TARGETS; linking into libopconstant_folding_math.so
# is done in symbol.cmake gen_aicpu_const_symbol().
function(add_aicpu_host_kernel_modules host_target_name)
  message(STATUS "add_aicpu_host_kernel_modules for ${host_target_name}")
  if(NOT TARGET ${host_target_name})
    add_library(${host_target_name} OBJECT)
    target_include_directories(${host_target_name} PRIVATE
        ${AICPU_INCLUDE}
        ${CANN_3RD_LIB_PATH}/eigen
    )
    target_compile_definitions(
      ${host_target_name} PRIVATE
                    _FORTIFY_SOURCE=2
                    google=ascend_private
                    OPS_MATH_AICPU_HOST_KERNEL
      )
    target_compile_options(
      ${host_target_name} PRIVATE
                    -Dgoogle=ascend_private
                    -fvisibility=hidden ${AICPU_DEFINITIONS}
      )
    target_link_libraries(
      ${host_target_name}
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              Eigen3::Eigen
      )
    if (NOT ${host_target_name} IN_LIST AICPU_HOST_OBJ_TARGETS)
      set(AICPU_HOST_OBJ_TARGETS
          ${AICPU_HOST_OBJ_TARGETS} ${host_target_name}
          CACHE INTERNAL "All aicpu host builtin obj targets")
    endif()
  endif()
endfunction()

function(add_op_graph_modules)
  if(NOT TARGET ${GRAPH_PLUGIN_NAME}_obj)
    add_library(${GRAPH_PLUGIN_NAME}_obj OBJECT)
    target_include_directories(${GRAPH_PLUGIN_NAME}_obj PRIVATE ${OP_PROTO_INCLUDE})
    target_compile_definitions(${GRAPH_PLUGIN_NAME}_obj PRIVATE OPS_UTILS_LOG_SUB_MOD_NAME="OP_GRAPH")

    if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
      target_compile_options(
        ${GRAPH_PLUGIN_NAME}_obj PRIVATE -Dgoogle=ascend_private -fvisibility=hidden
      )
    else()
      target_compile_options(
        ${GRAPH_PLUGIN_NAME}_obj PRIVATE $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                                       -fvisibility=hidden
      )
    endif()

    target_link_libraries(
      ${GRAPH_PLUGIN_NAME}_obj
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
              $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
      )
  endif()
endfunction()

function(add_onnx_plugin_modules)
  if (NOT TARGET ${ONNX_PLUGIN_NAME}_obj)
    set(ge_onnx_proto_srcs
      ${ASCEND_DIR}/include/proto/ge_onnx.proto)

    protobuf_generate_external(onnx ge_onnx_proto_cc ge_onnx_proto_h ${ge_onnx_proto_srcs})

    add_library(${ONNX_PLUGIN_NAME}_obj OBJECT ${ge_onnx_proto_h})
    # 为特定目标设置C++14标准
    set_target_properties(${ONNX_PLUGIN_NAME}_obj PROPERTIES
      CXX_STANDARD 14
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF
    )
    target_include_directories(${ONNX_PLUGIN_NAME}_obj
      PRIVATE
      ${OP_PROTO_INCLUDE}
      ${OPS_MATH_DIR}/common/inc/op_host
      ${PROTOBUF_INCLUDE_DIRS}
      ${CMAKE_BINARY_DIR}/proto
      ${ONNX_PLUGIN_COMMON_INCLUDE}
      ${JSON_INCLUDE_DIR}
      ${ABS_INSTALL_DIR}
    )
    target_compile_definitions(${ONNX_PLUGIN_NAME}_obj PRIVATE OPS_UTILS_LOG_SUB_MOD_NAME="ONNX_PLUGIN")

    if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
      target_compile_options(
        ${ONNX_PLUGIN_NAME}_obj PRIVATE -Dgoogle=ascend_private -fvisibility=hidden -Wno-shadow -Wno-unused-parameter
      )
    else()
      target_compile_options(
        ${ONNX_PLUGIN_NAME}_obj PRIVATE $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                                       -fvisibility=hidden -Wno-shadow -Wno-unused-parameter
      )
    endif()

    target_link_libraries(
      ${ONNX_PLUGIN_NAME}_obj
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx14,intf_pub_cxx14>>
              $<BUILD_INTERFACE:dlog_headers>
              $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
              json
              ascend_protobuf_static_headers
      )
  endif()
endfunction()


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

# 编译指定算子目录的 L0 实现（op_api 下非 aclnn_ 前缀的源文件）进 opapi
function(add_opapi_l0_sources source_dir)
  file(GLOB OPAPI_L0_SRCS ${source_dir}/op_api/*.cpp)
  list(FILTER OPAPI_L0_SRCS EXCLUDE REGEX ".*/aclnn_[^/]*$")
  if(OPAPI_L0_SRCS)
    add_opapi_modules()
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE ${OPAPI_L0_SRCS})
  endif()
endfunction()

# OPS_ONLY 下依赖算子的实现件编译：只挑"不含注册宏"的 tiling/infershape 源文件编进
# 对应 obj（供目标算子源码级复用其辅助函数，如 tile 复用 broadcast_to 的 FillSocCompileInfo）；
# 含注册宏的文件一律不编——依赖算子的注册/proto/kernel 由基础环境在运行时提供
function(add_dependency_impl_sources op_root)
  # 当前 soc 对应的 tiling 目录：优先按算子自身 COMPUTE_UNIT/TILING_DIR 声明推导
  # （与 add_all_modules_sources 同源映射）；无声明的算子经中央 soc→arch 映射
  # （soc_arch_variables.cmake/get_npu_arch_by_soc_version）落到 arch 目录
  set(_arch_dirs "")
  if(MODULE_COMPUTE_UNIT AND MODULE_TILING_DIR)
    set(_arch_keys "")
    foreach(_unit IN LISTS MODULE_COMPUTE_UNIT)
      get_npu_arch_by_soc_version("${_unit}" _unit_arch)
      if(_unit_arch)
        list(APPEND _arch_keys "${_unit_arch}")
      else()
        string(TOLOWER "${_unit}" _unit_lower)
        list(APPEND _arch_keys "${_unit_lower}")
      endif()
    endforeach()
    get_npu_arch_by_soc_version("${ASCEND_COMPUTE_UNIT}" _cur_key)
    if(NOT _cur_key)
      string(TOLOWER "${ASCEND_COMPUTE_UNIT}" _cur_key)
    endif()
    find_values_by_key("${_arch_keys}" "${MODULE_TILING_DIR}" "${_cur_key}" _arch_dirs)
    list(REMOVE_DUPLICATES _arch_dirs)
    unset(_arch_keys)
    unset(_unit)
    unset(_unit_arch)
    unset(_cur_key)
  else()
    get_npu_arch_by_soc_version("${ASCEND_COMPUTE_UNIT}" _cur_arch)
    if(_cur_arch MATCHES "^dav_(3510|9201|9202)$")
      list(APPEND _arch_dirs "arch35")
    elseif(_cur_arch MATCHES "^dav_(2201|1001)$")
      list(APPEND _arch_dirs "arch22")
    elseif(_cur_arch MATCHES "^dav_(3004|3505)$")
      list(APPEND _arch_dirs "arch31")
    endif()
    unset(_cur_arch)
  endif()
  # 依赖算子的 proto schema 进 ES 代码生成输入（fusion pass 需其 ge::es:: 构造器声明）；
  # 注意：这只影响 ES 生成面，GE 注册面（cust_proto）由过滤后的合并保证不含依赖算子
  file(GLOB _dep_proto_headers ${op_root}/op_graph/*_proto*.h)
  if(_dep_proto_headers)
    target_sources(${GRAPH_PLUGIN_NAME}_proto_headers INTERFACE ${_dep_proto_headers})
  endif()
  set(_globs "${op_root}/op_host/*_tiling*.cpp" "${op_root}/op_host/*_infershape*.cpp"
             "${op_root}/op_graph/*.cpp")
  foreach(_d ${_arch_dirs})
    list(APPEND _globs "${op_root}/op_host/${_d}/*_tiling*.cpp" "${op_root}/op_host/${_d}/*_infershape*.cpp")
  endforeach()
  file(GLOB _dep_srcs ${_globs})
  set(_picked "")
  if(_dep_srcs)
    # 注册宏判定统一由脚本执行（CMake 侧不另维护正则，避免与脚本宏清单漂移漏判
    # REGISTER_CUSTOM_OP 等）：批量模式镜像（脚本会传递镜像被 include 的文件并重写
    # 引用），抹除全部注册（依赖算子不保留注册）；未被改写的文件进 originals 直接用原件
    get_filename_component(_dep_name "${op_root}" NAME)
    set(_mirror_root "${CMAKE_BINARY_DIR}/private_deps/host")
    set(_manifest "${_mirror_root}/manifest_${_dep_name}.txt")
    file(MAKE_DIRECTORY "${_mirror_root}")
    set(_rows "")
    foreach(_f ${_dep_srcs})
      file(RELATIVE_PATH _rel "${PROJECT_SOURCE_DIR}" "${_f}")
      string(APPEND _rows "dependency|${_rel}\n")
    endforeach()
    file(WRITE "${_manifest}" "${_rows}")
    # category 取 OPS_CATEGORY_LIST（含 ge）+ common；--include-dir 给仓根，
    # 保证 "math/xxx.h" 这类仓根相对 include 能解析进闭包
    set(_strip_args "--category=common" "--include-dir=${PROJECT_SOURCE_DIR}")
    foreach(_cat ${OPS_CATEGORY_LIST})
      list(APPEND _strip_args "--category=${_cat}")
    endforeach()
    execute_process(COMMAND "${ASCEND_PYTHON_EXECUTABLE}"
                    "${PROJECT_SOURCE_DIR}/scripts/ops_only/prepare_private_source.py"
                    --batch "${_manifest}" --root "${PROJECT_SOURCE_DIR}" --mirror "${_mirror_root}"
                    ${_strip_args}
                    RESULT_VARIABLE _strip_rc OUTPUT_QUIET ERROR_VARIABLE _strip_err)
    if(NOT _strip_rc EQUAL 0)
      message(FATAL_ERROR "failed to strip registrations for dependency ${_dep_name}: ${_strip_err}")
    endif()
    file(STRINGS "${_manifest}.originals" _originals)
    foreach(_f ${_dep_srcs})
      file(RELATIVE_PATH _rel "${PROJECT_SOURCE_DIR}" "${_f}")
      if(_rel IN_LIST _originals)
        list(APPEND _picked "${_f}")
      else()
        set(_mirror "${_mirror_root}/${_rel}")
        list(APPEND _picked "${_mirror}")
        get_filename_component(_orig_dir "${_f}" DIRECTORY)
        list(APPEND _dep_orig_dirs "${_orig_dir}")
      endif()
    endforeach()
  endif()
  foreach(_f ${_picked})
    if(_f MATCHES "/op_graph/")
      add_op_graph_modules()
      target_sources(${GRAPH_PLUGIN_NAME}_obj PRIVATE "${_f}")
    elseif(_f MATCHES "_infershape")
      add_infer_modules()
      target_sources(${OPHOST_NAME}_infer_obj PRIVATE "${_f}")
    else()
      add_tiling_modules()
      target_sources(${OPHOST_NAME}_tiling_obj PRIVATE "${_f}")
    endif()
  endforeach()
  if(_dep_orig_dirs)
    # 镜像件的原目录进头文件搜索路径（target 级，避免源文件属性的目录作用域错配）；
    # 抹注册后被注册的 static 函数/变量变成孤儿，豁免 unused 告警（仓有 -Werror）
    foreach(_tgt ${OPHOST_NAME}_tiling_obj ${OPHOST_NAME}_infer_obj ${GRAPH_PLUGIN_NAME}_obj)
      if(TARGET ${_tgt})
        target_include_directories(${_tgt} PRIVATE ${_dep_orig_dirs})
        target_compile_options(${_tgt} PRIVATE -Wno-unused-function -Wno-unused-variable)
      endif()
    endforeach()
  endif()
endfunction()

# usage: add_modules_sources(OPTYPE ACLNNTYPE) ACLNNTYPE 支持类型aclnn/aclnn_inner/aclnn_exclude OPTYPE 和 ACLNNTYPE
# 需一一对应
macro(add_modules_sources)
  set(multiValueArgs OPTYPE ACLNNTYPE DEPENDENCIES)

  cmake_parse_arguments(MODULE "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

  add_opbase_modules()

  # 获取算子层级目录名称，判断是否编译该算子
  get_filename_component(PARENT_DIR ${SOURCE_DIR} DIRECTORY)
  get_filename_component(OP_NAME ${PARENT_DIR} NAME)
  # OPS_ONLY 依赖身份：只编无注册的实现件，不计入 COMPILED_OPS（注册/proto/kernel 不产出）；
  # 依赖算子不在 NEED_COMPILE_OPS 里，须在普通过滤之前判断
  get_property(_dep_only_ops GLOBAL PROPERTY OPS_MATH_DEP_ONLY_OPS)
  if(OPS_ONLY AND OP_NAME IN_LIST _dep_only_ops)
    get_property(_dep_done GLOBAL PROPERTY OPS_MATH_DEP_DONE)
    if(OP_NAME IN_LIST _dep_done)
      return()
    endif()
    set_property(GLOBAL APPEND PROPERTY OPS_MATH_DEP_DONE "${OP_NAME}")
    add_opapi_l0_sources("${SOURCE_DIR}")
    add_dependent_ops("${MODULE_DEPENDENCIES}")
    add_dependency_impl_sources("${PARENT_DIR}")
    return()
  endif()
  if(NEED_COMPILE_OPS AND (NOT OP_NAME IN_LIST NEED_COMPILE_OPS))
    # NEED_COMPILE_OPS 为空表示全部编译；部分编译时未选中算子的 L0 不编入（由 libopapi_math.so 动态提供）。
    # UT 链接自包含或基础库缺失时须保持全量 L0，否则跨算子 l0op 引用未定义
    if(OPS_MATH_L0_FULL)
      add_opapi_l0_sources("${SOURCE_DIR}")
    endif()
    return()
  endif()

  if(OP_NAME IN_LIST COMPILED_OPS)
    # 已经编译过，忽略
    message(STATUS "already compiled ${OP_NAME}, skip")
    return()
  endif()

  # 记录全局的COMPILED_OPS和COMPILED_OP_DIRS，其中COMPILED_OP_DIRS只记录到算子名，例如math/abs
  set(COMPILED_OPS
      ${COMPILED_OPS} ${OP_NAME}
      CACHE STRING "Compiled Ops" FORCE
    )
  set(COMPILED_OP_DIRS
      ${COMPILED_OP_DIRS} ${PARENT_DIR}
      CACHE STRING "Compiled Ops Dirs" FORCE
    )

  # opapi l0 随算子编译：未被选中（含非依赖）的算子其 L0 实现不编入 opapi
  add_opapi_l0_sources("${SOURCE_DIR}")

  # 添加依赖算子
  add_dependent_ops("${MODULE_DEPENDENCIES}")

  file(GLOB OPAPI_HEADERS ${SOURCE_DIR}/op_api/aclnn_*.h)
  file(GLOB OPAPI_HEADERS_ACL ${SOURCE_DIR}/op_api/acl_*.h)
  list(APPEND OPAPI_HEADERS ${OPAPI_HEADERS_ACL})
  if(OPAPI_HEADERS)
    target_sources(${OPHOST_NAME}_aclnn_exclude_headers INTERFACE ${OPAPI_HEADERS})
  endif()

  file(GLOB OPAPI_L2_SRCS ${SOURCE_DIR}/op_api/aclnn_*.cpp)
  file(GLOB OPAPI_HEADERS_ACL ${SOURCE_DIR}/op_api/acl_*.h)
  list(APPEND OPAPI_HEADERS ${OPAPI_HEADERS_ACL})
  if(OPAPI_L2_SRCS)
    add_opapi_modules()
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE ${OPAPI_L2_SRCS})
  endif()

  file(GLOB OPINFER_SRCS ${SOURCE_DIR}/*_infershape*.cpp)
  if(OPINFER_SRCS)
    add_infer_modules()
    target_sources(${OPHOST_NAME}_infer_obj PRIVATE ${OPINFER_SRCS})
  endif()

  file(GLOB OPTILING_SRCS ${SOURCE_DIR}/*_tiling*.cpp)
  if(OPTILING_SRCS)
    add_tiling_modules()
    # 注入 PyPTO codegen 头文件的 include 路径（CMake 3.16 兼容；源文件显式 include）
    pypto_include_tiling_gen()
    target_sources(${OPHOST_NAME}_tiling_obj PRIVATE ${OPTILING_SRCS})
  endif()

  file(GLOB AICPU_SRCS ${SOURCE_DIR}/*_aicpu.cpp)
  file(GLOB AICPU_OP_DEF_SRCS ${SOURCE_DIR}/*_aicpu_def.cpp)
  file(GLOB AICPU_JSON_FILES ${SOURCE_DIR}/*.json)
  if(AICPU_OP_DEF_SRCS)
    set_property(GLOBAL APPEND PROPERTY AICPU_OPDEF_FILES ${AICPU_OP_DEF_SRCS})
  endif()
  if(AICPU_JSON_FILES)
    set_property(GLOBAL APPEND PROPERTY AICPU_JSON_FILES ${AICPU_JSON_FILES})
  endif()
  if(AICPU_SRCS)
    add_aicpu_kernel_modules()
    target_sources(${OPHOST_NAME}_aicpu_obj PRIVATE ${AICPU_SRCS})
  endif()

  if(MODULE_OPTYPE)
    list(LENGTH MODULE_OPTYPE OpTypeLen)
    list(LENGTH MODULE_ACLNNTYPE AclnnTypeLen)
    if(NOT ${OpTypeLen} EQUAL ${AclnnTypeLen})
      message(FATAL_ERROR "OPTYPE AND ACLNNTYPE Should be One-to-One")
    endif()
    math(EXPR index "${OpTypeLen} - 1")
    foreach(i RANGE ${index})
      list(GET MODULE_OPTYPE ${i} OpType)
      list(GET MODULE_ACLNNTYPE ${i} AclnnType)
      if(${AclnnType} STREQUAL "aclnn"
         OR ${AclnnType} STREQUAL "aclnn_inner"
         OR ${AclnnType} STREQUAL "aclnn_exclude"
        )
        file(GLOB OPDEF_SRCS ${SOURCE_DIR}/${OpType}_def*.cpp)
        if(OPDEF_SRCS)
          target_sources(${OPHOST_NAME}_opdef_${AclnnType}_obj INTERFACE ${OPDEF_SRCS})
        endif()
      else()
        message(FATAL_ERROR "ACLNN TYPE UNSUPPORTED, ONLY SUPPORT aclnn/aclnn_inner/aclnn_exclude")
      endif()
    endforeach()
  else()
    file(GLOB OPDEF_SRCS ${SOURCE_DIR}/*_def*.cpp)
    if(OPDEF_SRCS)
      message(
        FATAL_ERROR
          "Should Manually specify aclnn/aclnn_inner/aclnn_exclude\n"
          "usage: add_modules_sources(OPTYPE optypes ACLNNTYPE aclnntypes)\n"
          "example: add_modules_sources(OPTYPE add ACLNNTYPE aclnn_exclude)"
        )
    endif()
  endif()
endmacro()

# 添加待编译的算子
function(add_need_compile_ops op_name)
  if(NOT NEED_COMPILE_OPS)
    # 为空则不需要更新
    return()
  endif()

  set(NEW_OP_NAMES ${NEED_COMPILE_OPS} ${op_name})
  list(REMOVE_DUPLICATES NEW_OP_NAMES)
  set(NEED_COMPILE_OPS
      ${NEW_OP_NAMES}
      CACHE STRING "Ascend op names to compile" FORCE
    )
endfunction()

function(add_dependent_ops dependent_ops)
  foreach(dep_op ${dependent_ops})
    # 查询依赖算子所在目录
    set(dep_op_path_list "")
    if(ENABLE_EXPERIMENTAL)
      foreach(ops_category ${OPS_CATEGORY_LIST})
        file(GLOB dep_op_path "${PROJECT_SOURCE_DIR}/experimental/${ops_category}/${dep_op}")
        list(APPEND dep_op_path_list ${dep_op_path})
      endforeach()
    endif()
    set(outside_experimental FALSE)
    # 如果非 experimental，或 experimental 下没找到，则去常规目录查找
    if(NOT dep_op_path_list)
      foreach(ops_category ${OPS_CATEGORY_LIST})
        file(GLOB dep_op_path "${PROJECT_SOURCE_DIR}/${ops_category}/${dep_op}")
        list(APPEND dep_op_path_list ${dep_op_path})
      endforeach()
      set(outside_experimental ${ENABLE_EXPERIMENTAL})
    endif()
    # 检查依赖存在
    if(NOT dep_op_path_list)
      message(FATAL_ERROR "dependent operator(${dep_op}) not exists")
    endif()
    list(LENGTH ${dep_op_path_list} find_dep_ops_count)
    if(find_dep_ops_count GREATER 1)
      message(FATAL_ERROR "dependent operator(${dep_op}) is not unique, the found operators:${dep_op_path_list}")
    endif()

    # NEED_COMPILE_OPS 为空表示全部编译，则不需要特意添加目录；但指定experimental时未扫描常规算子，如果依赖常规算子，需要添加目录
    # 已在待编译列表，则不需要加入
    # 已在编译列表，则不需要重复加入
    if((NEED_COMPILE_OPS OR outside_experimental)
        AND (NOT (dep_op IN_LIST NEED_COMPILE_OPS))
        AND (NOT (dep_op IN_LIST COMPILED_OPS))
    )
      if(OPS_ONLY)
        # OPS_ONLY：依赖算子以"实现件"身份编入（无注册的 tiling/infershape 辅助实现 +
        # L0 同源编入），注册/proto/kernel 一律不带；不进 NEED_COMPILE_OPS（不算被编译算子）
        get_property(_dep_done GLOBAL PROPERTY OPS_MATH_DEP_DONE)
        if(dep_op IN_LIST _dep_done)
          continue()
        endif()
        get_filename_component(dep_op_path "${dep_op_path_list}" ABSOLUTE)
        message(STATUS "ops_only: dependency ${dep_op} compiled as impl-only (no registration)")
        set_property(GLOBAL APPEND PROPERTY OPS_MATH_DEP_ONLY_OPS "${dep_op}")
        get_filename_component(dep_op_parent "${dep_op_path}" DIRECTORY)
        get_filename_component(parent_path "${dep_op_parent}" NAME)
        add_subdirectory("${dep_op_path}" "${CMAKE_BINARY_DIR}/dependent-ops/${parent_path}/${dep_op}")
        continue()
      endif()
      # 加入依赖并去重
      add_need_compile_ops("${dep_op}")
      # 添加目录
      get_filename_component(dep_op_path "${dep_op_path_list}" ABSOLUTE)
      get_filename_component(dep_op_parent "${dep_op_path}" DIRECTORY)
      get_filename_component(parent_path "${dep_op_parent}" NAME)
      message(STATUS "add dependent operator: ${parent_path}/${dep_op}, path: ${dep_op_path}")
      add_subdirectory("${dep_op_path}" "${CMAKE_BINARY_DIR}/dependent-ops/${parent_path}/${dep_op}")
    endif()
  endforeach()
endfunction()

# 从两个长度一致的列表中查找相同位置的元素
function(find_value_by_key key_list value_list search_key result)
  list(LENGTH key_list key_list_length)
  list(LENGTH value_list value_list_length)
  if(NOT ${key_list_length} EQUAL ${value_list_length})
    message(FATAL_ERROR "key_list length is ${key_list_length}, value_list length is ${value_list_length}, not equal")
  endif()
  set(found_value "")
  if(key_list_length GREATER 0)
    list(FIND key_list ${search_key} index)
    if(NOT ${index} EQUAL -1)
      list(GET value_list ${index} found_value)
    endif()
  endif()
  set(${result} ${found_value} PARENT_SCOPE)
endfunction()

# 从两个长度一致的列表中收集所有 key 等于 search_key 的位置对应的 value（按出现顺序）
# 同一 key 允许在 key_list 中重复出现，用于一个芯片型号配置多个 tiling 目录的场景
function(find_values_by_key key_list value_list search_key result)
  list(LENGTH key_list key_list_length)
  list(LENGTH value_list value_list_length)
  if(NOT ${key_list_length} EQUAL ${value_list_length})
    message(FATAL_ERROR "key_list length is ${key_list_length}, value_list length is ${value_list_length}, not equal")
  endif()
  set(found_values "")
  set(index 0)
  while(index LESS key_list_length)
    list(GET key_list ${index} key)
    if("${key}" STREQUAL "${search_key}")
      list(GET value_list ${index} value)
      if(NOT "${value}" STREQUAL "")
        list(APPEND found_values ${value})
      endif()
    endif()
    math(EXPR index "${index} + 1")
  endwhile()
  set(${result} "${found_values}" PARENT_SCOPE)
endfunction()

###################################################################################################
# get npuArch by socVersion
# 映射列表 ASCEND_ALL_COMPUTE_UNIT/SOC_TO_ARCH_VALUES 定义在 soc_arch_variables.cmake，两者按位置一一对应
# usage: get_npu_arch_by_soc_version(<soc_version> <out_var>)
# e.g.: get_npu_arch_by_soc_version("ascend910b" npu_arch) -> npu_arch is dav_2201
# 未匹配的 socVersion 返回空串
###################################################################################################
function(get_npu_arch_by_soc_version soc_version npu_arch)
    string(TOLOWER "${soc_version}" soc_version_lower)
    # 平台完整名称归一化到构建使用的短名称，不将别名加入支持芯片列表
    if(soc_version_lower STREQUAL "mc62cm12a" OR soc_version_lower STREQUAL "mc62cm12aa")
        set(soc_version_lower "mc62")
    endif()
    list(FIND ASCEND_ALL_COMPUTE_UNIT ${soc_version_lower} index)
    if(NOT index EQUAL -1)
        list(GET SOC_TO_ARCH_VALUES ${index} mapped_value)
        set(${npu_arch} ${mapped_value} PARENT_SCOPE)
    else()
        set(${npu_arch} "" PARENT_SCOPE)
    endif()
endfunction()

###################################################################################################
# get socVersion list by npuArch（同一 npuArch 可能对应多个 socVersion，如 ascend950 与 ascend350 同为 dav_3510）
# usage: get_soc_version_by_npu_arch(<npu_arch> <out_var>)
# e.g.: get_soc_version_by_npu_arch("dav_3510" soc_list) -> soc_list 为 ascend950;ascend350
# 未匹配的 npuArch 返回空串
###################################################################################################
function(get_soc_version_by_npu_arch npu_arch soc_version)
    set(index 0)
    set(mapped_list)
    foreach(arch ${SOC_TO_ARCH_VALUES})
      if("${npu_arch}" STREQUAL "${arch}")
        list(GET ASCEND_ALL_COMPUTE_UNIT ${index} mapped_value)
        list(APPEND mapped_list ${mapped_value})
      endif()
      math(EXPR index "${index} + 1")
    endforeach()
    if(mapped_list)
        set(${soc_version} ${mapped_list} PARENT_SCOPE)
    else()
        set(${soc_version} "" PARENT_SCOPE)
    endif()
endfunction()


# ------------------------------------------------------------------------------------------------------------
# require_pypto_pro(<op_name>)
#   Require pypto_pro for the current operator. Call at the beginning of an operator's CMakeLists.txt, before
#   registering any host or kernel build rules. If pypto_pro is unavailable in ASCEND_PYTHON_EXECUTABLE, warn
#   and return from the caller's CMakeLists.txt so the whole operator is skipped.
# ------------------------------------------------------------------------------------------------------------
macro(require_pypto_pro op_name)
  get_property(_pypto_pro_checked GLOBAL PROPERTY PYPTO_PRO_CHECKED)
  if(NOT _pypto_pro_checked)
    execute_process(
      COMMAND ${ASCEND_PYTHON_EXECUTABLE} -c
              "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pypto_pro') else 1)"
      RESULT_VARIABLE _pypto_pro_check_result
      OUTPUT_QUIET
      ERROR_QUIET
      )
    if(_pypto_pro_check_result EQUAL 0)
      set_property(GLOBAL PROPERTY PYPTO_PRO_AVAILABLE TRUE)
    else()
      set_property(GLOBAL PROPERTY PYPTO_PRO_AVAILABLE FALSE)
    endif()
    set_property(GLOBAL PROPERTY PYPTO_PRO_CHECKED TRUE)
  endif()

  get_property(_pypto_pro_available GLOBAL PROPERTY PYPTO_PRO_AVAILABLE)
  if(NOT _pypto_pro_available)
    message(WARNING "pypto_pro is unavailable in ${ASCEND_PYTHON_EXECUTABLE}; skip operator ${op_name}.")
    return()
  endif()

  unset(_pypto_pro_checked)
  unset(_pypto_pro_check_result)
  unset(_pypto_pro_available)
endmacro()

# ------------------------------------------------------------------------------------------------------------
# enable_pypto_kernel(<op_file>)
#   Mark an operator whose kernel is written in PyPTO. Call ONCE from the op's CMakeLists.txt, and BEFORE
#   add_all_modules_sources(...) / add_modules_sources(...) (so the tiling logic can read PYPTO_GEN_DIR).
# ------------------------------------------------------------------------------------------------------------
function(enable_pypto_kernel op_file)
  set(_compute_units ${ASCEND_COMPUTE_UNIT})
  list(FILTER _compute_units INCLUDE REGEX ".+")
  if(NOT _compute_units)
    message(FATAL_ERROR "enable_pypto_kernel: ASCEND_COMPUTE_UNIT is empty")
  endif()
  list(GET _compute_units 0 _soc_unit)

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/${op_file}.py")
    set(_op_dir "${CMAKE_CURRENT_SOURCE_DIR}")
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/${op_file}.py")
    get_filename_component(_op_dir "${CMAKE_CURRENT_SOURCE_DIR}/.." REALPATH)
  else()
    message(FATAL_ERROR "enable_pypto_kernel: kernel python file not found: "
                        "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/${op_file}.py")
  endif()
  set(_py "${_op_dir}/op_kernel/${op_file}.py")
  get_filename_component(_op_name "${_op_dir}" NAME)

  list(FIND ASCEND_OP_NAME ${_op_name} _op_index)
  if(NOT "${ASCEND_OP_NAME}" STREQUAL "" AND _op_index EQUAL -1)
    return()
  endif()

  set(_gen "${CMAKE_BINARY_DIR}/binary/${_soc_unit}/${op_file}_pypto_gen")

  message(STATUS "pypto codegen: ${op_file} -> ${_gen}")
  execute_process(
    COMMAND ${ASCEND_PYTHON_EXECUTABLE} ${OPS_MATH_DIR}/scripts/util/pypto_codegen.py
            --py-file "${_py}" --out-dir "${_gen}"
            --op-file "${op_file}" --soc "${_soc_unit}"
    RESULT_VARIABLE _rc
    )
  if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "pypto codegen failed for ${op_file} (exit ${_rc})")
  endif()

  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_py})

  set(PYPTO_GEN_DIR ${_gen} PARENT_SCOPE)
  set(_gen_dirs ${${_op_name}_pypto_gen_dirs})
  list(APPEND _gen_dirs ${_gen})
  list(REMOVE_DUPLICATES _gen_dirs)
  set(${_op_name}_pypto_gen_dirs "${_gen_dirs}" CACHE INTERNAL "pypto gen dirs for op ${_op_name}")
  set_property(GLOBAL APPEND PROPERTY PYPTO_ENABLED_OPS ${op_file})
endfunction()

# ------------------------------------------------------------------------------------------------------------
# pypto_soc_to_arch(<soc> <out_var>)
#   soc -> pypto arch token (__NPU_ARCH__ version). pypto-pro only supports dav-3510 ("3510").
# ------------------------------------------------------------------------------------------------------------
function(pypto_soc_to_arch soc out_var)
  string(TOLOWER "${soc}" _soc)
  if(_soc STREQUAL "ascend950")
    set(${out_var} "3510" PARENT_SCOPE)
  else()
    set(${out_var} "" PARENT_SCOPE)
  endif()
endfunction()

# ------------------------------------------------------------------------------------------------------------
# pypto_jit_arch_env(<soc> <out_var>)
# ------------------------------------------------------------------------------------------------------------
function(pypto_jit_arch_env soc out_var)
  set(${out_var} "" PARENT_SCOPE)
  get_property(_pypto_ops GLOBAL PROPERTY PYPTO_ENABLED_OPS)
  if(NOT _pypto_ops)
    return()
  endif()
  pypto_soc_to_arch("${soc}" _arch)
  if(NOT _arch)
    message(WARNING "pypto: no arch mapping for soc '${soc}'; leaving PYPTOPRO_JIT_ARCH unset.")
    return()
  endif()
  set(${out_var} export PYPTOPRO_JIT_ARCH=${_arch} && PARENT_SCOPE)
endfunction()

# ------------------------------------------------------------------------------------------------------------
# pypto_include_tiling_gen()
#   将 PyPTO codegen 目录(PYPTO_GEN_DIR)以 target_include_directories 的方式注入
#   tiling 目标的 include 路径。目标级 include 跨目录安全（CMake targets 全局可见），
#   仅要求 CMake 3.16；tiling 源文件需显式 include 生成的 *_tilingkey.h / *_tiling.h。
#   替代旧方案（set_source_files_properties + TARGET_DIRECTORY，需 CMake >= 3.18）。
# ------------------------------------------------------------------------------------------------------------
function(pypto_include_tiling_gen)
  if(NOT DEFINED PYPTO_GEN_DIR)
    return()
  endif()
  if(NOT TARGET ${OPHOST_NAME}_tiling_obj)
    return()
  endif()
  target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${PYPTO_GEN_DIR})
endfunction()

function(add_tiling_sources tiling_dir disable_in_opp)
  if(NOT disable_in_opp)
    set(disable_in_opp FALSE)
  endif()
  if(NOT BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG AND disable_in_opp)
    message(STATUS "don't need add tiling sources")
    return()
  endif()

  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
  # tiling_dir 支持传入单个目录或目录列表（一个芯片型号可配置多个目录），
  # 逐目录拼接 glob 模式，避免列表展开后路径与通配符错位
  set(_tiling_globs ${SOURCE_DIR}/op_host/*_tiling*.cpp)
  foreach(_tiling_sub_dir IN LISTS tiling_dir)
    if(NOT "${_tiling_sub_dir}" STREQUAL "")
      list(APPEND _tiling_globs ${SOURCE_DIR}/op_host/${_tiling_sub_dir}/*_tiling*.cpp)
    endif()
  endforeach()
  file(GLOB OPTILING_SRCS ${_tiling_globs})

  if(OPTILING_SRCS)
    add_tiling_modules()
    # 注入 PyPTO codegen 头文件的 include 路径（CMake 3.16 兼容；源文件显式 include）
    pypto_include_tiling_gen()
    target_sources(${OPHOST_NAME}_tiling_obj PRIVATE ${OPTILING_SRCS})
  endif()
endfunction()

# usage: add_all_modules_sources(OPTYPE ACLNNTYPE DEPENDENCIES COMPUTE_UNIT TILING_DIR DISABLE_IN_OPP)
# ACLNNTYPE 支持类型aclnn/aclnn_inner/aclnn_exclude
# OPTYPE 和 ACLNNTYPE 需一一对应
# DEPENDENCIES 指定依赖的算子名称列表，如果开启 experimental，则会优先加载 experimental 下的算子
# COMPUTE_UNIT 支持soc与npuArch混配，逐项转换为arch后匹配，同arch的soc共享tiling目录
# TILING_DIR 与COMPUTE_UNIT按位置一一对应；同一arch可配对多个目录，重复目录自动去重
#            示例：COMPUTE_UNIT dav_2201 dav_2201 ascend950 TILING_DIR arch22 arch22_common arch35
#            多目录中算子注册只能存在于一个目录，其余目录仅放公共tiling代码
# DISABLE_IN_OPP 设置是否在opp包中编译tiling文件，布尔类型：TRUE，FALSE
macro(add_all_modules_sources)
  set(oneValueArgs DISABLE_IN_OPP HOSTCPU)
  set(multiValueArgs OPTYPE ACLNNTYPE DEPENDENCIES COMPUTE_UNIT TILING_DIR)

  cmake_parse_arguments(MODULE "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

  add_opbase_modules()

  # 获取算子层级目录名称，判断是否编译该算子
  get_filename_component(OP_NAME ${SOURCE_DIR} NAME)
  # OPS_ONLY 依赖身份：只编无注册的实现件，不计入 COMPILED_OPS（注册/proto/kernel 不产出）
  get_property(_dep_only_ops GLOBAL PROPERTY OPS_MATH_DEP_ONLY_OPS)
  if(OPS_ONLY AND OP_NAME IN_LIST _dep_only_ops)
    get_property(_dep_done GLOBAL PROPERTY OPS_MATH_DEP_DONE)
    if(OP_NAME IN_LIST _dep_done)
      return()
    endif()
    set_property(GLOBAL APPEND PROPERTY OPS_MATH_DEP_DONE "${OP_NAME}")
    add_opapi_l0_sources("${SOURCE_DIR}")
    add_dependent_ops("${MODULE_DEPENDENCIES}")
    add_dependency_impl_sources("${SOURCE_DIR}")
    return()
  endif()

  if(NEED_COMPILE_OPS AND (NOT OP_NAME IN_LIST NEED_COMPILE_OPS))
    # NEED_COMPILE_OPS 为空表示全部编译；部分编译时未选中算子的 L0 不编入（由 libopapi_math.so 动态提供）。
    # UT 链接自包含或基础库缺失时须保持全量 L0，否则跨算子 l0op 引用未定义
    if(OPS_MATH_L0_FULL)
      add_opapi_l0_sources("${SOURCE_DIR}")
    endif()
    return()
  endif()

  if(OP_NAME IN_LIST COMPILED_OPS)
    # 已经编译过，忽略
    message(STATUS "already compiled ${OP_NAME}, skip")
    return()
  endif()

  # 记录全局的COMPILED_OPS和COMPILED_OP_DIRS，其中COMPILED_OP_DIRS只记录到算子名，例如math/abs
  set(COMPILED_OPS
      ${COMPILED_OPS} ${OP_NAME}
      CACHE STRING "Compiled Ops" FORCE
    )
  set(COMPILED_OP_DIRS
      ${COMPILED_OP_DIRS} ${SOURCE_DIR}
      CACHE STRING "Compiled Ops Dirs" FORCE
    )

  # 添加依赖算子
  add_dependent_ops("${MODULE_DEPENDENCIES}")

  # opapi l0 随算子编译：未被选中（含非依赖）的算子其 L0 实现不编入 opapi
  add_opapi_l0_sources("${SOURCE_DIR}")

  file(GLOB OPAPI_HEADERS ${SOURCE_DIR}/op_api/aclnn_*.h)
  if(OPAPI_HEADERS)
    target_sources(${OPHOST_NAME}_aclnn_exclude_headers INTERFACE ${OPAPI_HEADERS})
  endif()

  file(GLOB OPAPI_L2_SRCS ${SOURCE_DIR}/op_api/aclnn_*.cpp)
  if(OPAPI_L2_SRCS)
    add_opapi_modules()
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE ${OPAPI_L2_SRCS})
  endif()

  file(GLOB OPINFER_SRCS ${SOURCE_DIR}/op_host/*_infershape*.cpp)
  if(OPINFER_SRCS)
    add_infer_modules()
    target_sources(${OPHOST_NAME}_infer_obj PRIVATE ${OPINFER_SRCS})
  endif()

  # COMPUTE_UNIT支持soc与arch混配；统一转为arch后收集全部配对目录，供Host和UT共用
  set(_arch_keys "")
  foreach(_unit IN LISTS MODULE_COMPUTE_UNIT)
    get_npu_arch_by_soc_version("${_unit}" _unit_arch)
    if(_unit_arch)
      list(APPEND _arch_keys "${_unit_arch}")
    else()
      string(TOLOWER "${_unit}" _unit_lower)
      list(APPEND _arch_keys "${_unit_lower}")
    endif()
  endforeach()
  get_npu_arch_by_soc_version("${ASCEND_COMPUTE_UNIT}" _cur_key)
  # 未登记的soc仍按字面值匹配显式声明，避免丢失其Host和UT的tiling目录
  if(NOT _cur_key)
    string(TOLOWER "${ASCEND_COMPUTE_UNIT}" _cur_key)
  endif()
  find_values_by_key("${_arch_keys}" "${MODULE_TILING_DIR}" "${_cur_key}" TILING_SOC_DIR)
  list(REMOVE_DUPLICATES TILING_SOC_DIR)
  unset(_arch_keys)
  unset(_unit)
  unset(_unit_arch)
  unset(_unit_lower)
  unset(_cur_key)
  add_tiling_sources("${TILING_SOC_DIR}" "${MODULE_DISABLE_IN_OPP}")

  file(GLOB AICPU_SRCS ${SOURCE_DIR}/op_kernel_aicpu/*_aicpu.cpp)
  file(GLOB AICPU_OP_DEF_SRCS ${SOURCE_DIR}/op_kernel_aicpu/*_aicpu_def.cpp)
  file(GLOB AICPU_JSON_FILES ${SOURCE_DIR}/op_kernel_aicpu/*.json)

  # AICPU built-in package manifest: check if this op is allowed in built-in package
  # Only affects device-side AICPU (.so + json); host constant folding is not affected.
  # Key is op name (e.g. "log", "cumsum")
  set(_AICPU_BUILTIN_PKG_ALLOWED OFF)
  if(AICPU_BUILTIN_PACKAGE_FORCE_ALL)
    set(_AICPU_BUILTIN_PKG_ALLOWED ON)
  else()
    foreach(_entry ${AICPU_BUILTIN_PACKAGE_MANIFEST})
      if(_entry STREQUAL "${OP_NAME}=ON")
        set(_AICPU_BUILTIN_PKG_ALLOWED ON)
        break()
      endif()
    endforeach()
  endif()

  if(AICPU_OP_DEF_SRCS AND (ENABLE_CUSTOM OR _AICPU_BUILTIN_PKG_ALLOWED))
    set_property(GLOBAL APPEND PROPERTY AICPU_OPDEF_FILES ${AICPU_OP_DEF_SRCS})
  endif()
  if(AICPU_JSON_FILES AND (ENABLE_CUSTOM OR _AICPU_BUILTIN_PKG_ALLOWED))
    set_property(GLOBAL APPEND PROPERTY AICPU_JSON_FILES ${AICPU_JSON_FILES})
  endif()

  if(AICPU_SRCS AND NOT DISABLE_AICPU)
    if(ENABLE_CUSTOM)
      if(NOT BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
        add_aicpu_kernel_modules()
        target_sources(${OPHOST_NAME}_aicpu_obj PRIVATE ${AICPU_SRCS})
      else()
        add_aicpu_cust_kernel_modules(${OP_NAME} "${AICPU_SRCS}")
      endif()
    elseif(_AICPU_BUILTIN_PKG_ALLOWED AND BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
      add_aicpu_cust_kernel_modules(${OP_NAME} "${AICPU_SRCS}")
    endif()
  endif()

  # Host-side constant folding: compile aicpu source as x86 OBJECT for libopconstant_folding_math.so
  # Only enabled when HOSTCPU TRUE is passed to add_all_modules_sources
  # Not subject to manifest control — preserves existing behavior
  if(MODULE_HOSTCPU AND BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG AND NOT ENABLE_CUSTOM)
    file(GLOB AICPU_HOST_SRCS ${SOURCE_DIR}/op_kernel_aicpu/*_aicpu.cpp)
    if(AICPU_HOST_SRCS)
      set(HOST_OBJ_NAME ${OP_NAME}_host_const_obj)
      add_aicpu_host_kernel_modules(${HOST_OBJ_NAME})
      target_sources(${HOST_OBJ_NAME} PRIVATE ${AICPU_HOST_SRCS})
    endif()
  endif()

  if(MODULE_OPTYPE)
    list(LENGTH MODULE_OPTYPE OpTypeLen)
    list(LENGTH MODULE_ACLNNTYPE AclnnTypeLen)
    if(NOT ${OpTypeLen} EQUAL ${AclnnTypeLen})
      message(FATAL_ERROR "OPTYPE AND ACLNNTYPE Should be One-to-One")
    endif()
    math(EXPR index "${OpTypeLen} - 1")
    foreach(i RANGE ${index})
      list(GET MODULE_OPTYPE ${i} OpType)
      list(GET MODULE_ACLNNTYPE ${i} AclnnType)
      if(${AclnnType} STREQUAL "aclnn"
         OR ${AclnnType} STREQUAL "aclnn_inner"
         OR ${AclnnType} STREQUAL "aclnn_exclude"
        )
        file(GLOB OPDEF_SRCS ${SOURCE_DIR}/op_host/${OpType}_def*.cpp)
        add_ext_def_sources()
        if(OPDEF_SRCS)
          target_sources(${OPHOST_NAME}_opdef_${AclnnType}_obj INTERFACE ${OPDEF_SRCS})
        endif()
      else()
        message(FATAL_ERROR "ACLNN TYPE UNSUPPORTED, ONLY SUPPORT aclnn/aclnn_inner/aclnn_exclude")
      endif()
    endforeach()
  else()
    file(GLOB OPDEF_SRCS ${SOURCE_DIR}/op_host/*_def*.cpp)
    add_ext_def_sources()
    if(OPDEF_SRCS)
      message(
        FATAL_ERROR
          "Should Manually specify aclnn/aclnn_inner/aclnn_exclude\n"
          "usage: add_all_modules_sources(OPTYPE optypes ACLNNTYPE aclnntypes)\n"
          "example: add_all_modules_sources(OPTYPE add ACLNNTYPE aclnn_exclude)"
        )
    endif()
  endif()

  # 有 op_dsl/<op>.py 的算子接入 DSL 编译
  if(EXISTS "${SOURCE_DIR}/op_dsl/${OP_NAME}.py")
    enable_cannbotdsl_kernel(${OP_NAME} "${SOURCE_DIR}/op_dsl" "${MODULE_ACLNNTYPE}")
  endif()

  file(GLOB_RECURSE OP_GRAPH_SRCS ${SOURCE_DIR}/op_graph/*.cpp)
  if(OP_GRAPH_SRCS)
    add_op_graph_modules()
    target_sources(${GRAPH_PLUGIN_NAME}_obj PRIVATE ${OP_GRAPH_SRCS})
  endif()

  file(GLOB OP_GRAPH_PROTO_HEADERS ${SOURCE_DIR}/op_graph/*_proto*.h)
  if(OP_GRAPH_PROTO_HEADERS)
    target_sources(${GRAPH_PLUGIN_NAME}_proto_headers INTERFACE ${OP_GRAPH_PROTO_HEADERS})
  endif()

  #添加plugin文件
  file(GLOB ONNX_PLUGIN_SRCS ${SOURCE_DIR}/framework/*_onnx_plugin.cpp)
  if (ONNX_PLUGIN_SRCS)
    add_onnx_plugin_modules()
    target_sources(${ONNX_PLUGIN_NAME}_obj PRIVATE ${ONNX_PLUGIN_SRCS})
  endif()

  # 添加tf_plugin文件
  file(GLOB TF_PLUGIN_SRCS ${SOURCE_DIR}/framework/*_tf_plugin.cpp)
  if (TF_PLUGIN_SRCS)
    if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG AND NOT ENABLE_TEST)
      target_sources(${TF_PLUGIN_NAME}_obj PRIVATE ${TF_PLUGIN_SRCS})
    endif()
  endif()

  # 添加所有的UT
  add_all_ut_sources(UT_TILING_DIR "${TILING_SOC_DIR}" OP_NAME ${OP_NAME})
endmacro()

# usage: add_all_ut_sources()
# UT_TILING_DIR 支持多个目录（宏内 ${ARGN} 会按分号重新展开，须声明为多值参数才能保留完整列表）
macro(add_all_ut_sources)
  set(oneValueArgs OP_NAME)
  set(multiValueArgs UT_TILING_DIR)
  cmake_parse_arguments(MODULE "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
  if(UT_TEST_ALL OR OP_API_UT)
    add_modules_ut_sources(UT_NAME ${OP_API_MODULE_NAME} MODE PRIVATE DIR ${SOURCE_DIR}/tests/ut/op_api TILING_DIR ${MODULE_UT_TILING_DIR})
  endif()

  if(UT_TEST_ALL OR OP_HOST_UT)
    add_modules_ut_sources(UT_NAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${SOURCE_DIR}/tests/ut/op_host TILING_DIR ${MODULE_UT_TILING_DIR})
    add_modules_ut_sources(UT_NAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE DIR ${SOURCE_DIR}/tests/ut/op_host TILING_DIR ${MODULE_UT_TILING_DIR})
    add_modules_ut_sources(UT_NAME ${OP_FRAMEWORK_MODULE_NAME} MODE PRIVATE DIR ${SOURCE_DIR}/tests/ut/framework TILING_DIR ${MODULE_UT_TILING_DIR})
  endif()

  if(UT_TEST_ALL OR OP_GRAPH_UT)
    add_modules_ut_sources(UT_NAME ${OP_GRAPH_MODULE_NAME} MODE PRIVATE DIR ${SOURCE_DIR}/tests/ut/op_graph TILING_DIR ${MODULE_UT_TILING_DIR})
  endif()

  if(UT_TEST_ALL OR OP_KERNEL_AICPU_UT)
    add_aicpu_op_test_case(${MODULE_OP_NAME})
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/CMakeLists.txt")
    add_subdirectory(${SOURCE_DIR}/op_kernel)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/op_kernel/CMakeLists.txt")
    add_subdirectory(${SOURCE_DIR}/tests/ut/op_kernel)
  endif()

  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/op_kernel_aicpu/CMakeLists.txt")
    add_subdirectory(${SOURCE_DIR}/tests/ut/op_kernel_aicpu)
  endif()
endmacro()

# ######################################################################################################################
# get op_type from *_def.cpp
# ######################################################################################################################
function(get_op_type_from_op_name OP_NAME OP_TYPE)
  execute_process(
    COMMAND
      find ${OP_DIR} -name ${OP_NAME}_def.cpp -exec grep OP_ADD {} \;
    OUTPUT_VARIABLE op_type
    )
  if(NOT op_type)
    set(op_type "")
  else()
    string(REGEX REPLACE "[\t ]*OP_ADD\\([\t ]*" "" op_type ${op_type})
    string(REGEX REPLACE "[\t ]*\\).*$" "" op_type ${op_type})
  endif()
  set(${OP_TYPE}
      ${op_type}
      PARENT_SCOPE
    )
endfunction()

# usage: add_kernel_sources(OPTYPE)
# 1.调用asc_opc 工具 编译二进制kernel时， --simplified_key_mode/--impl_mode 选项中填写的值。
# 2.调用asc_opc工具 算子名.py 中auto_sync与compile_option中的配置项。
# 格式如下所示：
# [KERNEL_SRC op_name.cpp]          算子入口文件，缺省为算子名.cpp
# [COMPUTE_UNITS ascendxx/dav_xxxx] 支持soc与npuArch混配，缺省为全部芯片
#                                 soc精确匹配，arch覆盖其下全部soc；同一算子同一arch不能混用两种声明形式
# [SIMPLIFIED_KEY 0/None]           缺省为0，最终的编译参数则是--simplified_key_mode=0，若设置为None，则不会携带该参数
# [AUTO_SYNC false]                 同步选项，缺省为true
# [IMPL_MODE high_performance]      高性能模式，缺省为high_performance[,optional] [optional]是可选的
# [OPTIONS "option1" "option2"]     其他编译选项
function(add_kernel_sources)
  set(oneValueArgs KERNEL_SRC SIMPLIFIED_KEY AUTO_SYNC IMPL_MODE)
  set(multiValueArgs COMPUTE_UNITS OPTIONS)
  cmake_parse_arguments(MODULE "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
  get_filename_component(PARENT_DIR ${SOURCE_DIR} DIRECTORY)
  get_filename_component(OP_NAME ${PARENT_DIR} NAME)
  set(OP_DIR ${PARENT_DIR})
  set(op_type "")
  get_op_type_from_op_name("${OP_NAME}" op_type)

  set(_kernel_src_provided FALSE)
  if(NOT MODULE_KERNEL_SRC)
    set(MODULE_KERNEL_SRC "${OP_NAME}")
  else()
    string(REGEX REPLACE "\\.cpp$" "" MODULE_KERNEL_SRC "${MODULE_KERNEL_SRC}")
    set(_kernel_src_provided TRUE)
  endif()

  set(simplified_key ${MODULE_SIMPLIFIED_KEY})
  set(auto_sync ${MODULE_AUTO_SYNC})
  set(impl_mode ${MODULE_IMPL_MODE})
  set(options ${MODULE_OPTIONS})
  # Device-side kernel code may call deprecated AscendC interfaces; keep those
  # deprecation warnings from failing the build even when -Werror is specified.
  if(NOT "-Wno-error=deprecated-declarations" IN_LIST options)
    list(APPEND options "-Wno-error=deprecated-declarations")
  endif()

  if(NOT simplified_key)
    set(simplified_key "0")
  else()
    string(TOLOWER "${simplified_key}" simplified_key_lower)
    if(simplified_key_lower STREQUAL "none")
      set(simplified_key "None")
    endif()
  endif()

  if(NOT impl_mode)
    set(impl_mode "high_performance,optional")
  endif()

  set(auto_sync_option "")
  string(TOLOWER "${auto_sync}" auto_sync)
  if(auto_sync STREQUAL "false")
    set(auto_sync_option ${auto_sync})
  endif()

  string(JOIN "," unit_options ${options})

  # 支持芯片过滤：仅 COMPUTE_UNITS，支持 soc（ascend950 等）与 npuArch（dav_3510 等）混配：
  # soc 条目精确匹配当前芯片，npuArch 条目按 arch 匹配覆盖该 arch 下全部 soc，未配置视为全部支持。
  # 同一算子同一 arch 不允许 npuArch 条目与其下 soc 条目混用（要么逐个声明其下 soc，要么仅声明 npuArch），
  # 以 soc:<arch>/arch:<arch> 形式跨段记录声明，发现两种形式并存即配置冲突，编译期报错
  set(_arch_explicit "")
  set(_decl "${_aks_decl_${OP_NAME}}")
  if(MODULE_COMPUTE_UNITS)
    foreach(_unit IN LISTS MODULE_COMPUTE_UNITS)
      get_npu_arch_by_soc_version("${_unit}" _seg_arch)
      if(_seg_arch)
        set(_mine "soc:${_seg_arch}")
        set(_foe "arch:${_seg_arch}")
      else()
        string(TOLOWER "${_unit}" _seg_arch)
        set(_mine "arch:${_seg_arch}")
        set(_foe "soc:${_seg_arch}")
        list(APPEND _arch_explicit "${_seg_arch}")
      endif()
      if("${_foe}" IN_LIST _decl)
        message(FATAL_ERROR
                "add_kernel_sources: op ${OP_NAME} COMPUTE_UNITS declaration conflict: npuArch entry "
                "and soc entry \"${_unit}\" are both declared for arch \"${_seg_arch}\"; the "
                "declaration form must be consistent per arch, either list all its soc versions "
                "or only the npuArch")
      elseif(NOT "${_mine}" IN_LIST _decl)
        list(APPEND _decl "${_mine}")
      endif()
    endforeach()
    set(_aks_decl_${OP_NAME} "${_decl}" PARENT_SCOPE)

    # 命中：精确 soc 命中，或显式 npuArch 条目覆盖当前芯片 arch
    get_npu_arch_by_soc_version("${ASCEND_COMPUTE_UNIT}" _cur_arch)
    if(NOT ("${ASCEND_COMPUTE_UNIT}" IN_LIST MODULE_COMPUTE_UNITS
            OR "${_cur_arch}" IN_LIST _arch_explicit))
      return()
    endif()
  else()
    set(MODULE_COMPUTE_UNITS "ALL")
  endif()

  # 按当前soc和归一化源路径检测重叠，覆盖ALL段与显式soc段，以及隐式默认源
  get_filename_component(_kernel_src_path "${MODULE_KERNEL_SRC}" ABSOLUTE BASE_DIR "${SOURCE_DIR}")
  set(_sources_var "_aks_sources_${OP_NAME}_${ASCEND_COMPUTE_UNIT}")
  if("${_kernel_src_path}" IN_LIST ${_sources_var})
    message(FATAL_ERROR
            "add_kernel_sources: op ${OP_NAME} KERNEL_SRC \"${MODULE_KERNEL_SRC}\" registered "
            "duplicated on \"${ASCEND_COMPUTE_UNIT}\"; merge overlapping COMPUTE_UNITS segments")
  endif()
  list(APPEND ${_sources_var} "${_kernel_src_path}")
  set(${_sources_var} "${${_sources_var}}" PARENT_SCOPE)

  if(MODULE_COMPUTE_UNITS STREQUAL "ALL")
    set(target_compute_units "ALL")
  else()
    set(target_compute_units "${ASCEND_COMPUTE_UNIT}")
  endif()

  if(_kernel_src_provided)
    list(APPEND KERNEL_SRC_LIST "${op_type} ${target_compute_units} ${MODULE_KERNEL_SRC}")
    set(KERNEL_SRC_LIST ${KERNEL_SRC_LIST} CACHE INTERNAL "kernel_src")
  endif()
  list(APPEND SIMPLIFIED_KEY_LIST "${op_type} ${target_compute_units} ${simplified_key}")
  list(APPEND IMPL_MODE_LIST "${op_type} ${target_compute_units} ${impl_mode}")
  set(SIMPLIFIED_KEY_LIST ${SIMPLIFIED_KEY_LIST} CACHE INTERNAL "simplified_key")
  set(IMPL_MODE_LIST ${IMPL_MODE_LIST} CACHE INTERNAL "impl_mode")

  if(auto_sync_option STREQUAL "false")
    list(APPEND AUTO_SYNC_LIST "${op_type} ${target_compute_units} ${auto_sync_option}")
    set(AUTO_SYNC_LIST ${AUTO_SYNC_LIST} CACHE INTERNAL "auto_sync")
  endif()
  if(unit_options)
    list(APPEND OPTION_LIST "${op_type} ${target_compute_units} ${unit_options}")
    set(OPTION_LIST ${OPTION_LIST} CACHE INTERNAL "options")
  endif()

endfunction()

# usage: add_graph_plugin_sources()
macro(add_graph_plugin_sources)
  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

  # 获取算子层级目录名称，判断是否编译该算子
  get_filename_component(PARENT_DIR ${SOURCE_DIR} DIRECTORY)
  get_filename_component(OP_NAME ${PARENT_DIR} NAME)
  if(NEED_COMPILE_OPS AND (NOT ${OP_NAME} IN_LIST NEED_COMPILE_OPS))
    return()
  endif()

  file(GLOB_RECURSE OP_GRAPH_SRCS ${SOURCE_DIR}/*.cpp)

  if(OP_GRAPH_SRCS)
    add_op_graph_modules()
    target_sources(${GRAPH_PLUGIN_NAME}_obj PRIVATE ${OP_GRAPH_SRCS})
  endif()

  file(GLOB OP_GRAPH_PROTO_HEADERS ${SOURCE_DIR}/*_proto*.h)
  if(OP_GRAPH_PROTO_HEADERS)
    target_sources(${GRAPH_PLUGIN_NAME}_proto_headers INTERFACE ${OP_GRAPH_PROTO_HEADERS})
  endif()
endmacro()

# ######################################################################################################################
# get operating system info
# ######################################################################################################################
function(get_system_info SYSTEM_INFO)
  if(UNIX)
    execute_process(
      COMMAND
        grep -i ^id= /etc/os-release
      OUTPUT_VARIABLE TEMP
      )
    string(REGEX REPLACE "\n|id=|ID=|\"" "" SYSTEM_NAME ${TEMP})
    set(${SYSTEM_INFO}
        ${SYSTEM_NAME}_${CMAKE_SYSTEM_PROCESSOR}
        PARENT_SCOPE
      )
  elseif(WIN32)
    message(STATUS "System is Windows. Only for pre-build.")
  else()
    message(FATAL_ERROR "${CMAKE_SYSTEM_NAME} not support.")
  endif()
endfunction()

# ######################################################################################################################
# add compile options, e.g.: -g -O0
# ######################################################################################################################
function(add_ops_compile_options OP_TYPE)
  cmake_parse_arguments(OP_COMPILE "" "OP_TYPE" "COMPUTE_UNIT;OPTIONS" ${ARGN})
  execute_process(
    COMMAND
      ${ASCEND_PYTHON_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/util/ascendc_gen_options.py
      ${ASCEND_AUTOGEN_PATH}/${CUSTOM_COMPILE_OPTIONS} ${OP_TYPE} ${OP_COMPILE_COMPUTE_UNIT} ${OP_COMPILE_OPTIONS}
    RESULT_VARIABLE EXEC_RESULT
    OUTPUT_VARIABLE EXEC_INFO
    ERROR_VARIABLE EXEC_ERROR
    )
  if(${EXEC_RESULT})
    message("add ops compile options info: ${EXEC_INFO}")
    message("add ops compile options error: ${EXEC_ERROR}")
    message(FATAL_ERROR "add ops compile options failed!")
  endif()
endfunction()

# ######################################################################################################################
# check whether the compiled operators meet expectations
# ######################################################################################################################
function(check_compiled_ops)
  # common/src/framework 下的 onnx 插件无独立算子目录，--ops=<此类插件> 时 COMPILED_OPS 为空会 FATAL；
  # 主动扫描这些插件，按文件名注入算子名到 COMPILED_OPS（仅用于校验通过，不改变实际编译范围，
  # common 插件源码本就由 add_onnx_plugin_sources 无条件 glob 编进 oponnx_plugin_math_obj）
  file(GLOB _fw_onnx_plugin_srcs ${OPS_MATH_DIR}/common/src/framework/*_onnx_plugin.cpp)
  foreach(_plugin_src ${_fw_onnx_plugin_srcs})
    get_filename_component(_plugin_name ${_plugin_src} NAME_WE)
    string(REGEX REPLACE "_onnx_plugin$" "" _op_name "${_plugin_name}")
    if(_op_name AND NOT _op_name IN_LIST COMPILED_OPS)
      set(COMPILED_OPS ${COMPILED_OPS} ${_op_name} CACHE STRING "Compiled Ops" FORCE)
    endif()
  endforeach()

  # 公共目录白名单，这些目录不是算子，不需要检查
  set(COMMON_DIRS "common")

  # 过滤掉公共目录，得到真正需要编译的算子列表
  set(real_ops_to_compile)
  foreach(op_name IN LISTS NEED_COMPILE_OPS)
    if(NOT op_name IN_LIST COMMON_DIRS)
      list(APPEND real_ops_to_compile ${op_name})
    endif()
  endforeach()

  # 用户显式指定了算子但过滤后为空（即只指定了公共目录），无需检查算子编译结果，直接返回；
  # 未指定算子（全量编译）时不提前返回，继续走 COMPILED_OPS 空时的 FATAL_ERROR 兜底
  if(NEED_COMPILE_OPS AND NOT real_ops_to_compile)
    return()
  endif()

  message(STATUS "Ops for this compilation contains: ${COMPILED_OPS}")
  if(COMPILED_OPS STREQUAL "")
    message(FATAL_ERROR "Specified ops not found in this depository, please check --ops parameter")
  endif()

  # 未指定算子，全部编译
  if(NOT NEED_COMPILE_OPS)
    return()
  endif()

  # 指定了但未参与编译的算子，即为无效算子名，应该报错
  set(not_compiled_ops)
  foreach(op_name IN LISTS real_ops_to_compile)
    if(NOT op_name IN_LIST COMPILED_OPS)
      list(APPEND not_compiled_ops ${op_name})
    endif()
  endforeach()

  if(NOT not_compiled_ops)
    return()
  endif()

  list(JOIN not_compiled_ops "," not_compiled_ops_str)
  if(ENABLE_EXPERIMENTAL)
    message(FATAL_ERROR
      "Specified ops(${not_compiled_ops_str}) not found in experimental, please check --ops parameter"
    )
  else()
    message(FATAL_ERROR
      "Specified ops(${not_compiled_ops_str}) not found in this depository, please check --ops parameter"
    )
  endif()
endfunction()

function(protobuf_generate_external comp c_var h_var)
  if (NOT ARGN)
    message(SEND_ERROR "Error: protobuf_generate() called without any proto files")
    return()
  endif()

  set(${c_var})
  set(${h_var})
  set(_add_target FALSE)

  set(extra_option "")
  foreach(arg ${ARGN})
    if ("${arg}" MATCHES "--proto_path")
      set(extra_option ${arg})
    endif()
  endforeach()

  foreach(file ${ARGN})
    if ("${file}" STREQUAL "TARGET")
      set(_add_target TRUE)
      continue()
    endif()

    if ("${file}" MATCHES "--proto_path")
      continue()
    endif()

    get_filename_component(abs_file ${file} ABSOLUTE)
    get_filename_component(file_name ${file} NAME_WE)
    get_filename_component(file_dir ${abs_file} PATH)
    get_filename_component(parent_subdir ${file_dir} NAME)

    if ("${parent_subdir}" STREQUAL "proto")
      set(proto_output_path ${CMAKE_BINARY_DIR}/proto/${comp}/proto)
    else()
      set(proto_output_path ${CMAKE_BINARY_DIR}/proto/${comp}/proto/${parent_subdir})
    endif()
    list(APPEND ${c_var} "${proto_output_path}/${file_name}.pb.cc")
    list(APPEND ${h_var} "${proto_output_path}/${file_name}.pb.h")

    add_custom_command(
      OUTPUT "${proto_output_path}/${file_name}.pb.cc" "${proto_output_path}/${file_name}.pb.h"
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
      COMMAND ${CMAKE_COMMAND} -E make_directory "${proto_output_path}"
      COMMAND ${CMAKE_COMMAND} -E echo "generate proto cpp_out ${comp} by ${abs_file}"
      COMMAND ${Protobuf_PROTOC_EXECUTABLE} -I${file_dir} ${extra_option} --cpp_out=${proto_output_path} ${abs_file}
      DEPENDS ${abs_file} host_protoc
      COMMENT "Running C++ protocol buffer compiler on ${file}" VERBATIM)
  endforeach()

    if (_add_target)
      add_custom_target(
        ${comp} DEPENDS ${${c_var}} ${${h_var}})
    endif()

    set_source_files_properties(${${c_var}} ${${h_var}} PROPERTIES GENERATED TRUE)
    set(${c_var} ${${c_var}} PARENT_SCOPE)
    set(${h_var} ${${h_var}} PARENT_SCOPE)
endfunction()


function(get_op_type_from_binary_json BINARY_JSON OP_TYPE)
  execute_process(COMMAND grep -w op_type ${BINARY_JSON} OUTPUT_VARIABLE op_type)
  string(REGEX REPLACE "\"op_type\"" "" op_type ${op_type})
  string(REGEX MATCH "\".+\"" op_type ${op_type})
  string(REGEX REPLACE "\"" "" op_type ${op_type})

  set(${OP_TYPE} ${op_type} PARENT_SCOPE)
endfunction()

macro(add_onnx_plugin_sources)
  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

  file(GLOB ONNX_PLUGIN_SRCS ${SOURCE_DIR}/*_onnx_plugin.cpp)
  if (ONNX_PLUGIN_SRCS)
    add_onnx_plugin_modules()
    target_sources(${ONNX_PLUGIN_NAME}_obj PRIVATE ${ONNX_PLUGIN_SRCS})
  else()
    message(WARNING "No onnx plugin source files found in ${SOURCE_DIR}")
  endif()
endmacro()

# TF plugin 初始化函数（顶层调用一次，内部条件检查）
function(init_tf_plugin_modules)
  # 条件不满足，直接返回，不创建 OBJECT 库（零浪费）
  if(NOT BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG OR ENABLE_TEST)
    return()
  endif()

  # 条件满足，生成 TF protobuf
  set(tf_proto_srcs
    ${ASCEND_DIR}/include/proto/ge_ir.proto
  )

  protobuf_generate_external(tf tf_proto_cc tf_proto_h ${tf_proto_srcs})

  # 创建 OBJECT 库（只创建一次）
  add_library(${TF_PLUGIN_NAME}_obj OBJECT ${tf_proto_h})

  # 配置编译选项
  set_target_properties(${TF_PLUGIN_NAME}_obj PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
  )

  target_include_directories(${TF_PLUGIN_NAME}_obj
    PRIVATE
    ${OP_PROTO_INCLUDE}
    ${PROTOBUF_INCLUDE_DIRS}
    ${CMAKE_BINARY_DIR}/proto
    ${TF_PLUGIN_COMMON_INCLUDE}
  )

  target_compile_options(${TF_PLUGIN_NAME}_obj
    PRIVATE -Dgoogle=ascend_private
            -fvisibility=hidden
            -Wno-shadow
            -Wno-unused-parameter
  )

  target_link_libraries(${TF_PLUGIN_NAME}_obj
    PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17>
            $<BUILD_INTERFACE:dlog_headers>
            json
            ascend_protobuf_static_headers
  )
endfunction()

# TF plugin 源文件收集宏（各目录调用，内部条件检查）
macro(add_tf_plugin_sources)
  # 条件不满足，直接返回，不添加源文件（零浪费）
  if(NOT BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG OR ENABLE_TEST)
    return()
  endif()

  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

  # 扫描源文件
  file(GLOB TF_PLUGIN_SRCS ${SOURCE_DIR}/*_tf_plugin.cpp)
  if (TF_PLUGIN_SRCS)
    # 直接添加源文件，无需检查 TARGET 是否存在（已在阶段1创建）
    target_sources(${TF_PLUGIN_NAME}_obj PRIVATE ${TF_PLUGIN_SRCS})
  else()
    message(WARNING "No TF plugin source files found in ${SOURCE_DIR}")
  endif()
endmacro()


# 当MODULE_EXT存在时，扫描新增的def文件
macro(add_ext_def_sources)
  if(NOT ${MODULE_EXT} STREQUAL "")
    get_filename_component(OP_PARENT_DIR "${SOURCE_DIR}/.." ABSOLUTE)
    get_filename_component(OP_PARENT_NAME ${OP_PARENT_DIR} NAME)
    file(GLOB OPDEF_SRCS_EXT ${MODULE_EXT}/${OP_PARENT_NAME}/${OpType}/op_host/${OpType}_*_def*.cpp )
    list(APPEND OPDEF_SRCS ${OPDEF_SRCS_EXT})
    message(STATUS "OPDEF_SRCS: '${OPDEF_SRCS}'")
  endif()
endmacro()

# DSL Host 构建：configure 期跑 --mode layout，build 期跑 --mode host
function(cannbotdsl_schedule_host _job _output _source _inputs _layout _aclnn_type)
  set(_options)
  if(_aclnn_type)
    list(APPEND _options --aclnn-type "${_aclnn_type}")
  else()
    list(APPEND _options --timing-dir "${_timing_dir}")
  endif()
  execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${_env}
    "${ASCEND_PYTHON_EXECUTABLE}" "${_builder}" --mode layout --source "${_source}" --output "${_layout}" ${_options}
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "DSL Host layout discovery failed: ${_job}")
  endif()
  file(READ "${_layout}" _plan)
  string(JSON _last LENGTH "${_plan}" files)
  math(EXPR _last "${_last} - 1")
  set(_outputs)
  foreach(_index RANGE ${_last})
    string(JSON _file GET "${_plan}" files ${_index})
    list(APPEND _outputs "${_output}/${_file}")
  endforeach()
  set(_stamp "${_output}.built")
  # jobserver 继承父构建并行度
  add_custom_command(OUTPUT "${_stamp}" ${_outputs}
    COMMAND ${_jobserver_command} "${CMAKE_COMMAND}" -E env ${_env}
      "${ASCEND_PYTHON_EXECUTABLE}" "${_builder}" ${_target_args} ${_jobs_args} --mode host --source "${_source}"
      --output "${_output}" --inputs "${_inputs}" --layout "${_layout}" ${_options}
    COMMAND "${CMAKE_COMMAND}" -E touch "${_stamp}"
    DEPENDS ${_dependencies} "${_builder}" "${_inputs}" "${_layout}" VERBATIM)
  # 带 ALL，默认构建即可产出（stamp 幂等）
  add_custom_target(${_job} ALL DEPENDS "${_stamp}" ${_outputs})
endfunction()

# DSL 编译入口：Native Host / ACLNN Host / 设备 kernel 三条编译线，
# 产物在 ${CMAKE_BINARY_DIR}/cannbot_dsl/<op>/
# Build PIC Host archives and publish devices into the existing ASC kernel tree.
function(enable_cannbotdsl_kernel op_name source_dir aclnn_type)
  # Unit-test targets do not publish DSL Host archives or device resources.
  if(UT_TEST_ALL OR OP_HOST_UT OR OP_API_UT OR OP_KERNEL_UT OR OP_KERNEL_AICPU_UT OR OP_GRAPH_UT)
    return()
  endif()
  # DSL 产物在 gen_ops_info/symbol 阶段收尾，仅 installed CANN 包构建时执行
  if(NOT BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
    return()
  endif()
  get_filename_component(_source_dir "${source_dir}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  if(NOT CANNBOTDSL_COMPUTE_UNIT IN_LIST ASCEND_COMPUTE_UNIT)
    return()
  endif()
  get_property(_checked GLOBAL PROPERTY CANNBOTDSL_CHECKED)
  if(NOT _checked)
    execute_process(COMMAND "${ASCEND_PYTHON_EXECUTABLE}" -c
      "import cannbotdsl, opkit"
      RESULT_VARIABLE _result OUTPUT_QUIET ERROR_QUIET)
    if(_result EQUAL 0)
      set_property(GLOBAL PROPERTY CANNBOTDSL_AVAILABLE TRUE)
    else()
      set_property(GLOBAL PROPERTY CANNBOTDSL_AVAILABLE FALSE)
    endif()
    set_property(GLOBAL PROPERTY CANNBOTDSL_CHECKED TRUE)
  endif()
  get_property(_available GLOBAL PROPERTY CANNBOTDSL_AVAILABLE)
  if(NOT _available)
    message(WARNING "DSL compilation skipped (not compiled): ${op_name}: cannbotdsl or opkit is unavailable in ${ASCEND_PYTHON_EXECUTABLE}")
    return()
  endif()
  set(_source "${_source_dir}/${op_name}.py")
  set(_builder "${OPS_MATH_DIR}/cmake/scripts/build_cannbotdsl.py")
  set(_target_args --soc "${CANNBOTDSL_COMPUTE_UNIT}" --target "${CANNBOTDSL_TARGET}")
  set(_env "ASCEND_HOME_PATH=${ASCEND_CANN_PACKAGE_PATH}"
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
    "PYTHONPATH=${_source_dir}:$ENV{PYTHONPATH}")
  set(_jobserver_command)
  if(CMAKE_GENERATOR STREQUAL "Unix Makefiles")
    # Use $(MAKE) as sh's $0 to inherit the jobserver without launching a submake.
    # Make runs recursive recipes even in dry-run/query/touch mode.
    set(_jobserver_command sh -c
      [=[case "${MAKEFLAGS%% *}" in -*) \;\; *[nqt]*) exit 0\;\; esac\; exec "$@"]=] "OpKit $(MAKE)")
  endif()
  set(_jobs_args)
  # 未指定则走 jobserver
  if(NOT "${CANNBOTDSL_JOBS}" STREQUAL "")
    set(_jobs_args --jobs "${CANNBOTDSL_JOBS}")
  endif()
  file(GLOB_RECURSE sources CONFIGURE_DEPENDS "${_source_dir}/*.py")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${sources} "${_builder}")
  set(_root "${CMAKE_BINARY_DIR}/cannbot_dsl/${op_name}")
  set(_inputs "${_root}/inputs.json")
  # inputs.list 登记为重配依赖，inputs.cmake 带 _dsl_native/_dsl_aclnn 导出声明
  execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${_env}
    "${ASCEND_PYTHON_EXECUTABLE}" "${_builder}" ${_target_args} --mode inputs --source "${_source}" --output "${_inputs}"
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "DSL input discovery failed: ${op_name}")
  endif()
  file(STRINGS "${_root}/inputs.list" _dependencies ENCODING UTF-8)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_dependencies}")
  include("${_root}/inputs.cmake")
  if(NOT _dsl_native AND NOT _dsl_aclnn)
    message(FATAL_ERROR "No Native or ACLNN export found in ${_source}")
  endif()
  # aclnn 类型取注册宏的 ACLNNTYPE：DSL 算子的 L0/L2 在 op_api 手写，只支持 aclnn_exclude
  if(_dsl_aclnn AND NOT aclnn_type STREQUAL "aclnn_exclude")
    message(FATAL_ERROR
      "Register ${op_name} with add_all_modules_sources(OPTYPE ${op_name} ACLNNTYPE aclnn_exclude) "
      "before enabling DSL")
  endif()
  set(_aclnn_type "${aclnn_type}")
  set(_timing_dir "${CMAKE_BINARY_DIR}/binary/${CANNBOTDSL_COMPUTE_UNIT}")

  # Native Host archives are linked into ophost/cust_opmaster via cannbotdsl_link_host
  if(NOT ENABLE_OP_KERNEL AND _dsl_native)
    set(_job "${op_name}_cannbotdsl_native_host")
    set(_OPKIT_NATIVE_OUTPUT "${_root}/host")
    set(_layout_dir "${_root}/host-layout")
    cannbotdsl_schedule_host("${_job}" "${_OPKIT_NATIVE_OUTPUT}" "${_source}" "${_inputs}"
      "${_layout_dir}/layout.json" "")
    set(CANN_ROOT "${ASCEND_CANN_PACKAGE_PATH}" CACHE PATH "CANN SDK for OpKit runtime" FORCE)
    # 归档 target 登记到全局，cannbotdsl_link_host 使用
    add_subdirectory("${_layout_dir}" "${_root}/host-build")
    get_property(_archives DIRECTORY "${_layout_dir}" PROPERTY _OPKIT_NATIVE_ARCHIVE_TARGETS)
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_NATIVE_ARCHIVES ${_archives})
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_NATIVE_BUILD_TARGETS "${_job}")
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_NATIVE_BUILD_STAMPS "${_OPKIT_NATIVE_OUTPUT}.built")
  endif()
  # ACLNN Host source package is consumed by cannbotdsl_add_modules in opbuild.cmake
  if(NOT ENABLE_OP_KERNEL AND _dsl_aclnn)
    # ACLNN and Native Host packages have different ABIs and independent caches.
    set(_aclnn_host "${_root}/aclnn/host")
    set(_aclnn_inputs "${_root}/aclnn/inputs.json")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${_env}
      "${ASCEND_PYTHON_EXECUTABLE}" "${_builder}" ${_target_args} --mode inputs --source "${_source}"
      --output "${_aclnn_inputs}" --aclnn-type "${_aclnn_type}"
      RESULT_VARIABLE _result)
    if(NOT _result EQUAL 0)
      message(FATAL_ERROR "DSL ACLNN input discovery failed: ${op_name}")
    endif()
    set(_job "${op_name}_cannbotdsl_aclnn_host")
    set(_layout "${_root}/aclnn/layout.json")
    cannbotdsl_schedule_host("${_job}" "${_aclnn_host}" "${_source}" "${_aclnn_inputs}"
      "${_layout}" "${_aclnn_type}")
    set_property(GLOBAL PROPERTY "CANNBOTDSL_LAYOUT_${_aclnn_host}" "${_layout}")
    set_property(GLOBAL PROPERTY "CANNBOTDSL_BUILD_${_aclnn_host}" "${_job}")
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_ACLNN_PACKAGES "${_aclnn_host}")
  endif()

  # 设备产物发布到 binary/<soc>/bin，由 gen_binary_info_config 索引
  set(_kernel_stamps)
  if(ENABLE_CUSTOM)
    set(_install "${BIN_KERNEL_INSTALL_DIR}/${CANNBOTDSL_COMPUTE_UNIT}")
  else()
    set(_install "${BIN_KERNEL_INSTALL_DIR}/${CANNBOTDSL_COMPUTE_UNIT}/ops_math")
  endif()
  set(_kernel_root "${_root}")
  set(_stamp "${_kernel_root}/kernel.built")
  add_custom_command(OUTPUT "${_stamp}"
    COMMAND ${_jobserver_command} "${CMAKE_COMMAND}" -E env ${_env}
      "${ASCEND_PYTHON_EXECUTABLE}" "${_builder}" ${_target_args} ${_jobs_args}
      --mode kernel --source "${_source}"
      --output "${_kernel_root}/device" --kernel-output "${CMAKE_BINARY_DIR}/binary/${CANNBOTDSL_COMPUTE_UNIT}/bin/${CANNBOTDSL_COMPUTE_UNIT}"
      --timing-dir "${_timing_dir}"
      --inputs "${_inputs}"
    # 按 exe_task 的日志格式补 DSL 编译记录，scripts/ci 的耗时统计用
    COMMAND ${ASCEND_PYTHON_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/util/gen_cannbotdsl_exe_log.py
      --soc-dir "${_timing_dir}" --soc "${CANNBOTDSL_COMPUTE_UNIT}" --op "${op_name}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${_stamp}"
    DEPENDS ${_dependencies} "${_builder}" "${_inputs}" VERBATIM)
  list(APPEND _kernel_stamps "${_stamp}")
  set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_KERNEL_STAMPS "${_stamp}")
  set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_KERNEL_PACKAGES "${_kernel_root}/device")
  # The ASC indexer rewrites filePath in its scan copy; install the original OpKit JSON.
  # 部分构建时该目录可能尚未生成
  install(DIRECTORY "${_kernel_root}/device/kernel/${CANNBOTDSL_COMPUTE_UNIT}/" DESTINATION "${_install}" OPTIONAL)
  # 带 ALL，默认构建即产出设备 kernel
  add_custom_target(${op_name}_cannbotdsl ALL DEPENDS ${_kernel_stamps})
  set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_KERNEL_TARGETS ${op_name}_cannbotdsl)
endfunction()

# whole-archive 链入 Native 归档
function(_cannbotdsl_link_archives _target)
  get_property(_archives GLOBAL PROPERTY CANNBOTDSL_NATIVE_ARCHIVES)
  get_property(_jobs GLOBAL PROPERTY CANNBOTDSL_NATIVE_BUILD_TARGETS)
  get_property(_stamps GLOBAL PROPERTY CANNBOTDSL_NATIVE_BUILD_STAMPS)
  add_dependencies(${_target} ${_jobs})
  target_link_libraries(${_target} PRIVATE "-Wl,--whole-archive" ${_archives} "-Wl,--no-whole-archive")
  target_link_directories(${_target} PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)
  target_link_libraries(${_target} PRIVATE -Wl,--no-as-needed runtime acl_rt -Wl,--as-needed)
  set_property(TARGET ${_target} PROPERTY _OPKIT_HOST_DEPENDS ${_jobs} ${_stamps})
endfunction()

# 挂设备资源并生成 OpKit registry/元数据段（仅 SHARED/MODULE 目标）
function(_cannbotdsl_finalize _target)
  get_property(_kernel_packages GLOBAL PROPERTY CANNBOTDSL_KERNEL_PACKAGES)
  set(_resources)
  set(_device_depends)
  # 索引 target 只在 binary/custom 模式存在；不存在时 finalize 跳过校验
  if(_kernel_packages AND TARGET gen_bin_info_config_${CANNBOTDSL_COMPUTE_UNIT})
    foreach(_package IN LISTS _kernel_packages)
      list(APPEND _resources "${_package}/kernel")
    endforeach()
    # The generated integration discovers the standard index in this directory.
    set(_link_soc "${CANNBOTDSL_COMPUTE_UNIT}")
    list(APPEND _resources "${CMAKE_BINARY_DIR}/binary/${_link_soc}/bin")
    get_property(_device_depends GLOBAL PROPERTY CANNBOTDSL_KERNEL_TARGETS)
    list(APPEND _device_depends gen_bin_info_config_${_link_soc})
  endif()
  # Generated OpKit targets attach metadata and validation after all links exist.
  set_property(TARGET ${_target} PROPERTY _OPKIT_DEVICE_RESOURCES "${_resources}")
  set_property(TARGET ${_target} PROPERTY _OPKIT_DEVICE_DEPENDS "${_device_depends}")
  _opkit_native_finalize(${_target})
endfunction()

# 链入 Native 归档；cust_opmaster 是 OBJECT 库，延迟到包装 so 处理
# cust_opmaster 是 OBJECT 库，包装 so 到 npu_op_package_add 才创建，
# 这里只登记延迟项（CANNBOTDSL_DEFERRED_FINALIZE），
# 由 resolve 在包装 so 上处理
function(cannbotdsl_link_host _target)
  get_property(_archives GLOBAL PROPERTY CANNBOTDSL_NATIVE_ARCHIVES)
  if(NOT _archives)
    return()
  endif()
  get_target_property(_type ${_target} TYPE)
  if(_type STREQUAL "OBJECT_LIBRARY")
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_DEFERRED_FINALIZE
                 "cann-ops-math-${VENDOR_NAME}_linux-${CMAKE_SYSTEM_PROCESSOR}_ascendc_${_target}")
    return()
  endif()
  _cannbotdsl_link_archives(${_target})
  _cannbotdsl_finalize(${_target})
endfunction()

# 打包阶段调用：完成延迟的归档链入和 finalize
function(cannbotdsl_resolve_deferred_finalize)
  get_property(_pending GLOBAL PROPERTY CANNBOTDSL_DEFERRED_FINALIZE)
  if(NOT _pending)
    return()
  endif()
  foreach(_wrap IN LISTS _pending)
    if(TARGET ${_wrap})
      _cannbotdsl_link_archives(${_wrap})
      _cannbotdsl_finalize(${_wrap})
    endif()
  endforeach()
  set_property(GLOBAL PROPERTY CANNBOTDSL_DEFERRED_FINALIZE "")
endfunction()
