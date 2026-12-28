# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
include(cmake/fetch_cann_cmake.cmake)
include(cmake/soc_arch_variables.cmake)
set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE ${RULE_LAUNCH})
set_property(GLOBAL PROPERTY RULE_LAUNCH_LINK ${RULE_LAUNCH})

set(PKG_NAME math)
project(${PKG_NAME} VERSION 1.0.0)

init_cann_project()

if(NOT ASCEND_INSTALL_PATH AND DEFINED ENV{ASCEND_HOME_PATH})
  set(ASCEND_INSTALL_PATH $ENV{ASCEND_HOME_PATH})
endif()

if(PROJECT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  message(STATUS "compile project with library")
  option(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG "Build ops-math with cann pkg" ON)
else()
  message(STATUS "compile project with src")
  option(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG "Build ops-math with cann source" OFF)
endif()

if(UNIX)
  set(SYSTEM_PREFIX ${CMAKE_SYSTEM_PROCESSOR}-linux)
endif()
set(OPS_MATH_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# 外部传参
option(ENABLE_ASAN "Enable asan" OFF)
option(ENABLE_VALGRIND "Enable valgrind" OFF)
option(ENABLE_TEST "Enable test" OFF)
option(ENABLE_UT_EXEC "Enable exec ut" OFF)
option(ENABLE_BINARY "Enable build binary" OFF)
option(ENABLE_CUSTOM "Enable build custom" OFF)
option(ENABLE_PACKAGE "Enable build package" OFF)
option(ENABLE_OP_KERNEL "Enable op kernel only build (skip es package generation)" OFF)
option(ENABLE_ONNX_PLUGIN "Build the ONNX plugin when explicitly requested" OFF)
option(ENABLE_EXPERIMENTAL "Enable experimental module" OFF)
option(ENABLE_COVERAGE "Enable coverage" OFF)
option(ENABLE_MSSANITIZER "Enable mssanitizer mode" OFF)
option(ENABLE_OOM "Enable oom mode" OFF)
option(DISABLE_AICPU "Disable aicpu" OFF)
option(ENABLE_DUMP_CCE "Enable dump_cce mode" OFF)

option(OP_HOST_UT "Enable ophost ut" OFF)
option(OP_API_UT "Enable opapi ut" OFF)
option(OP_GRAPH_UT "Enable graph ut" OFF)
option(OP_KERNEL_UT "Enable kernel ut" OFF)
option(OP_KERNEL_AICPU_UT "Enable aicpu kernel ut" OFF)
option(UT_TEST_ALL "Enable all ut" OFF)
option(DOWNLOAD_OPS_TEST_KIT "Download ops-test-kit repository" OFF)
set(GTEST_FILTER "" CACHE STRING "gtest filter pattern for ut execution")
set(BISHENG_FLAGS "" CACHE STRING "bisheng compiler flags")
set(KERNEL_TEMPLATE_INPUT "" CACHE STRING "kernel template input")
set(BUILD_MODE "" CACHE STRING "build mode -O0/O1/O2/O3")
set(PACKAGE_TYPE "run" CACHE STRING "package type: run/rpm/deb/all")
set_property(CACHE PACKAGE_TYPE PROPERTY STRINGS run rpm deb all)
set(SUPPORTED_PACKAGE_TYPES run rpm deb all)
if(NOT PACKAGE_TYPE IN_LIST SUPPORTED_PACKAGE_TYPES)
  message(FATAL_ERROR "PACKAGE_TYPE only supports run/rpm/deb/all, got: ${PACKAGE_TYPE}")
endif()
set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "soc that need to be compiled")
# DSL 编译芯片，须包含于 ASCEND_COMPUTE_UNIT
set(CANNBOTDSL_COMPUTE_UNIT "ascend950" CACHE STRING "DSL compute unit")
# DSL 编译 target
set(CANNBOTDSL_TARGET "dav-3510" CACHE STRING "DSL compiler target")
# DSL 编译并行数，空表示经 jobserver 继承父构建
set(CANNBOTDSL_JOBS "" CACHE STRING "DSL compile jobs, empty inherits the parent jobserver")
if(NOT CANN_3RD_LIB_PATH)
  set(CANN_3RD_LIB_PATH ${PROJECT_SOURCE_DIR}/third_party CACHE STRING "cann third party lib path")
endif()
# 指定编译的算子
set(ASCEND_OP_NAME "" CACHE STRING "operators that designated for compilation")
set(VENDOR_NAME "custom" CACHE STRING "vendor name")

if("${BUILD_MODE}" STREQUAL "-O0" OR "${BUILD_MODE}" STREQUAL "-O1" OR
   "${BUILD_MODE}" STREQUAL "-O2" OR "${BUILD_MODE}" STREQUAL "-O3"
  )
  set(COMPILE_OP_MODE ${BUILD_MODE})
else()
  if(ENABLE_TEST)
    set(COMPILE_OP_MODE "-O0")
  else()
    set(COMPILE_OP_MODE "-O2")
  endif()
endif()
if(ENABLE_TEST)
  set(COMPILE_OP_MODE "${COMPILE_OP_MODE} -g")
  set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "cmake build type")
else()
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "cmake build type")
endif()

# Cmake Compile配置
set(CMAKE_CXX_STANDARD 17 CACHE STRING "c++17 is needed for this project")
include(cmake/third_party/opbase.cmake) # 放在dependencies.cmake前面
if(DOWNLOAD_OPS_TEST_KIT)
  include(cmake/third_party/ops_test_kit.cmake)
endif()
include(cmake/dependencies.cmake)
include(cmake/variables.cmake)
include(cmake/opbuild.cmake)
add_cann_third_party(eigen)
add_cann_third_party(protobuf)
add_cann_third_party(json)

if(TARGET host_protoc)
  get_target_property(Protobuf_PROTOC_EXECUTABLE host_protoc IMPORTED_LOCATION)
endif()

include(cmake/func.cmake)
include(cmake/private_dependencies.cmake)
include(cmake/intf_pub_linux.cmake)
include(${PROJECT_SOURCE_DIR}/cmake/ut.cmake)

include(version.cmake)
if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
  check_cann_pkg_build_deps("ops_math")
endif()
add_cann_version_info_targets()

# ===================================================
# TF 插件模块初始化（无条件调用，函数内部检查条件）
# ===================================================
init_tf_plugin_modules()

include(cmake/config/aicpu_builtin_package_manifest.cmake)

add_subdirectory(common)
if(ENABLE_EXPERIMENTAL)
  add_subdirectory(experimental)
else()
  foreach(ops_category ${OPS_CATEGORY_LIST})
    add_subdirectory("${ops_category}")
  endforeach()
endif()

set(_orig_ops "${ASCEND_OP_NAME}")
list(LENGTH _orig_ops _orig_len)
set(_include_examples FALSE)
if(_orig_len GREATER 0)
  foreach(_op ${_orig_ops})
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/examples/${_op}/CMakeLists.txt)
      set(_include_examples TRUE)
      break()
    endif()
  endforeach()
endif()
if(_include_examples)
    add_subdirectory(examples)
endif()

if(ENABLE_TEST)
  if(UT_TEST_ALL OR OP_GRAPH_UT)
    include(cmake/symbol.cmake)
  endif()
  add_subdirectory(tests/ut)
endif()

# OPS_ONLY：收集交付算子的 OpType 公开名单（ES 公开面/注册面过滤用）
if(OPS_ONLY)
  collect_requested_op_types()
endif()

# OPS_ONLY：自定义 run 包只交付 --ops 显式指定的算子，DEPENDENCIES 依赖由基础环境提供
if(OPS_ONLY)
  if(NOT ENABLE_CUSTOM OR NOT ENABLE_PACKAGE OR NOT ASCEND_OP_NAME
     OR ENABLE_TEST OR ENABLE_STATIC OR ENABLE_EXPERIMENTAL
     OR (PACKAGE_TYPE AND NOT PACKAGE_TYPE STREQUAL "run"))
    message(FATAL_ERROR "--ops_only requires a custom run package with explicit --ops; UT/static/experimental are unsupported")
  endif()

  # 依赖算子的 kernel 资源精选：从交付算子的 kernel 源码出发解析 include 闭包，
  # 只把被引用到的依赖方文件就位到 staging 区（不整目录拷贝，不参与任何编译/注册）
  get_property(_dep_only_ops GLOBAL PROPERTY OPS_MATH_DEP_ONLY_OPS)
  if(_dep_only_ops)
    set(_sel_args "")
    foreach(_dir ${COMPILED_OP_DIRS})
      if(EXISTS "${_dir}/op_kernel")
        list(APPEND _sel_args "--root=${_dir}/op_kernel")
      endif()
    endforeach()
    foreach(_dep ${_dep_only_ops})
      set(_dep_path "")
      foreach(_cat ${OPS_CATEGORY_LIST})
        if(EXISTS "${PROJECT_SOURCE_DIR}/${_cat}/${_dep}/op_kernel")
          set(_dep_path "${PROJECT_SOURCE_DIR}/${_cat}/${_dep}")
        endif()
      endforeach()
      if(_dep_path)
        list(APPEND _sel_args "--root=${_dep_path}/op_kernel" "--private=${_dep}")
      endif()
    endforeach()
    execute_process(COMMAND "${ASCEND_PYTHON_EXECUTABLE}"
                    "${PROJECT_SOURCE_DIR}/scripts/ops_only/select_kernel_resources.py" ${_sel_args}
                    RESULT_VARIABLE _sel_rc OUTPUT_VARIABLE _resources ERROR_VARIABLE _sel_err)
    if(NOT _sel_rc EQUAL 0)
      message(FATAL_ERROR "kernel resource selection failed: ${_sel_err}")
    endif()
    string(REPLACE "\n" ";" _resources "${_resources}")
    foreach(_entry ${_resources})
      string(REPLACE "|" ";" _fields "${_entry}")
      list(GET _fields 0 _orig)
      list(GET _fields 1 _rel)
      get_filename_component(_rel_dir "${_rel}" DIRECTORY)
      file(COPY "${_orig}" DESTINATION "${ASCEND_KERNEL_SRC_DST}/${_rel_dir}")
    endforeach()
    # dep 精选 kernel 资源必须随包交付：目标算子 kernel 的相对 include（如
    # tile 的 ../broadcast_to/arch35/broadcast_to.h）在 DYN 编译时才解析，
    # 仅 staging 不落包会在用户侧编译断链
    foreach(_dep ${_dep_only_ops})
      if(EXISTS "${ASCEND_KERNEL_SRC_DST}/${_dep}")
        install(DIRECTORY "${ASCEND_KERNEL_SRC_DST}/${_dep}/" DESTINATION ${IMPL_INSTALL_DIR}/${_dep})
      endif()
    endforeach()
  endif()
endif()

check_compiled_ops()

if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG AND NOT ENABLE_TEST)
  include(cmake/gen_ops_info.cmake)
  gen_ops_info_and_python()

  include(cmake/symbol.cmake)
  if(ENABLE_CUSTOM)
    # custom package library setting and install
    gen_cust_symbol()
  else()
    gen_norm_symbol()
  endif()
endif()

if(ENABLE_PACKAGE)
  include(cmake/package.cmake)

  if(ENABLE_CUSTOM)
    pack_custom()
  else()
    pack_built_in()
  endif()

  # npu_op_package_add 创建 cust_opmaster 包装 so 后，补做 DSL 元数据/registry 收尾
  cannbotdsl_resolve_deferred_finalize()

  if(ENABLE_STATIC)
      include(cmake/static.cmake)
  endif()
endif()
