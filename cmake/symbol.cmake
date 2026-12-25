# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
function(gen_common_symbol)
  install(
    DIRECTORY ${OPS_MATH_COMMON_INC_HEADERS}
    DESTINATION ${COMMON_INC_INSTALL_DIR}
      )
  if(ENABLE_STATIC)
    install(
      DIRECTORY ${OPS_MATH_COMMON_INC_HEADERS}
      DESTINATION ${STATIC_COMMON_INC_INSTALL_DIR}
    )
  endif()
endfunction()

# ophost shared
function(gen_ophost_symbol)
  add_library(
    ${OPHOST_NAME} SHARED
    $<$<TARGET_EXISTS:${OPHOST_NAME}_infer_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_infer_obj>>
    $<$<TARGET_EXISTS:${OPHOST_NAME}_tiling_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>>
    $<$<TARGET_EXISTS:${OPHOST_NAME}_aicpu_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_aicpu_objs>>
    $<$<TARGET_EXISTS:${COMMON_NAME}_obj>:$<TARGET_OBJECTS:${COMMON_NAME}_obj>>
    $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
    $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
    $<$<TARGET_EXISTS:opbase_tiling_objs>:$<TARGET_OBJECTS:opbase_tiling_objs>>
    )

  target_link_libraries(
    ${OPHOST_NAME}
    PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17>
            c_sec
            -Wl,--no-as-needed
            register
            -Wl,--as-needed
            -Wl,--whole-archive
            rt2_registry_static
            -Wl,--no-whole-archive
            tiling_api
            -Wl,-Bsymbolic
            runtime
            acl_rt
            unified_dlog
            mmpa
    )

  target_link_directories(${OPHOST_NAME} PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)

  # DSL Native 归档链入 ophost
  cannbotdsl_link_host(${OPHOST_NAME})

  if(NOT ENABLE_CUSTOM)
    install(
      TARGETS ${OPHOST_NAME}
      LIBRARY DESTINATION ${OPHOST_LIB_INSTALL_PATH}
      )
  endif()
endfunction()

# ######################################################################################################################
# merge ops proto headers in aclnn/aclnn_inner/aclnn_exc to a total proto file srcpath: ${ASCEND_AUTOGEN_PATH} generate
# outpath: ${CMAKE_BINARY_DIR}/tbe/graph
# ######################################################################################################################
function(merge_graph_headers)
  set(oneValueArgs TARGET OUT_DIR)
  cmake_parse_arguments(MGPROTO "ES_CODEGEN" "${oneValueArgs}" "" ${ARGN})
  file(MAKE_DIRECTORY "${MGPROTO_OUT_DIR}")
  get_target_property(proto_headers ${GRAPH_PLUGIN_NAME}_proto_headers INTERFACE_SOURCES)
  if(NOT proto_headers)
    set(proto_headers "")
  endif()
  set(proto_headers ${proto_headers} ${CMAKE_SOURCE_DIR}/common/inc/op_graph/op_math_proto_extend.h)
  # OPS_ONLY：GE proto 注册面只含交付算子；ES 代码生成需要依赖算子的 schema（融合 pass 会引用）
  set(proto_filter_args "")
  if(OPS_ONLY AND NOT MGPROTO_ES_CODEGEN)
    get_property(public_types GLOBAL PROPERTY OPS_MATH_PUBLIC_OP_TYPES)
    if(public_types)
      get_property(_cpp_args GLOBAL PROPERTY OPS_MATH_PROTO_CPP_ARGS)
      list(APPEND proto_filter_args --filter-ops ${_cpp_args})
      foreach(type IN LISTS public_types)
        list(APPEND proto_filter_args "--allow-op=${type}")
      endforeach()
    endif()
  endif()
  list(REMOVE_DUPLICATES proto_headers)
  add_custom_command(
    OUTPUT ${MGPROTO_OUT_DIR}/ops_proto_math.h
    COMMAND
      ${ASCEND_PYTHON_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/util/merge_proto.py ${proto_headers} ${proto_filter_args} --output-file
      ${MGPROTO_OUT_DIR}/ops_proto_math.h
    )
  add_custom_command(
    OUTPUT ${MGPROTO_OUT_DIR}/ops_proto_math.cpp
    COMMAND ${CMAKE_COMMAND} -E copy
      ${MGPROTO_OUT_DIR}/ops_proto_math.h
      ${MGPROTO_OUT_DIR}/ops_proto_math.cpp
    DEPENDS ${MGPROTO_OUT_DIR}/ops_proto_math.h
    )
  add_custom_target(${MGPROTO_TARGET} ALL DEPENDS ${MGPROTO_OUT_DIR}/ops_proto_math.h ${MGPROTO_OUT_DIR}/ops_proto_math.cpp)
endfunction()

function(gen_es_math_lib_ready)
  # 合并proto.h生成ops_proto_math.h和ops_proto_math.cpp
  merge_graph_headers(TARGET merge_ops_proto_${PKG_NAME} OUT_DIR ${ASCEND_GRAPH_CONF_DST})
  add_library(
    proto_${PKG_NAME} SHARED
    ${ASCEND_GRAPH_CONF_DST}/ops_proto_math.cpp
  )
  add_dependencies(proto_${PKG_NAME} merge_ops_proto_${PKG_NAME})
  target_link_libraries(
    proto_${PKG_NAME}
    PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17>
            c_sec
            -Wl,--no-as-needed
            register
            -Wl,--as-needed
    )
  target_link_directories(proto_${PKG_NAME} PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)
  # 生成的 ops_proto_math.h 会引用 op_const_def_math.h，需补充其所在目录
  target_include_directories(proto_${PKG_NAME} PRIVATE ${PROJECT_SOURCE_DIR}/common/inc/op_host)

  if(NOT ENABLE_OP_KERNEL)
  # 生成 es_math
  add_es_library_and_whl(
    ES_LINKABLE_AND_ALL_TARGET es_${PKG_NAME}
    OPP_PROTO_TARGET proto_${PKG_NAME}
    OUTPUT_PATH ${CMAKE_BINARY_DIR}/es_packages
    )

  install(
    FILES ${CMAKE_BINARY_DIR}/es_packages/lib64/libes_math.so
    DESTINATION ${VERSION_INFO_INSTALL_DIR}/lib64
    OPTIONAL
    )

  install(
    DIRECTORY ${CMAKE_BINARY_DIR}/es_packages/include/es_math
    DESTINATION ${VERSION_INFO_INSTALL_DIR}/include/es
    OPTIONAL
    )

  install(
    DIRECTORY ${CMAKE_BINARY_DIR}/es_packages/whl/
    DESTINATION ${WHL_INSTALL_DIR}/es_packages/whl
    OPTIONAL
    )
  endif()
endfunction()

function(gen_es_math_lib_ready_cust)
  if(OPS_ONLY AND NOT ENABLE_OP_KERNEL)
    # cust_proto 的 GE 注册面只含交付算子（merge_graph_headers 里按公开名单过滤）
    merge_graph_headers(TARGET merge_ops_proto_${PKG_NAME}_cust OUT_DIR ${ASCEND_GRAPH_CONF_DST})
    # ES 代码生成需要依赖算子的 schema（融合 pass 会引用其 ge::es:: 构造器），
    # 单独做一份不过滤的合并喂给 ES 生成器
    set(es_proto_dir "${ASCEND_GRAPH_CONF_DST}/es_codegen")
    set(es_proto_target merge_ops_proto_${PKG_NAME}_cust_es)
    merge_graph_headers(TARGET ${es_proto_target} OUT_DIR "${es_proto_dir}" ES_CODEGEN)
  else()
    set(es_proto_dir "${ASCEND_GRAPH_CONF_DST}")
    set(es_proto_target merge_ops_proto_${PKG_NAME}_cust)
    merge_graph_headers(TARGET ${es_proto_target} OUT_DIR "${es_proto_dir}")
  endif()
  add_library(
    proto_${PKG_NAME}_cust SHARED
    ${es_proto_dir}/ops_proto_math.cpp
    )
  add_dependencies(proto_${PKG_NAME}_cust ${es_proto_target})
  target_link_libraries(
    proto_${PKG_NAME}_cust
    PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17>
            c_sec
            -Wl,--no-as-needed
            register
            -Wl,--as-needed
    )
  target_link_directories(proto_${PKG_NAME}_cust PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)
  # 生成的 ops_proto_math.h 会引用 op_const_def_math.h，需补充其所在目录
  target_include_directories(proto_${PKG_NAME}_cust PRIVATE ${PROJECT_SOURCE_DIR}/common/inc/op_host)

  if(NOT ENABLE_OP_KERNEL)
  # 生成 es_math
  add_es_library(
    ES_LINKABLE_AND_ALL_TARGET es_${PKG_NAME}
    OPP_PROTO_TARGET proto_${PKG_NAME}_cust
    OUTPUT_PATH ${CMAKE_BINARY_DIR}/es_packages
    )
  set(es_include_dir "${CMAKE_BINARY_DIR}/es_packages/include/es_${PKG_NAME}")
  if(OPS_ONLY)
    get_property(public_types GLOBAL PROPERTY OPS_MATH_PUBLIC_OP_TYPES)
  endif()
  if(OPS_ONLY AND public_types)
    # 图插件（融合 pass）链接完整内部 ES（含依赖算子构造器）；
    # 交付的公开 ES 库只包交付算子
    set(es_wrapper "${CMAKE_CURRENT_BINARY_DIR}/public_es_${PKG_NAME}.cpp")
    set(es_sources "")
    foreach(type IN LISTS public_types)
      string(APPEND es_sources "#if __has_include(\"es_${type}.cpp\")\n#include \"es_${type}.cpp\"\n#endif\n")
    endforeach()
    file(GENERATE OUTPUT "${es_wrapper}" CONTENT "${es_sources}")
    add_library(public_es_${PKG_NAME} SHARED "${es_wrapper}")
    add_dependencies(public_es_${PKG_NAME} build_es_${PKG_NAME})
    target_include_directories(public_es_${PKG_NAME} PRIVATE
      "${CMAKE_BINARY_DIR}/es_${PKG_NAME}_build/generated_code"
      "$<TARGET_PROPERTY:es_${PKG_NAME}_obj,INCLUDE_DIRECTORIES>")
    target_compile_options(public_es_${PKG_NAME} PRIVATE "$<TARGET_PROPERTY:es_${PKG_NAME}_obj,COMPILE_OPTIONS>")
    target_compile_definitions(public_es_${PKG_NAME} PRIVATE "$<TARGET_PROPERTY:es_${PKG_NAME}_obj,COMPILE_DEFINITIONS>")
    target_link_directories(public_es_${PKG_NAME} PRIVATE "${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64")
    target_link_libraries(public_es_${PKG_NAME} PRIVATE eager_style_graph_builder_base c_sec)
    set_target_properties(public_es_${PKG_NAME} PROPERTIES OUTPUT_NAME es_${PKG_NAME}
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/public_es")
    install(TARGETS public_es_${PKG_NAME} LIBRARY DESTINATION ${ES_LIB_INSTALL_DIR})
    set(public_headers "${es_include_dir}/es_log.h")
    foreach(type IN LISTS public_types)
      list(APPEND public_headers "${es_include_dir}/es_${type}.h" "${es_include_dir}/es_${type}_c.h")
    endforeach()
    install(FILES ${public_headers} DESTINATION ${ES_INC_INSTALL_DIR} OPTIONAL)
  else()
    install(
      DIRECTORY ${es_include_dir}/
      DESTINATION ${ES_INC_INSTALL_DIR}
      OPTIONAL
      )
    install(
      FILES ${CMAKE_BINARY_DIR}/es_packages/lib64/libes_${PKG_NAME}.so
      DESTINATION ${ES_LIB_INSTALL_DIR}
      OPTIONAL
      )
  endif()
  endif()
endfunction()

# graph_plugin shared
function(gen_opgraph_symbol)
  gen_es_math_lib_ready()
 	unset(GRAPH_SOURCE)
 	get_target_property(GRAPH_SOURCE ${GRAPH_PLUGIN_NAME}_obj SOURCES)
 	if(GRAPH_SOURCE)
    if(NOT ENABLE_OP_KERNEL)
  	  add_dependencies(${GRAPH_PLUGIN_NAME}_obj
        build_es_math
        )
      target_link_libraries(${GRAPH_PLUGIN_NAME}_obj
        PRIVATE
        es_math
        )
    endif()
    add_library(
      ${OPGRAPH_NAME} SHARED
      $<$<TARGET_EXISTS:${GRAPH_PLUGIN_NAME}_obj>:$<TARGET_OBJECTS:${GRAPH_PLUGIN_NAME}_obj>>
      $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
      $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
      )
    add_dependencies(${OPGRAPH_NAME} merge_ops_proto_${PKG_NAME})

    target_sources(
 	    ${OPGRAPH_NAME}
 	    PRIVATE
 	    ${ASCEND_GRAPH_CONF_DST}/ops_proto_math.cpp
 	    )

    # 单独构建 opkernel 时不生成 es_math，此处条件展开其链接项，保持其余链接序不变
    set(OPGRAPH_ES_MATH_LINK "")
    if(NOT ENABLE_OP_KERNEL)
      set(OPGRAPH_ES_MATH_LINK es_math)
    endif()
    target_link_libraries(
      ${OPGRAPH_NAME}
      PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17>
              c_sec
              -Wl,--no-as-needed
              register
              ${OPGRAPH_ES_MATH_LINK}
              -Wl,--as-needed
              -Wl,--whole-archive
              rt2_registry_static
              -Wl,--no-whole-archive
              -Wl,-Bsymbolic
              ge_compiler
      )

    target_link_directories(${OPGRAPH_NAME} PRIVATE
      ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64
      ${CMAKE_BINARY_DIR}/es_packages/lib64
      )
    # 生成的 ops_proto_math.cpp 会引用 op_const_def_math.h，需补充其所在目录
    target_include_directories(${OPGRAPH_NAME} PRIVATE ${PROJECT_SOURCE_DIR}/common/inc/op_host)
    set_target_properties(${OPGRAPH_NAME} PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/opp/built-in/op_proto
      )

    install(
      TARGETS ${OPGRAPH_NAME}
      LIBRARY DESTINATION ${OPGRAPH_LIB_INSTALL_DIR}
      )

    install(
      FILES ${ASCEND_GRAPH_CONF_DST}/ops_proto_math.h
      DESTINATION ${OPGRAPH_INC_INSTALL_DIR}
      OPTIONAL
      )

    install(
      FILES ${PROJECT_SOURCE_DIR}/common/inc/op_host/op_const_def_math.h
      DESTINATION ${OPGRAPH_INC_INSTALL_DIR}
      OPTIONAL
      )
  endif()
endfunction()

function(gen_opapi_symbol)
  # opapi shared
  add_library(
    ${OPAPI_NAME} SHARED
    $<$<TARGET_EXISTS:${OPHOST_NAME}_cannbotdsl_opapi_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_cannbotdsl_opapi_obj>>
    $<$<TARGET_EXISTS:${OPHOST_NAME}_opapi_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_opapi_obj>>
    $<$<TARGET_EXISTS:opbuild_gen_aclnn_all>:$<TARGET_OBJECTS:opbuild_gen_aclnn_all>>
    $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
    )

  target_link_libraries(
    ${OPAPI_NAME}
    PUBLIC $<BUILD_INTERFACE:intf_pub_cxx17>
    PRIVATE c_sec
            $<TARGET_NAME_IF_EXISTS:${OPHOST_NAME}_cannbotdsl_opapi_obj>
            nnopbase
            -Wl,-Bsymbolic
    )

  install(
    TARGETS ${OPAPI_NAME}
    LIBRARY DESTINATION ${ACLNN_LIB_INSTALL_DIR}
    )
endfunction()

function(gen_cust_opapi_symbol)
  # op_api
  npu_op_library(cust_opapi ACLNN)
  target_sources(
    cust_opapi
    PUBLIC $<$<TARGET_EXISTS:${OPHOST_NAME}_cannbotdsl_opapi_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_cannbotdsl_opapi_obj>>
           $<$<TARGET_EXISTS:${OPHOST_NAME}_opapi_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_opapi_obj>>
           $<$<TARGET_EXISTS:opbuild_gen_aclnn_all>:$<TARGET_OBJECTS:opbuild_gen_aclnn_all>>
           $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
    )
  # 自定义包导出收敛：仅 aclnn/acl 入口可见，其余符号（l0op、内部工具）本地化
  set(CUST_OPAPI_MAP ${CMAKE_CURRENT_BINARY_DIR}/cust_opapi_exports.map)
  file(WRITE ${CUST_OPAPI_MAP} "{\n  global:\n    aclnn*;\n    acl*;\n  local:\n    *;\n};\n")
  target_link_directories(cust_opapi PRIVATE ${ASCEND_DIR}/lib64 ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)
  target_link_libraries(
    cust_opapi
    PUBLIC $<BUILD_INTERFACE:intf_pub_cxx17>
    PRIVATE $<TARGET_NAME_IF_EXISTS:${OPHOST_NAME}_cannbotdsl_opapi_obj>
            "-Wl,--version-script=${CUST_OPAPI_MAP}"
            "-Wl,-Bsymbolic"
            "-Wl,-z,defs"
            graph graph_base metadef mmpa register platform runtime unified_dlog c_sec acl_rt
    )
  # 部分编译（--ops 不带 --ops_only）时未选中算子的 L0 由基础环境 libopapi_math.so
  # 动态提供：编译期只编入选中算子及其声明闭包，其余跨算子 l0op 引用经
  # DT_NEEDED 解析；toolkit 缺该库时 OPS_MATH_L0_FULL 已回退全量编入。
  # OPS_ONLY 保持闭包自包含，不加动态兜底以守住 -z defs 闸门
  if(NOT OPS_ONLY AND NEED_COMPILE_OPS AND OPS_MATH_BASE_OPAPI_LIB)
    target_link_libraries(cust_opapi PRIVATE ${OPS_MATH_BASE_OPAPI_LIB})
  endif()
endfunction()

function(gen_cust_optiling_symbol)
  # op_tiling
  # tiling 对象或 DSL Native 归档任一存在才产出 cust_opmaster
  get_property(dsl_archives GLOBAL PROPERTY CANNBOTDSL_NATIVE_ARCHIVES)
  if(NOT TARGET ${OPHOST_NAME}_tiling_obj AND NOT dsl_archives)
    return()
  endif()
  npu_op_library(cust_opmaster TILING)
  target_sources(
    cust_opmaster
    PUBLIC $<$<TARGET_EXISTS:${OPHOST_NAME}_tiling_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>>
           $<$<TARGET_EXISTS:${COMMON_NAME}_obj>:$<TARGET_OBJECTS:${COMMON_NAME}_obj>>
           $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
           $<$<TARGET_EXISTS:opbase_tiling_objs>:$<TARGET_OBJECTS:opbase_tiling_objs>>
    )
  target_link_directories(cust_opmaster PRIVATE ${ASCEND_DIR}/lib64 ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)
  target_link_libraries(
    cust_opmaster
    PUBLIC $<BUILD_INTERFACE:intf_pub_cxx17>
    unified_dlog
    acl_rt
    # 链接期符号闭合：漏声明的依赖（如实现件没编入）当场报错，不流到装包/运行期
    PRIVATE "-Wl,-z,defs"
            graph graph_base metadef mmpa register platform runtime c_sec
            # libtiling_api.a 内 dlopen/dlsym 在 aarch64 glibc 需 -ldl，须在传播链中排其后
            ${CMAKE_DL_LIBS}
    )
  # DSL Native 归档链入 cust_opmaster
  cannbotdsl_link_host(cust_opmaster)
endfunction()

function(gen_cust_proto_symbol)
  if(NOT TARGET ${OPHOST_NAME}_infer_obj)
    return()
  endif()
  npu_op_library(cust_proto GRAPH)

  set(NEED_LINK_ES OFF)
  if(TARGET ${GRAPH_PLUGIN_NAME}_obj)
    unset(GRAPH_SOURCE)
    get_target_property(GRAPH_SOURCE ${GRAPH_PLUGIN_NAME}_obj SOURCES)
    if(GRAPH_SOURCE)
      gen_es_math_lib_ready_cust()
      if(NOT ENABLE_OP_KERNEL)
        add_dependencies(${GRAPH_PLUGIN_NAME}_obj
          build_es_math
        )
        target_link_libraries(${GRAPH_PLUGIN_NAME}_obj
          PRIVATE
          es_math
        )
        set(NEED_LINK_ES ON)
      endif()
    endif()
  endif()

  set(NEED_MERGE_PROTO OFF)
  if(TARGET ${GRAPH_PLUGIN_NAME}_proto_headers)
    get_target_property(_proto_headers ${GRAPH_PLUGIN_NAME}_proto_headers INTERFACE_SOURCES)
    if(_proto_headers)
      set(NEED_MERGE_PROTO ON)
    endif()
  endif()

  if(NEED_MERGE_PROTO AND NOT NEED_LINK_ES AND NOT TARGET merge_ops_proto_${PKG_NAME}_cust)
    # gen_es_math_lib_ready_cust() 已注册同名 merge 目标时（如 opkernel 单独构建下
    # NEED_LINK_ES 保持 OFF），须防止 merge_graph_headers 重复注册同名 custom target/OUTPUT 规则
    merge_graph_headers(TARGET merge_ops_proto_${PKG_NAME}_cust OUT_DIR ${ASCEND_GRAPH_CONF_DST})
  endif()

  if(NEED_MERGE_PROTO)
    target_sources(cust_proto PRIVATE ${ASCEND_GRAPH_CONF_DST}/ops_proto_math.cpp)
    add_dependencies(cust_proto merge_ops_proto_${PKG_NAME}_cust)
  endif()

  target_sources(
    cust_proto
    PUBLIC $<$<TARGET_EXISTS:${OPHOST_NAME}_infer_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_infer_obj>>
           $<$<TARGET_EXISTS:${GRAPH_PLUGIN_NAME}_obj>:$<TARGET_OBJECTS:${GRAPH_PLUGIN_NAME}_obj>>
           $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
           $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
    )

  target_link_directories(cust_proto PRIVATE ${ASCEND_DIR}/lib64 ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)
  target_link_libraries(
    cust_proto
    PUBLIC  $<BUILD_INTERFACE:intf_pub_cxx17>
            ge_compiler
    # 链接期符号闭合：漏声明的依赖当场报错
    PRIVATE "-Wl,-z,defs"
            graph graph_base metadef mmpa register platform runtime unified_dlog c_sec acl_rt
            fusion_pass ge_common
  )
  # 生成的 ops_proto_math.cpp 会引用 op_const_def_math.h，需补充其所在目录
  target_include_directories(cust_proto PRIVATE ${PROJECT_SOURCE_DIR}/common/inc/op_host)

  if(NEED_LINK_ES)
    add_dependencies(cust_proto build_es_math)
    target_link_directories(cust_proto
      PRIVATE
        ${CMAKE_BINARY_DIR}/es_packages/lib64
        ${ES_LIB_INSTALL_DIR}
    )
    target_link_libraries(cust_proto
      PRIVATE -Wl,--no-as-needed
              es_math
              -Wl,--as-needed
    )
  endif()

  file(GLOB_RECURSE proto_headers ${ASCEND_AUTOGEN_PATH}/*_proto.h)
  install(
    FILES ${proto_headers}
    DESTINATION ${OPPROTO_INC_INSTALL_DIR}
    OPTIONAL
  )
endfunction()

function(gen_aicpu_op_def_symbol)
  get_property(ALL_AICPU_OPDEF_FILES GLOBAL PROPERTY AICPU_OPDEF_FILES)
  if(NOT ALL_AICPU_OPDEF_FILES)
    message(STATUS "No AICPU OpDef files found, skip opdef ini generation.")
    return()
  endif()

  gen_aicpu_ini_from_opdef(
    OPS_SRC ${ALL_AICPU_OPDEF_FILES}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
  )
endfunction()

function(gen_aicpu_json_symbol enable_built_in)
  get_property(ALL_AICPU_JSON_FILES GLOBAL PROPERTY AICPU_JSON_FILES)
  get_property(ALL_AICPU_OPDEF_FILES GLOBAL PROPERTY AICPU_OPDEF_FILES)
  if(NOT ALL_AICPU_OPDEF_FILES AND NOT ALL_AICPU_JSON_FILES)
    message(STATUS "No aicpu opdef/json files to merge, skipping.")
    return()
  endif()

  set(MERGED_JSON ${CMAKE_BINARY_DIR}/cust_aicpu_kernel.json)
  if(enable_built_in)
    set(MERGED_JSON ${CMAKE_BINARY_DIR}/aicpu_math.json)
  endif()

  set(INPUT_JSONS "")
  if(ALL_AICPU_OPDEF_FILES)
    gen_aicpu_op_def_symbol()
    set(OPDEF_JSON ${CMAKE_BINARY_DIR}/aicpu_opdef_kernel.json)
    if(enable_built_in)
      set(OPDEF_JSON ${CMAKE_BINARY_DIR}/aicpu_math_opdef_kernel.json)
    endif()
    add_custom_command(
      OUTPUT ${OPDEF_JSON}
      COMMAND ${ASCEND_PYTHON_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/kernel/binary_script/parser_ini.py
              ${ASCEND_AUTOGEN_PATH}/aicpu_kernel.ini ${OPDEF_JSON}
      DEPENDS ${ALL_AICPU_OPDEF_FILES}
      COMMENT "Generating ${OPDEF_JSON} from aicpu_kernel.ini"
      VERBATIM
    )
    list(APPEND INPUT_JSONS ${OPDEF_JSON})
  endif()

  if(ALL_AICPU_JSON_FILES)
    list(APPEND INPUT_JSONS ${ALL_AICPU_JSON_FILES})
  endif()

  add_custom_command(
    OUTPUT ${MERGED_JSON}
    COMMAND bash ${CMAKE_SOURCE_DIR}/scripts/util/merge_aicpu_info_json.sh
            ${CMAKE_SOURCE_DIR} ${MERGED_JSON} ${INPUT_JSONS}
    DEPENDS ${INPUT_JSONS}
    COMMENT "Merging aicpu json inputs into ${MERGED_JSON}"
    VERBATIM
  )
  # Main target name aligned with current pipeline: OpDef -> ini -> json.
  add_custom_target(gen_aicpu_json_from_opdef DEPENDS ${MERGED_JSON})
  # Backward-compatible alias for historical scripts.
  add_custom_target(merge_aicpu_json ALL DEPENDS ${MERGED_JSON})
  install(
    FILES ${MERGED_JSON}
    DESTINATION ${AICPU_JSON_CONFIG}
    OPTIONAL
  )
endfunction()

function(gen_aicpu_kernel_symbol enable_built_in)
  if(NOT AICPU_CUST_OBJ_TARGETS)
    message(STATUS "No aicpu cust obj targets found, skipping.")
    return()
  endif()

  set(ARM_CXX_COMPILER ${ASCEND_DIR}/toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++)
  set(ARM_SO_OUTPUT ${CMAKE_BINARY_DIR}/libmath_aicpu_kernels.so)

  set(ALL_OBJECTS "")
  foreach(tgt IN LISTS AICPU_CUST_OBJ_TARGETS)
    list(APPEND ALL_OBJECTS $<TARGET_OBJECTS:${tgt}>)
  endforeach()

  message(STATUS "Linking aicpu_kernels with ARM toolchain: ${ARM_CXX_COMPILER}")
  message(STATUS "Objects: ${ALL_OBJECTS}")
  message(STATUS "Output: ${ARM_SO_OUTPUT}")

  add_custom_command(
    OUTPUT ${ARM_SO_OUTPUT}
    COMMAND ${ARM_CXX_COMPILER} -shared ${ALL_OBJECTS}
      -Wl,--whole-archive
      ${ASCEND_DIR}/lib64/libaicpu_context.a
      ${ASCEND_DIR}/lib64/libbase_ascend_protobuf.a
      -Wl,--no-whole-archive
      -Wl,-Bsymbolic
      -Wl,--exclude-libs=libbase_ascend_protobuf.a
      -Wl,-z,now
      -s
      -o ${ARM_SO_OUTPUT}
    DEPENDS ${AICPU_CUST_OBJ_TARGETS}
    COMMENT "Linking aicpu_kernels.so using ARM toolchain"
    COMMAND_EXPAND_LISTS
  )

  add_custom_target(aicpu_kernels ALL DEPENDS ${ARM_SO_OUTPUT})
  install(
    FILES ${ARM_SO_OUTPUT}
    DESTINATION ${AICPU_KERNEL_IMPL}
    OPTIONAL
  )
endfunction()

# Collects AICPU_HOST_OBJ_TARGETS (registered by add_aicpu_host_kernel_modules in func.cmake)
# and links all host OBJECT files into one SHARED library libopconstant_folding_math.so.
# Reference: same pattern as gen_aicpu_kernel_symbol (device side).
function(gen_aicpu_const_symbol)
  if(NOT AICPU_HOST_OBJ_TARGETS)
    message(STATUS "No builtin host aicpu targets found, skipping.")
    return()
  endif()

  set(CONST_SO_OUTPUT ${CMAKE_BINARY_DIR}/libopconstant_folding_math.so)

  set(ALL_OBJECTS "")
  foreach(tgt IN LISTS AICPU_HOST_OBJ_TARGETS)
    list(APPEND ALL_OBJECTS $<TARGET_OBJECTS:${tgt}>)
  endforeach()

  message(STATUS "Linking libopconstant_folding_math.so with host compiler")
  message(STATUS "Objects: ${ALL_OBJECTS}")
  message(STATUS "Output: ${CONST_SO_OUTPUT}")

  set(AICPU_HOST_CONST_LIBS
    -lc_sec
    -lgraph
    -lexe_graph
    -lregister
    -lpthread
    -ldl
  )

  add_custom_command(
    OUTPUT ${CONST_SO_OUTPUT}
    COMMAND ${CMAKE_CXX_COMPILER} -shared ${ALL_OBJECTS}
      -Wl,--whole-archive
          ${ASCEND_DIR}/lib64/libaicpu_context_host.a
          ${ASCEND_DIR}/lib64/libaicpu_nodedef_host.a
          ${ASCEND_DIR}/lib64/libhost_ascend_protobuf.a
      -Wl,--no-whole-archive
      -Wl,-Bsymbolic
      -Wl,--exclude-libs=libhost_ascend_protobuf.a
      -Wl,-z,now
      -s

      -L${ASCEND_DIR}/lib64
      ${AICPU_HOST_CONST_LIBS}

      -o ${CONST_SO_OUTPUT}
    DEPENDS ${AICPU_HOST_OBJ_TARGETS}
    COMMENT "Linking libopconstant_folding_math.so using host compiler okay."
    COMMAND_EXPAND_LISTS
  )

  add_custom_target(opconstant_folding_math_builtin ALL DEPENDS ${CONST_SO_OUTPUT})
  install(
    FILES ${CONST_SO_OUTPUT}
    DESTINATION ${AICPU_HOST_KERNEL_IMPL}
    OPTIONAL
  )
endfunction()

function(gen_onnx_plugin_symbol)
  if (NOT TARGET ${ONNX_PLUGIN_NAME}_obj)
    if(ENABLE_ONNX_PLUGIN)
      message(FATAL_ERROR "ONNX plugin requested, but no ONNX plugin sources were selected.")
    endif()
    return()
  endif()

  add_library(
    ${ONNX_PLUGIN_NAME} SHARED
    $<$<TARGET_EXISTS:${ONNX_PLUGIN_NAME}_obj>:$<TARGET_OBJECTS:${ONNX_PLUGIN_NAME}_obj>>
  )

  target_link_libraries(
    ${ONNX_PLUGIN_NAME}
    PRIVATE $<BUILD_INTERFACE:intf_pub_cxx14>
            c_sec
            -Wl,--no-as-needed
            register
            -Wl,--as-needed
            -Wl,--whole-archive
            rt2_registry_static
            -Wl,--no-whole-archive
            -Wl,-Bsymbolic
            unified_dlog
            $<$<CONFIG:Release>:-s>
    )

  target_link_directories(${ONNX_PLUGIN_NAME} PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)

  install(
    TARGETS ${ONNX_PLUGIN_NAME}
    LIBRARY DESTINATION ${ONNX_PLUGIN_LIB_INSTALL_DIR}
    )
endfunction()

function(gen_tf_plugin_symbol)
  if (NOT TARGET ${TF_PLUGIN_NAME}_obj)
    return()
  endif()

  # 获取 OBJECT 库的源文件
  get_target_property(_tf_plugin_sources ${TF_PLUGIN_NAME}_obj SOURCES)

  # 过滤出 tf_plugin.cpp 源文件
  if(_tf_plugin_sources)
    list(FILTER _tf_plugin_sources INCLUDE REGEX "_tf_plugin\\.(cpp|cc|hpp)$")
  endif()

  # 如果没有 tf_plugin 源文件，跳过库创建
  if(NOT _tf_plugin_sources)
    message(STATUS "No tf_plugin sources found for ${TF_PLUGIN_NAME}_obj, skipping tf_plugin library creation")
    return()
  endif()

  message(STATUS "tf_plugin sources for ${TF_PLUGIN_NAME}_obj: ${_tf_plugin_sources}")

  add_library(
    ${TF_PLUGIN_NAME} SHARED
    $<TARGET_OBJECTS:${TF_PLUGIN_NAME}_obj>
  )

  target_link_libraries(
    ${TF_PLUGIN_NAME}
            PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17>
            c_sec
            -Wl,--no-as-needed
            register
            -Wl,--as-needed
            -Wl,--whole-archive
            rt2_registry_static
            -Wl,--no-whole-archive
            -Wl,-Bsymbolic
            unified_dlog
            $<$<CONFIG:Release>:-s>
  )

  target_link_directories(${TF_PLUGIN_NAME} PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)

  install(
    TARGETS ${TF_PLUGIN_NAME}
    LIBRARY DESTINATION ${TF_PLUGIN_LIB_INSTALL_DIR}
    )
endfunction()

function(gen_norm_symbol)
  gen_common_symbol()

  gen_ophost_symbol()

  gen_opgraph_symbol()

  gen_opapi_symbol()

  gen_onnx_plugin_symbol()

  gen_tf_plugin_symbol()

  gen_aicpu_const_symbol()

  if(NOT DISABLE_AICPU AND ENABLE_PACKAGE)
    gen_aicpu_json_symbol(TRUE)
    gen_aicpu_kernel_symbol(TRUE)
  endif()
endfunction()

function(gen_cust_symbol)
  gen_ophost_symbol()

  gen_cust_opapi_symbol()

  gen_cust_optiling_symbol()

  gen_cust_proto_symbol()

  if(ENABLE_ONNX_PLUGIN)
    gen_onnx_plugin_symbol()
  endif()

  gen_aicpu_json_symbol(FALSE)

  gen_aicpu_kernel_symbol(FALSE)
endfunction()
