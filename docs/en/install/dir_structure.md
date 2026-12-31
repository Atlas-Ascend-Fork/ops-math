# Project Directory

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-16T12:24:43.358Z pushedAt=2026-12-17T06:38:03.235Z nl=2 -->

> Some directories listed in this chapter are optional. Refer to the actual deliverables. In particular, the **single operator directory** differs across use cases. The details are as follows:
>
> - If the op_host directory is missing, the implementation of another operator's op_host may be called. For the call logic, see the source code implementation in the op_api or op_graph directory of the operator. Alternatively, the Kernel may not have an Ascend C implementation yet. If needed, developers are welcome to refer to the [contribution guide](../../../CONTRIBUTING_en.md) to contribute the operator.
> - If the op_kernel directory is missing, the implementation of another operator's op_kernel may be called. For the call logic, see the source code implementation in the op_api or op_graph directory of the operator. Alternatively, the Kernel may not have an Ascend C implementation yet. If needed, developers are welcome to refer to the [contribution guide](../../../CONTRIBUTING_en.md) to contribute the operator.
> - If the op_api directory is missing, the operator does not support aclnn calls yet.
> - If the op_graph directory is missing, the operator does not support graph mode calls yet.

The full project directory hierarchy is described as follows:

```text
├── cmake                                               # Project compilation directory
│   ├── aclnn_ops_math.h.in                             # aclnn aggregate header file template
│   └── ...
├── common                                              # Project common header files and common code
│   ├── CMakeLists.txt
│   ├── inc                                             # Common header file directory
│   └── src                                             # Common code directory
├── experimental                                        # Directory for storing user-defined custom operators
│   ├── conversion                                      # Optional. Directory for user-developed conversion class operators
│   │   └── CMakeLists.txt
│   ├── math                                            # Optional. Directory for user-developed math class operators
│   │   └── CMakeLists.txt
│   ├── random                                          # Optional. Directory for user-developed random class operators
│   │   └── CMakeLists.txt
|   └── CMakeLists.txt
├── ${op_class}                                         # Operator classification, such as conversion, math, and random class operators
│   ├── ${op_name}                                         # Operator project directory. ${op_name} indicates the operator name (lowercase underscore form)
│   │   ├── CMakeLists.txt                              # Operator CMakeLists.txt entry
│   │   ├── README.md                                   # Operator introduction document
│   │   ├── docs                                        # Operator document directory
│   │   │   └── aclnn${OpName}.md                       # Operator aclnn API introduction document. ${OpName} indicates the operator name (upper camel case form)
│   │   ├── examples                                    # Operator call example directory
│   │   │   ├── test_aclnn_${op_name}.cpp               # Example of calling the operator through aclnn
│   │   │   └── test_geir_${op_name}.cpp                # Example of calling the operator through geir
│   │   ├── op_graph                                    # Graph fusion related implementation
│   │   │   ├── CMakeLists.txt                          # CMakeLists.txt file on the op_graph side
│   │   │   ├── ${op_name}_graph_infer.cpp              # InferDataType file, implementing operator data type derivation
│   │   │   ├── ${op_name}_proto.h                      # Operator prototype definition, used to identify the operator in the graph optimization and fusion phases
│   │   │   └── fusion_pass                             # Operator fusion rule directory
│   │   ├── op_host                                     # Host-side implementation
│   │   │   ├── config                                  # Optional. Binary configuration file. If not configured, the project is automatically generated
│   │   │   │   ├── ${soc_version}                      # Binary information configured for the operator on the NPU. ${soc_version} indicates the NPU model
│   │   │   │   │   ├── ${op_name}_binary.json          # Operator binary configuration file
│   │   │   │   │   └── ${op_name}_simplified_key.ini   # Operator SimplifiedKey configuration information
│   │   │   │   └── ...
│   │   │   ├── ${op_name}_def.cpp                      # Operator information library, defining basic operator information such as name, input and output, and data type
│   │   │   ├── ${op_name}_infershape.cpp               # Optional. InferShape implementation, deriving the output shape according to the operator shape. If not configured, the output shape is the same as the input shape
│   │   │   ├── ${op_name}_tiling_${sub_case}.cpp       # Optional. Tiling optimization for certain sub-scenarios. ${sub_case} indicates the sub-scenario. For example, ${op_name}_tiling_arch35 is the optimization for the arch35 architecture. If this file does not exist, it indicates that the operator has no specific Tiling strategy for the corresponding sub-scenario. Note: The Tiling implementation file name must contain the `_tiling` identifier to be recognized by the compilation system and participate in compilation
│   │   │   ├── ${op_name}_tiling_${sub_case}.h         # Optional. Header file used for Tiling implementation in the ${sub_case} sub-scenario
│   │   │   ├── ${op_name}_tiling.cpp                   # Optional. If this file does not exist, it indicates that there is no Tiling implementation in the corresponding scenario (dividing the tensor into multiple small blocks and distinguishing data types for parallel computation)
│   │   │   ├── ${op_name}_tiling.h                     # Optional. Header file used for Tiling implementation
│   │   ├── op_api                                      # Optional. Operator aclnn implementation file directory. If not configured, the project is automatically generated
│   │   │   ├── aclnn_${op_name}.cpp                    # Operator aclnn API implementation file
│   │   │   ├── aclnn_${op_name}.h                      # Operator aclnn API implementation header file
│   │   │   ├── ${op_name}.cpp                          # Operator l0 API implementation file
│   │   │   ├── ${op_name}.h                            # Operator l0 API implementation header file
│   │   │── op_kernel                                   # AI Core operator Device-side Kernel implementation
│   │   │   ├── ${sub_case}                             # Optional. Directory used by the ${sub_case} sub-scenario
│   │   │   │   ├── ${op_name}_${model}.h               # Operator kernel implementation file. ${model} indicates the user-defined file name suffix, usually the Tiling template name
│   │   │   │   └── ...
│   │   │   ├── ${op_name}_tiling_key.h                 # Optional. TilingKey file, defining the Key of the Tiling strategy and identifying different division methods. If not configured, it indicates that the operator has no corresponding Tiling strategy
│   │   │   ├── ${op_name}_tiling_data.h                # Optional. TilingData file, storing Tiling strategy related configuration information such as block size and parallelism. If not configured, it indicates that the operator has no corresponding Tiling strategy
│   │   │   ├── ${op_name}.cpp                          # Kernel entry file, containing the main function and scheduling logic
│   │   │   └── ${op_name}.h                            # Kernel implementation file, defining the Kernel header file, containing function declarations, structure definitions, and logic implementation
│   │   │── op_kernel_aicpu                             # Optional. AI CPU operator Device-side Kernel implementation
│   │   │   ├── ${op_name}_aicpu.cpp                    # Kernel entry file, containing the main function and scheduling logic
│   │   │   └── ${op_name}_aicpu.h                      # Kernel header file, containing function declarations, structure definitions, and logic implementation
│   │   └── tests                                       # Operator test case directory
│   │       ├── CMakeLists.txt
│   │       └── ut                                      # Optional. UT test cases. Develop the corresponding cases according to the actual situation
│   │           ├── CMakeLists.txt                      # UT case CMakeLists.txt file
│   │           ├── graph_plugin                        # graph_plugin test case directory
│   │           │   ├── CMakeLists.txt
│   │           │   └── fusion_pass                     # Fusion rule test case directory
│   │           │       └── CMakeLists.txt
│   │           ├── op_host                             # op_host test case directory
│   │           │   ├── CMakeLists.txt
│   │           │   ├── ${op_name}_regbase_tiling.h
│   │           │   ├── op_api                          # op_api test case directory
│   │           │   │   ├── CMakeLists.txt
│   │           │   │   └── test_aclnn_${op_name}.cpp   # Operator aclnn test case file
│   │           │   ├── test_${op_name}_${sub_case}.cpp # op_host test case file in the ${sub_case} sub-scenario
│   │           │   ├── test_${op_name}.cpp             # op_host test case file
│   │           │   ├── test_${op_name}_infershape.cpp  # Operator InferShape test case file
│   │           │   └── test_${op_name}_tiling.cpp      # Operator Tiling test case file
│   │           └── op_kernel                           # op_kernel test case directory
│   │               ├── CMakeLists.txt
│   │               │── test_${op_name}.cpp             # Operator Kernel test case file
│   │               └── ${op_name}_data                 # Optional. Data comparison and generation scripts that the op_kernel test cases depend on. If not configured, implement them manually in the corresponding cases
│   │                   ├── compare_data.py             # Data script
│   │                   └── gen_data.py                 # Data generation script
│   └── ...
├── docs                                                # Project related document directory
├── examples                                            # End-to-end operator development and call examples
│   ├── add_example                                     # AI Core operator example directory
│   │   ├── CMakeLists.txt                              # Operator compilation configuration file
│   │   ├── examples                                    # Operator usage example directory
│   │   ├── op_graph                                    # Operator graph construction related directory
│   │   ├── op_host                                     # Operator information library, Tiling, and InferShape related implementation directory
│   │   ├── op_kernel                                   # Operator Kernel directory
│   │   └── tests                                       # Operator test case directory
│   ├── add_example_aicpu                               # AI CPU operator example directory
│   │   ├── CMakeLists.txt                              # Operator compilation configuration file
│   │   ├── examples                                    # Operator usage example directory
│   │   ├── op_graph                                    # Operator graph construction related directory
│   │   ├── op_host                                     # Operator information library and InferShape related implementation
│   │   ├── op_kernel_aicpu                             # Operator Kernel directory
│   │   └── tests                                       # Operator test case directory
│   ├── add_example_c_api                               # C API operator example directory
│   │   ├── CMakeLists.txt                              # Operator compilation configuration file
│   │   ├── examples                                    # Operator usage example directory
│   │   ├── op_graph                                    # Operator graph construction related directory
│   │   ├── op_host                                     # Operator information library, Tiling, and InferShape related implementation directory
│   │   └── op_kernel                                   # Operator Kernel directory
│   ├── CMakeLists.txt
│   ├── fast_kernel_launch_example                       # Lightweight, high-performance operator development project template
│   │   ├── ascend_ops                                  # Example operator implementation directory
│   │   ├── cmake                                       # Build-related cmake script directory
│   │   ├── CMakeLists.txt                              # Operator compilation configuration file
│   │   ├── csrc                                        # C/C++ extension source code directory
│   │   ├── README.md                                   # Lightweight, high-performance operator development project description
│   │   ├── requirements.txt
│   │   ├── setup.py                                    # Build script
│   │   └── tests                                       # Test case directory
│   └── README.md                                       # Project example introduction document
├── scripts                                             # Script directory, containing custom operator and Kernel build-related configuration files
├── tests                                               # Project-level test directory
│   ├── requirements.txt                                # Third-party components that the test cases depend on
│   └── ut                                              # UT case project
│       ├── CMakeLists.txt                              # CMakeLists.txt script of the UT project
│       ├── common                                      # Common code used in the UT project
│       ├── op_api                                      # op_api test project
│       ├── op_host                                     # op_host test project
│       └── op_kernel                                   # op_kernel test project
├── CMakeLists.txt                                      # Project CMakeLists.txt entry
├── CONTRIBUTING.md                                     # Project contribution guide file
├── LICENSE                                             # Project open source license information
├── OAT.xml                                             # Configuration script used by the repository tool to check whether the License is compliant
├── README.md                                           # Project general introduction document
├── SECURITY.md                                         # Project security statement file
├── build.sh                                            # Project compilation script
├── classify_rule.yaml                                  # Component division information
├── install_deps.sh                                     # Project installation dependency package script
├── requirements.txt                                    # Third-party dependency packages of the project
└── version.cmake                                       # Project version information
```
