# build Parameters

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-16T12:23:04.824Z pushedAt=2026-12-17T06:38:03.228Z nl=2 -->

## Introduction

build.sh is the build script of this project. It is located in the project root directory by default. It automatically compiles, links, and configures the source code to generate executable files, library files, or other target files that can be installed or run directly. Specifically, the script implements multiple functions by configuring different parameters, including building multiple target libraries (such as libophost_math.so), compiling operator packages, and running unit tests.

## Instructions

1. **Environment variables**

   Complete the environment variable configuration by referring to [Environment Deployment](quick_install.md).

   ```bash
   # Default path installation, using the root user as an example
   source /usr/local/Ascend/cann/set_env.sh
   ```

2. **Build command format**

   The following uses the command for compiling an operator package as an example. In this use case, `--vendor_name`, `--ops`, and `-j` are optional. An appropriate number of compilation threads can speed up compilation.

   ```bash
   bash build.sh --pkg --soc=${soc_version} [--vendor_name=${vendor_name}] [--ops=${op_list}] [-j${n}]
   ```

   For the meanings of all parameters, see the parameter description below. Select appropriate parameters based on the actual situation.

## Parameters

build.sh supports multiple functions. Run the following command to view all function parameters.

```bash
bash build.sh --help
```

| Parameter              | Required/Optional  | Parameters                                                                         |
|------------------|--------|------------------------------------------------------------------------------|
| -j${n}           | Optional     | Specifies the number of compilation threads. ${n} is the specific number of threads, and the default value is 8 (for example, -j8). If the number of threads exceeds the number of CPU cores, it is automatically adjusted to the number of CPU cores.                   |
| -v               | Optional     | Views the CMake compilation configuration information.                                                               |
| -O${n}           | Optional     | Specifies the compilation optimization level. Supports O0/O1/O2/O3 (for example, -O3). ${n} is the optimization level identifier.                                   |
| -u               | Optional     | Enables the unit test (UT) compilation mode. When used alone, compiles all UT targets. When used together with --ophost, --opapi, --opgraph, or --opkernel, compiles the corresponding UT targets. |
| --help, -h       | Optional     | Prints the script help information.                                                                  |
| --ops            | Optional     | Specifies the operators to be compiled, for example, add,add_lora. Multiple operators are separated by commas ",". Cannot be used together with --ophost, --opapi, or --opgraph. |
| --soc            | Optional     | Specifies the NPU model. Only one NPU model is supported per compilation.                                           |
| --jit            | Optional     | In the static graph use case, when compiling the entire `cann-${soc_name}-ops-math_${cann_version}_linux-${arch}.run` package, the operator binary files do not need to be compiled (the graph runtime compiles them online). Configure this option to speed up compilation. |
| --static         | Optional     | After configuration, generates static library files, including libcann_math_static.a and aclnn API header files. Used together with --pkg to generate a static library package. |
| --vendor_name    | Optional     | Specifies the name of the custom operator package. The default value is custom.                                                      |
| --build-type     | Optional     | Specifies the build type. Supports Release/Debug (for example, --build-type=Debug). The default value is Release. Cannot be used together with --mssanitizer, --oom, or --dump_cce. |
| --cov            | Optional     | Enables unit test code coverage statistics (must be used together with -u). Uses lcov to generate the coverage report.                                           |
| --noexec         | Optional     | Only compiles the unit test binary files and does not automatically run the compiled UT executable files.                                               |
| --opkernel       | Optional     | Compiles the binary kernel (kernel logs are stored in build/binary/${soc}/bin/build_log).                       |
| --pkg            | Optional     | Generates the installation package. Cannot be used together with -u (UT mode), --ophost, --opapi, or --opgraph.                            |
| --asan           | Optional     | Enables the ASAN (AddressSanitizer) memory detection function.                                              |
| --valgrind       | Optional     | Uses valgrind to run unit tests for memory detection (must be used together with -u). After it is enabled, ASAN and --noexec are disabled.                               |
| --make_clean     | Optional     | Performs basic cleanup (cleans compilation artifacts). The script exits after execution.                                                    |
| --ophost         | Optional     | Compiles the libophost_math.so library. Cannot be used together with --pkg or --ops.                                     |
| --opapi          | Optional     | Compiles the libopapi_math.so library. Cannot be used together with --pkg or --ops.                                      |
| --opgraph        | Optional     | Compiles the libopgraph_math.so library. Cannot be used together with --pkg or --ops.                                    |
| --onnxplugin     | Optional     | Compiles the liboponnx_plugin_math.so library.                                                          |
| --tfplugin       | Optional     | Compiles the liboptf_plugin_math.so library.                                                            |
| --aicpu          | Optional     | Compiles only AICPU-related tasks.                                                                      |
| --noaicpu        | Optional     | Disables AICPU-related compilation.                                                                        |
| --opkernel_aicpu | Optional     | Compiles the AICPU operator kernel.                                                                        |
| --build-type     | Optional     | Specifies the build type. Supports Release/Debug. The default value is Release.                                              |
| --module_extension | Optional   | Specifies an additional module extension directory for scanning newly added operator definition files (_def.cpp).                                   |
| --example_name   | Optional     | Used together with --run_example to specify the name of a sample to be compiled and run separately.                                              |
| --rule_launch    | Optional     | Specifies the CMake RULE_LAUNCH_COMPILE and RULE_LAUNCH_LINK commands (such as ccache and other compilation acceleration tools).                |
| --gtest_filter   | Optional     | Specifies the gtest filter mode. Runs only the UT cases matching the mode, for example, --gtest_filter=AddTest*.                          |
| --ccache         | Optional     | Enables or disables ccache compilation acceleration. The value is on/off/true/false/disable, and the default value is on.                             |
| --run_example    | Optional     | Compiles the sample of the specified operator and mode, and runs the compiled executable file.                                                    |
| --simulator      | Optional     | Enables the simulator mode to run the --run_example task. In simulator mode, the corresponding simulation library is linked based on soc_version.          |
| --genop          | Optional     | Creates the initial directory of an AI Core custom operator.                                                          |
| --genop_aicpu    | Optional     | Creates the initial directory of an AI CPU custom operator.                                                           |
| --experimental   | Optional     | Compiles the user operators in the experimental directory.                                                           |
| --mssanitizer    | Optional     | Enables the kernel-side mssanitizer memory detection function. Cannot be used together with --bisheng_flags.                                    |
| --oom            | Optional     | Enables the kernel-side oom memory detection function. Cannot be used together with --bisheng_flags.                                            |
| --dump_cce       | Optional     | Enables the kernel-side function of dumping precompiled files. Cannot be used together with --bisheng_flags.                                         |
| --bisheng_flags  | Optional     | Specifies the Bisheng compiler compilation parameters. Multiple compilation parameters are separated by commas ",". Cannot be used together with --mssanitizer, --oom, or --dump_cce.     |
| --kernel_template_input     | Optional     | Specifies the template parameters for kernel compilation. Multiple template parameters are separated by semicolons ";". Used together with --ops, and only one operator can be specified.     |
| --cann_3rd_lib_path         | Optional     | The directory where third-party libraries are stored in offline compilation scenarios.                                                   |
| --no_force       | Optional     | When the operator to be compiled depends on other operators, the binary files of the other operators are not compiled.                                       |
