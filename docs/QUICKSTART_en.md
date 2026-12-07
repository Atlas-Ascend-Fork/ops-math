# Quick Start: Based on the ops-math Repository

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-18T08:28:47.037Z pushedAt=2026-11-18T08:43:54.621Z nl=2 -->

## Precautions

This guide helps you quickly get started with CANN and the `ops-math` operator repository. To help you quickly understand the complete operator development process, the **AddExample** operator is used as the practice object. The operator source code is located in `ops-math/examples/add_example`. The operation process is as follows:

1. **[Prerequisites](../README_en.md#️environment-preparation)**: Refer to the project README to complete environment preparation and source code download. This is not repeated here. For the quick start scenario, **CANNLab or Docker deployment is recommended** for simple operation.

   > **Note**: The CANNLab or Docker environment provides the latest CANN package by default. If you need to experience the latest capabilities of the master branch, set up the environment manually.

2. **[Build and Run](#1-build-and-run)**: Build and install the custom operator package to quickly call the operator.

3. **[Operator Development](#2-operator-development)**: Modify the existing operator Kernel to experience the complete loop of development, compilation, and verification.

4. **[Operator Debugging](#3-operator-debugging)**: Learn the methods of operator printing and performance collection.

5. **[Operator Verification](#4-operator-verification)**: Learn how to modify the operator example sample to verify the functional correctness of the operator under different inputs.

## 1. Build and Run

The purpose of this phase is to **quickly experience the standard project process** and verify whether the environment can successfully build, package, install, and run the operator source code.

> This guide uses the single-operator compilation process as an example. It also supports building all operators in the operator library, offline compilation, and other tasks. For common issues during build, see [*Build from Source Code*](en/install/compile.md).

### 1. Enter the Project Source Code Directory

- CANNLab cloud development environment:

   The project source code supporting the latest CANN package is provided by default. The resources are generally in the `/mnt/workspace/gitCode` directory. Enter the target branch source code directory.

- Non-CANNLab cloud development environment:

  Based on the source code and CANN version compatibility in the [release repository](https://gitcode.com/cann/release-management), run the following command to download the source code. \$\{tag\_version\} Replace with a published repository tag, for example, v9.0.0.

  ```bash
  git clone -b ${tag_version} https://gitcode.com/cann/ops-math.git && cd ops-math
  ```

> Note: To switch the source code version, follow these steps.
>
> 1. Run `git branch --show-current` to check the current branch, or `git describe --tags --exact-match` to identify the checked-out tag.
> 2. To switch tags, run `git fetch --tags origin` and then `git checkout ${tag_version}`. Checking out a tag leaves HEAD detached, so `git pull` cannot update a branch. Use a tag compatible with your CANN version.
> 3. To update a branch already cloned locally, first switch to it with `git switch <branch-name>`, then run `git pull --ff-only`.

### 2. Build the AddExample Operator

General command format: `bash build.sh --pkg --soc=<chip version> --ops=<operator name>`.

> **Note**: Before build, ensure that the CANN environment variables are configured. Otherwise, build may fail because `ASCEND_HOME_PATH` cannot be found. For the default path installation, run:
>
> ```bash
> source /usr/local/Ascend/cann/set_env.sh
> ```

Use the AddExample operator as an example. The build command is as follows:

```bash
bash build.sh --pkg --soc=${soc_version} --ops=add_example -j16
```

The ${soc_version} values corresponding to the product name are as follows. Pass parameters according to the actual scenario.

- Atlas A2 products: The value is ascend910b.
- Atlas A3 products: The value is ascend910_93.
- 950 products: The value is ascend950.

If the following information is displayed, the compilation is successful.

```output
Self-extractable archive "cann-ops-math-custom_linux-${arch}.run" successfully created.
```

After successful compilation, the run package is stored in the build_out directory under the project root directory.

### 3. Install the AddExample Operator Package

```bash
./build_out/cann-ops-math-*linux*.run
```

`AddExample` is installed in the `${ASCEND_HOME_PATH}/opp/vendors` path. `${ASCEND_HOME_PATH}` indicates the CANN software installation directory.

### 4. Configure Environment Variables

Add the path of the custom operator package to the environment variable to ensure that it can be found at runtime.

```bash
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_math/op_api/lib:${LD_LIBRARY_PATH}
```

### 5. Quick Verification: Run the Operator Sample

The general run command format is: `bash build.sh --run_example <operator name> <run mode> <package mode> --vendor_name=<custom operator package name>`.

Take AddExample as an example. It provides a simple operator sample `ops-math/examples/add_example/examples/test_aclnn_add_example.cpp`. Run this sample to verify whether the operator function is normal.

```bash
bash build.sh --run_example add_example eager cust --vendor_name=custom --soc=${soc_version}
```

- operator name: add_example
- run mode: eager
- package mode: cust
- --vendor_name (optional): vendor_name indicates the custom operator package name to build. The default name is custom.

> **Note**: When running the sample, ensure that the `--soc` parameter is consistent with the `--soc` value used when building the operator package. Otherwise, `error 161001` may be reported (for example, `aclnnXxxGetWorkspaceSize failed`). If this error occurs, return to [Section 2](#2-build-the-addexample-operator) to check the `--soc` value and then rebuild and install.

Expected output: The addition result of the `AddExample` operator is printed, indicating that the operator has been successfully deployed and correctly executed. In the sample, the first input starts from 1.0 and increments, and the second input is generated with a fixed random seed 42. Therefore, refer to the actual runtime value. Each result should equal the sum of the two inputs.

```output
Print the first 10 groups of data:
add_example first input[0] is: ..., second input[0] is: ..., result[0] is: ...
...
```

## 2. Operator Development

The purpose of this phase is to try to **modify the Kernel code** of the successfully run AddExample operator.

### 1. Modify the Kernel Implementation

Find the core kernel implementation file of the AddExample operator `ops-math/examples/add_example/op_kernel/add_example.h`, and try to change the Add operation in the operator to a Mul operation:

```cpp
__aicore__ inline void AddExample<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
    // === Replace Add with Mul here ===
    // AscendC::Add(zLocal, xLocal, yLocal, currentNum);
    AscendC::Mul(zLocal, xLocal, yLocal, currentNum);
    outputQueueZ.EnQue<T>(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}
```

### 2. Compile and Verify

Repeat the steps in the [Build and Run](#1-build-and-run) section:

1. **Rebuild**:

    First return to the project root directory. The build command is as follows:

    ```bash
    bash build.sh --pkg --soc=${soc_version} --ops=add_example -j16
    ```

    > **Note**: Fill in `${soc_version}` based on the actual chip model. The value method is the same as that in [Build the AddExample Operator](#2-build-the-addexample-operator).

2. **Reinstall**:

    ```bash
    ./build_out/cann-ops-math-*linux*.run
    ```

3. **Re-verify**:

    ```bash
    bash build.sh --run_example add_example eager cust --vendor_name=custom --soc=${soc_version}
    ```

4. **Success indicator**: The output result becomes a multiplication result. Each result should equal the product of the two inputs. The input data still uses the increment sequence and fixed random seed 42 in the sample. Refer to the actual runtime value.

    ```output
    Print the first 10 groups of data:
    add_example first input[0] is: ..., second input[0] is: ..., result[0] is: ...
    ...
    ```

## 3. Operator Debugging

In this phase, use AddExample as an example to add printing in the operator and collect operator performance data for subsequent problem analysis and location.

### 1. Operator Print

If the operator encounters issues such as execution failure or precision exceptions, add printing for problem analysis and location.

Modify the code in `ops-math/examples/add_example/op_kernel/add_example.h`.

- **printf**

  This API supports printing Scalar type data, such as integers, characters, and booleans. For details, see "Ascend C Operator Development APIs > Utils APIs > Debugging APIs > printf" in [*Ascend C APIs*](https://hiascend.com/en/document/redirect/CannCommunityAscendCApi).

  ```c++
  int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
  blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
  ubLength_ = tilingData->ubFactor;
  // Print the Block length computed by the current core
  AscendC::PRINTF("Tiling blockLength is %lld\n", blockLength_);
  ```

- **DumpTensor**

  This API supports dumping the content of a specified Tensor and printing custom additional information, such as the current line number. For details, see "Ascend C Operator Development APIs > SIMD APIs > Basic APIs > Debugging APIs > On-board Printing > DumpTensor" in [*Ascend C APIs*](https://hiascend.com/en/document/redirect/CannCommunityAscendCApi).

  ```c++
  DumpTensor(zLocal, 0, 128);
  ```

### 2. Performance Collection

After the operator function is verified to be correct, use the `msprof op` command to collect operator-level performance data.

1. **Generate an executable file**

    Call the example sample of the AddExample operator to generate the executable file (test_aclnn_add_example). The file is located in the `ops-math/build` directory of the project.

    ```bash
    bash build.sh --run_example add_example eager cust --vendor_name=custom --soc=${soc_version}
    ```

2. **Collect performance data**

    Enter the executable file directory `ops-math/build/` of the AddExample operator and run the following command:

    ```bash
    msprof op --application="./test_aclnn_add_example"
    ```

    After execution, the basic operator information (such as Op Name, Op Type, Task Duration, and Block Dim) and performance bottleneck prompts are printed directly.

The collection result is stored in the `OPPROF_*` folder under the `ops-math/build/` directory of the project. After the command is executed, the performance data file is automatically parsed and exported. If you need to further interpret each performance metric (such as pipeline ratio and bandwidth utilization), see [*msProf User Guide*](https://www.hiascend.com/en/document/redirect/CannCommunityToolMsprof).

## 4. Operator Verification

In this stage, modify the input data in the example sample of the AddExample operator to verify the function correctness of the operator in the currently supported scenarios.

### 1. Modify the Test Input

Find and edit `ops-math/examples/add_example/examples/test_aclnn_add_example.cpp` of `AddExample`, and modify the values of the input tensors.

**Modify input data**: Keep the currently supported shape unchanged, modify the initialization data, and construct input tensors with more distinction.

```c++
int main()
{
    // ... Initialization code ...

    // === ① Modify the input of selfX ===
    std::vector<int64_t> selfXShape = {32, 4, 4, 4};
    std::vector<float> selfXHostData(2048);
    // Change the increment sequence starting from 1.0 in the source code to 0-9 cyclic values
    for (int64_t i = 0; i < static_cast<int64_t>(selfXHostData.size()); ++i) {
        selfXHostData[i] = static_cast<float>(i % 10);
    }
    // === ② Modify selfYHostData by referring to selfX; the output variables are out/outShape ===

    // ... Subsequent execution code ...
}
```

> **Note**: The current sample operator does not fully generalize shape and dtype. Other input scenarios may not be supported. Do not modify the shape in the sample unless the support scope of Tiling and Kernel is extended accordingly.

### 2. Rebuild and Verify

1. Since only the example test code is modified, there is no need to rebuild the operator package.

2. Run the verification command again:

    ```bash
    bash build.sh --run_example add_example eager cust --vendor_name=custom --soc=${soc_version}
    ```

3. Observe whether the operator output result meets expectations.

## Conclusion

After the above process, you have basically completed the operator development process. If you want to further contribute new operators or learn more advanced development and debugging skills, see the [Advanced Tutorials](../README_en.md#learning-tutorials) and [Contribution Guide](../README_en.md#related-information) in the project README.
