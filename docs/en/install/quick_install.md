# Environment Deployment

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-16T12:25:26.540Z pushedAt=2026-12-17T06:38:03.241Z nl=2 -->

Before learning the operations in various [learning tutorials](../../../README_en.md#learning-tutorials), complete the basic environment setup and source code download by referring to the following steps. Ensure that the NPU driver, firmware, and CANN software (`Ascend-cann-toolkit` and `Ascend-cann-ops`) are installed.

## Environment Installation

This project provides multiple methods to set up the Ascend environment. Select one as needed.

> **Note**: The compilation state and runtime state mentioned in this document are defined as follows. Select based on actual conditions.
>
> - Compilation state: For the scenario of only compiling this project without running it, install only the CANN toolkit package.
> - Runtime state: For the scenario of running this project (compile and run, or run only), install the driver and firmware, the CANN toolkit package, and the CANN ops package.

|  Installation Method  |  Instruction  |  Use Case  |
| ----- | ------ | ------ |
|  CANNLab  | A one-stop development platform that provides an online Ascend environment that can run directly, with no manual installation required.<br>Currently provides single-node computing power and **installs the latest version of the CANN package by default**. | Ideal for developers without Ascend devices|
|  Docker  | A Docker image is an efficient deployment method with the CANN package and essential dependencies pre-integrated.<br>Currently applicable to Atlas A2 and A3 products. The supported operating systems are ubuntu22.04 and openeuler24.03. **Installs the latest version of the CANN package by default**. |Ideal for developers with Ascend devices who need to quickly set up the environment.|
|  Manual  | Manually install the CANN package and basic dependencies, which delivers high flexibility. |Ideal for developers with Ascend devices who want to manually install the CANN package or try the latest master branch capabilities.|
|  Spack  | A package management tool that automatically installs dependencies and manages compilation options. Supports one-click scripts or custom configuration.<br>**Automatically installs the CANN package and compilation dependencies** (for the runtime state, install the driver and firmware on the host machine in advance). | Suitable for developers with Ascend devices who need automated management of CANN package versions, compilation options, and dependencies, and support multiple configurations and customized builds (especially suitable for HPC environments).|

### Method 1: CANNLab

For developers without Ascend devices, use CANNLab directly, that is, the "**one-stop development platform**". This platform provides an online Ascend environment that can run directly. The essential driver, firmware, software packages, and dependencies are already installed in the environment, with no manual installation required.

> **Note**: The environment installs the latest version of the CANN package by default. When downloading the source code, ensure it matches the software. For more information about the development platform, refer to the [CANNLab guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md).

1. Enter the open-source project and click **CANNLab**. Log in with an authenticated Huawei Cloud account. If you have not registered or authenticated, complete the process according to the on-screen prompts.

   <img src="../figures/cloud_IDE.png" alt="Cloud platform"  width="750px" height="85px">

2. Create an NPU environment and configure the specifications according to the on-screen prompts. After starting the cloud development environment, click "`Connect > WebIDE`" to enter the one-stop development platform. The current open-source project resources are in the /mnt/workspace/gitCode directory by default.

   <img src="../figures/web_IDE.png" alt="Cloud platform"  width="1000px" height="280px">

### Method 2: Docker

For developers with Ascend devices, if you want to quickly set up the Ascend environment, use Docker image deployment.

> **Note**:
>
> - The image file is large, so the download takes some time. Wait patiently. For the options of the docker command, query them through `docker --help`.
> - The environment installs the latest version of the CANN package by default. When downloading the source code, ensure it matches the software.

1. **Install the driver (runtime dependency)**

   The driver is a runtime dependency. If only compiling operators, it can be omitted. Use `npu-smi info` to check whether there is NPU-related information. If not, refer to *[CANN Quick Installation](https://www.hiascend.com/cann/download)* to complete the driver installation:

   - Step 1: On the page, select your product series, CPU architecture, and operating system. For the installation method, select "Online Installation (Yum)".
   - Step 2: Follow the on-screen instructions to complete the three stages in order: "Configure User Group", "Install Dependencies & Configure Sources", and "Install NPU Driver".
   - Step 3: Execute `npu-smi info`. If the NPU device information displays normally, the driver installation is successful.

2. **Download the image**

   - Step 1: Log in to the host machine as the root user. Ensure that the Docker engine (version 1.11.2 or later) is installed on the host machine. Use `docker --version` to check the Docker version. If not, refer to the [official Docker installation guide](https://docs.docker.com/engine/install/).
   - Step 2: Pull the image with the CANN software package and the dependencies required by `ops-math` pre-integrated from the [Ascend image repository](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884).

      An example is as follows. Replace the CANN version number, chip series, operating system, python version, and other information by yourself. The supported values of each field can be queried on the Ascend image repository page above.

      ```bash
      # Take cann:9.1.0-beta.1 as an example
      docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12-devel
      ```

      > **Note**: The image tag format is `<CANN version>-<chip series>-<operating system>-<Python version>-devel`. Images with the `-devel` suffix are operator development images that contain operator development compilation dependencies.

3. **Run Docker**

    After pulling the image, start the container with specific arguments so that the Ascend devices of the host can be accessed inside the container.

    ```bash
    docker run --name cann_container --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info -v /etc/ascend_install.info:/etc/ascend_install.info -it swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12-devel bash
    ```

    > **Note**: `--name` specifies the container name. Replace it with a custom name that is easy to identify. If the name is already in use, the container fails to start.

    | Parameter | Description | Note |
    | :--- | :--- | :--- |
    | `--name cann_container` | Specifies a name for the container for ease of management. | Customizable. |
    | `--device /dev/davinci0` | Maps the NPU of the host machine into the container. Multiple NPUs can be specified for mapping. | Must adapt to the actual conditions: `davinci0` corresponds to NPU 0 in the system. Run `npu-smi info` on the host machine first, and modify this number according to the device numbers displayed in the output (such as `NPU 0`, `NPU 1`).|
    | `--device /dev/davinci_manager` | Maps the NPU management interface. | - |
    | `--device /dev/devmm_svm` | Maps the device memory management interface. | - |
    | `--device /dev/hisi_hdc` | Maps the communication interface between the host and the device. | - |
    | `-v /usr/local/dcmi:/usr/local/dcmi` | Mounts the tools and libraries related to the Device Container Management Interface (DCMI). | - |
    | `-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi` | Mounts the `npu-smi` tool. | Enables running this command directly inside the container to query the NPU status and performance information.|
    | `-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/` | Key mount: Maps the NPU driver libraries of the host machine into the container. | - |
    | `-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info` | Mounts the driver version information file. | - |
    | `-v /etc/ascend_install.info:/etc/ascend_install.info` | Mounts the CANN software installation information file. | - |
    | `-it` | A combined argument of `-i` (interactive) and `-t` (allocating a pseudo-terminal). | - |
    | `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-beta.1-910b-ubuntu22.04-py3.12-devel` | Specifies the Docker image to run. | Ensure that this image name and tag are exactly the same as the image you pulled through `docker pull`. |
    | `bash` | The command executed immediately after the container starts. | - |

### Method 3: Manual Installation

For developers with Ascend devices, if you want to manually set up the Ascend environment, refer to the following steps.

#### Install Software

- **Scenario 1: Experience the latest master capabilities or development based on the CANN weekly version**

    Refer to *[CANN Quick Installation](https://www.hiascend.com/cann/download?versionId=811&ids=d806%2Ch0501%2Ch0601%2Ch0703&currentTab=1)*, select `Weekly version`, and download the corresponding package based on the product series, CPU architecture, operating system, etc. Finally, complete the installation by referring to the commands provided on the page.

- **Scenario 2: Experience branch capabilities or development based on the CANN stable version**

    Refer to *[CANN Quick Installation](https://www.hiascend.com/cann/download)*, select `Stable version` (only CANN 8.5.0 and later versions are supported), and download the corresponding package based on the product series, CPU architecture, operating system, etc. Finally, complete the installation by referring to the commands provided on the page.

#### Install Basic Dependencies

The basic dependencies of this project are as follows. Ensure that the version number requirements are met.

- Python >= 3.7.0 (recommended version <= 3.10)
- gcc/g++ >= 7.3.0
- cmake >= 3.16.0
- pigz (optional, improves packaging speed after installation, recommended version >= 2.4)
- dos2unix
- make
- patch
- GoogleTest (required only when executing UT, recommended version [release-1.11.0](https://github.com/google/googletest/releases/tag/release-1.11.0))

The above dependencies can be installed with one click through the project script. The operation steps are as follows:

1. Download the source code.

    Download the branch source code matching the CANN version. The command is as follows. Replace `${tag_version}` with the branch tag name.

    ```bash
    git clone -b ${tag_version} https://gitcode.com/cann/ops-math.git
    cd ops-math
    ```

2. Install dependencies.

    First, install the above dependencies with one click through `install_deps.sh` in the project root directory. The command is as follows. If an unsupported system is encountered, adapt it by yourself by referring to this file.

    ```bash
    bash install_deps.sh
    ```

    Then, continue to install the Python third-party library dependencies through `requirements.txt` in the project root directory. The command is as follows.

    ```bash
    pip3 install -r requirements.txt
    ```

### Method 4: Spack Installation

Suitable for developers who want to install dependencies quickly and configure compilation options flexibly. Spack automatically installs the CANN software packages (toolkit and ops) and compilation dependencies. For the runtime state, install the driver and firmware on the host machine in advance (if only compiling operators, this can be omitted).

#### Prerequisite Dependencies

Although Spack automatically installs related dependencies, Spack still needs some prerequisite dependencies to support its own operation:

- Python >= 3.7.0 (recommended version <= 3.10)
- gcc/g++ >= 7.3.0
- patch
Install them manually, or refer to [Install Basic Dependencies](./quick_install.md#install-basic-dependencies)

#### Quick Build

Enter the project root directory and run the one-click script:

```bash
cd ${local_repo_path}/ops-math # ${local_repo_path} is the path of the local code repository
source spack/prepare_cann_env.sh
spack install --add cann-ops-math@${cann_version} soc=${soc_name} # The ops package is a runtime dependency. If only compiling operators, this package can be omitted.
```

prepare_cann_env.sh automatically installs Spack, sets up the build environment, pulls related dependencies, and completes the build. The default build scenario is compiling the ops-math package. For other build scenarios, refer to [compile.md](./compile.md#scenarios-using-spack)

#### Artifact Location

**View the artifact location:**```spack location -i cann-ops-math```
The artifact here refers to the run package. In fact, the run package is automatically installed to `$ASCEND_HOME_PATH`. It can also be found in the build_out directory under the code root directory.

#### More Spack Operations

For finer control of the installation process with Spack, refer to [spack_quick_install.md](./spack_quick_install.md)

## Environment Verification

After installing the CANN package, verify whether the environment and the driver are normal.

- **Check the NPU device**

    ```bash
    # Run npu-smi. If the device information displays normally, the driver is normal.
    npu-smi info
    ```

- **Check the CANN version**

    ```bash
    # View the CANN toolkit package version information (installed to the default path)
    # Docker deployment and manual installation scenarios:
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_toolkit_install.info
    # CANNLab scenario:
    cat /home/developer/Ascend/cann/${arch}-linux/ascend_toolkit_install.info
    spack location -i cann-toolkit # Spack installation scenario

    # View the CANN ops package version information (installed to the default path)
    # Docker deployment and manual installation scenarios:
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_ops_install.info
    # CANNLab scenario:
    cat /home/developer/Ascend/cann/${arch}-linux/ascend_ops_install.info
    spack location -i cann-ops # Spack installation scenario
    ```

    `${arch}` can be queried through `uname -m` for the current architecture, such as aarch64 and x86_64.

## Environment Variable Configuration

Select the appropriate command as needed to make the environment variables take effect. In the Spack scenario, the environment variables are already set automatically, so skip this step.

```bash
# Installed to the default path, using the root user as an example (for non-root users, replace /usr/local with ${HOME})
source /usr/local/Ascend/cann/set_env.sh
# Installed to a specified path
# source ${install_path}/cann/set_env.sh
```
