#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Print the effective remote builtin repository destination without fetching it."""

import spack.config
import spack.repo


def main():
    config = spack.config.CONFIG.get("repos")
    descriptor = spack.repo.parse_config_descriptor(
        "builtin", config["builtin"], spack.repo.package_repository_lock()
    )
    if not isinstance(descriptor, spack.repo.RemoteRepoDescriptor):
        raise SystemExit("builtin repository is not configured as a remote repository")
    print(descriptor.destination)


if __name__ == "__main__":
    main()
