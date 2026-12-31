# Data Structures

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-16T12:19:50.766Z pushedAt=2026-12-17T06:38:03.194Z nl=2 -->

This document describes the basic data structures that CANN operator APIs depend on. **Developers do not need to understand their internal implementation and can use them directly.**

Note that some basic data structures listed in this chapter can be created through the [public APIs](https://gitcode.com/cann/opbase/blob/9.3.0/docs/en/api/nnopbase/aclnn/0_aclnn_meta_api.md) in the opbase library, such as aclCreateTensor.

- **aclTensor**

  A structure defined by the framework for managing and storing tensor data (such as vectors, matrices, and other multi-dimensional data). This object can be created through the **aclCreateTensor** interface.

  ```c
  typedef struct aclTensor aclTensor;
  ```

- **aclScalar**

  A framework-defined structure for managing and storing scalar data (i.e., a single numeric value). The object can be created through the **aclCreateScalar** interface.

  ```c
  typedef struct aclScalar aclScalar;
  ```

- **aclIntArray**

  A framework-defined array structure for managing and storing integer data. The object can be created through the **aclCreateIntArray** interface.

  ```c
  typedef struct aclIntArray aclIntArray;
  ```

- **aclFloatArray**

  An array structure defined by the framework for managing and storing float32 data. This object can be created through the **aclCreateFloatArray** interface.

  ```c
  typedef struct aclFloatArray aclFloatArray;
  ```

- **aclBoolArray**

  An array structure defined by the framework for managing and storing Boolean data. This object can be created through the **aclCreateBoolArray** interface.

  ```c
  typedef struct aclBoolArray aclBoolArray;
  ```

- **aclTensorList**

  An array structure defined by the framework for managing and storing multiple tensor data. This object can be created through the **aclCreateTensorList** interface.

  ```c
  typedef struct aclTensorList aclTensorList;
  ```

- **aclScalarList**

  An array structure defined by the framework for managing and storing scalar data. This object can be created through the **aclCreateScalarList** interface.

  ```c
  typedef struct aclScalarList aclScalarList;
  ```

- **aclOpExecutor**

  An executor data structure defined by the framework, serving as a container for executing operator computations.

  Typically, when calling the one-stage operator interface aclxxXxxGetWorkspaceSize, the framework automatically creates an aclOpExecutor; after calling the two-stage interface aclxxXxx, the object is automatically released.

  ```c
  typedef struct aclOpExecutor aclOpExecutor;
  ```

- **aclrtStream**

  A stream processing data structure defined by the framework, used to manage and maintain the execution order of some asynchronous operations.

  ```c
  typedef void *aclrtStream;
  ```
