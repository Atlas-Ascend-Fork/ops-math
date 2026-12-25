# AddExampleAicpu

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| ---- | :----:|
|Atlas A3 products|√|
|Atlas A2 products|√|

## Function Description

- Operator function: performs the addition computation.

- Computation formula:

$$
y = x1 + x2
$$

## Parameter Description

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>Input</td>
      <td>Input parameter for the AddExampleAicpu computation, which is x1 in the formula.</td>
      <td>FLOAT, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Input parameter for the AddExampleAicpu computation, which is x2 in the formula.</td>
      <td>FLOAT, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output parameter for the AddExampleAicpu computation, which is y in the formula.</td>
      <td>FLOAT, INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

None

## Invocation Description

The [graph example](./examples/test_geir_add_example.cpp) calls `AddExampleAicpu`. This example provides no aclnn API for that operator. `aclnnAddExample` calls the [AI Core operator AddExample](../add_example/README_en.md) and cannot verify this AI CPU kernel.

Follow the [AI CPU development guide](../../docs/en/develop/aicpu_develop_guide.md) to build with `--ops=add_example_aicpu`, install the custom package, and set the environment variables. Run the following command from the repository root for Atlas A3 with the default vendor name.

```bash
bash build.sh --run_example add_example_aicpu graph cust --vendor_name=custom --soc=ascend910_93
```

Both FLOAT input tensors are filled with 2. The default addition prints `AddExampleAicpu result[0] = 4`. If you change the kernel to subtraction, rebuild and reinstall the package. The first output value should then be 0.
