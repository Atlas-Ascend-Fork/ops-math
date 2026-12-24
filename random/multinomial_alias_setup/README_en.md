# MultinomialAliasSetup

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| ---- | :----:|
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    √     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

- Operator function: prepares the alias table for MultinomialAliasDraw, and outputs the alias table j and the probability table q.

## Parameter Description

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 140px">
  <col style="width: 140px">
  <col style="width: 320px">
  <col style="width: 305px">
  <col style="width: 100px">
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
      <td>probs</td>
      <td>Input</td>
      <td>Probabilities of the classes, a 1-D tensor.</td>
      <td>FLOAT, DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>j</td>
      <td>Output</td>
      <td>Alias table.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>q</td>
      <td>Output</td>
      <td>Probability table.</td>
      <td>FLOAT, DOUBLE</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

- probs must be a 1-D tensor, and its elements cannot be negative.

## Invocation Description

| Invocation Method | Sample Code | Description |
|--------|--------|--------|
| Graph-mode invocation | - | This operator runs on AI CPU and can be invoked by building a graph through the [operator IR](./op_graph/multinomial_alias_setup_proto.h). |
