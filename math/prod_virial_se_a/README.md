# ProdVirialSeA

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                     |     √    |
| <term>Ascend 950PR&950DT系列产品</term>                     |     √    |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                               |    ×     |
| <term>Atlas训练系列产品</term>                               |    ×     |

## 功能说明

- 算子功能：ProdVirialSeA是DeepMD-kit深度势能模型中的位力（Virial）张量计算算子，用于计算基于SE（Smooth Edition）原子嵌入描述符的A类型（angular）位力张量。该算子接收网络梯度、内部导数、相对位置和邻居列表，通过三重张量缩并累加得到系统总位力张量和原子级位力张量。采用确定性实现，帧间多核并行、idz 9线程并行、串行累加，不使用原子操作。

- 计算公式：

$$
\text{virial}[\text{dd0}][\text{dd1}] = \sum_{i} \sum_{j} \sum_{\mu} \text{net\_deriv}[i][j][\mu] \times \text{rij}[i][j][\text{dd1}] \times \text{in\_deriv}[i][j][\mu][\text{dd0}]
$$

$$
\text{atom\_virial}[\text{j\_idx}][\text{dd0}][\text{dd1}] \mathrel{+}= \text{tmp}
$$

其中`nnei = n_a_sel + n_r_sel`，`ndescrpt = nnei * 4`，`tmp`为上述三重缩并的中间结果，按邻居索引`j_idx` scatter累加到对应原子的位力分量上。`j_idx`取自`nlist`，负值或越界时跳过。

## 参数说明

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>net_deriv</td>
      <td>输入</td>
      <td>网络梯度张量，shape为(nframes, nloc * ndescrpt)，公式中的net_deriv。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>in_deriv</td>
      <td>输入</td>
      <td>内部导数张量，shape为(nframes, nloc * ndescrpt * 3)，公式中的in_deriv。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rij</td>
      <td>输入</td>
      <td>邻居相对位置张量，shape为(nframes, nloc * nnei * 3)，公式中的rij。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>nlist</td>
      <td>输入</td>
      <td>邻居列表张量，shape为(nframes, nloc * nnei)，存储每个局部原子的邻居全局索引，负值或越界表示无效邻居。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>natoms</td>
      <td>输入</td>
      <td>原子数张量，shape为(2 + ntypes,)。natoms[0]为局部原子数（描述项，调用方应保证其等于nloc），natoms[1]=nall（总原子数，含ghost原子）。用于推导atom_virial的输出shape；natoms[1]在数据可读时必须大于0。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>virial</td>
      <td>输出</td>
      <td>系统总位力张量，shape为(nframes, 9)，3x3矩阵展平为9元素；数据类型与net_deriv一致。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>atom_virial</td>
      <td>输出</td>
      <td>原子级位力张量，shape为(nframes, nall * 9)，每个原子9元素；数据类型与net_deriv一致。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>n_a_sel</td>
      <td>属性</td>
      <td>A类型（angular）邻居选择数，与n_r_sel共同决定nnei = n_a_sel + n_r_sel。</td>
      <td>Int</td>
      <td>-</td>
    </tr>
    <tr>
      <td>n_r_sel</td>
      <td>属性</td>
      <td>R类型（radial）邻居选择数，与n_a_sel共同决定nnei = n_a_sel + n_r_sel。</td>
      <td>Int</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 确定性计算：默认确定性实现，帧间多核并行+idz 9线程并行+串行(i,j,μ)累加，不使用原子操作，多次运行结果bitwise一致。
- net_deriv、in_deriv、rij三个浮点输入的dtype必须一致；virial、atom_virial的数据类型由net_deriv推导，必须与net_deriv一致。
- 输入net_deriv、in_deriv、rij、nlist的shape秩必须为2，natoms的shape秩必须为1；输出virial、atom_virial的shape秩必须为2；四输入net_deriv、in_deriv、rij、nlist在shape[0]取值已知时必须一致（nframes）。
- nframes=0允许，输出为空张量；输入或输出的shape秩不满足上述要求、nframes取值非法（负值或超过INT32_MAX）、nloc<=0、atom_virial.shape[1]非正或非9的正整数倍，或net_deriv.shape[1]不能被ndescrpt整除时，校验失败并返回GRAPH_FAILED。
- atom_virial.shape[1]必须为9的正整数倍（nall = atom_virial.shape[1] / 9必须大于0），且natoms[1]可读时必须大于0并等于nall。
- natoms的dtype必须为INT32，shape size必须大于等于3（至少包含[nloc, nall, ...]三个元素）；natoms[0]与nloc相等为描述性约定，不作为拒绝条件。
- virial的shape必须为[nframes, 9]。
- n_a_sel和n_r_sel必须大于等于0，且n_a_sel + n_r_sel必须大于0；`ndescrpt = (n_a_sel + n_r_sel) * 4`，`nloc = net_deriv.shape[1] / ndescrpt`必须为大于0的整数，且满足`nloc * (n_a_sel + n_r_sel) * 4 == net_deriv.shape[1]`（不能整除或nloc<=0时校验失败）。
- n_a_sel与n_r_sel各自不得超过INT32_MAX，n_a_sel + n_r_sel不得超过INT32_MAX/4（536870911）；nall不得超过INT32_MAX/9（238609294）；Tiling写入int32的字段（needCoreNum、perCoreFrames、nframes、nloc、nall、nnei、nallX9、ndescrpt、avTileAtoms）均须在[0, INT32_MAX]范围内；`nloc * ndescrpt * 3`、`nloc * nnei * 3`、`nall * 9`、`nframes * nall * 9`、`nframes * shape[1]`等乘积须在int64范围内，溢出时校验失败。
- UB容量与对齐：扣除128KB固定开销后的可用UB须至少容纳34个float（16个float余量加每原子18个float的sum/comp双缓冲），否则校验失败；原子分块avTileAtoms取nall、按可用UB计算的上限与int32上限的最小值，kernel按8元素对齐分配双缓冲；该分块不构成额外的nall上限，nall按块处理。
- nlist中的邻居索引若为负值或大于等于nall，则该邻居被跳过（不参与累加）。
- 算子原型声明支持FLOAT、FLOAT16、DOUBLE三种数据类型，本算子仅支持FLOAT和FLOAT16，不支持DOUBLE。
- 上述校验失败时返回`GRAPH_FAILED`，并按校验类型记录错误码与参数日志（属性或数值越界为`EZ0026`，dtype不符为`EZ0020`/`EZ0021`，秩不符为`EZ0011`，shape关系不符为`EZ0008`/`EZ0009`/`EZ0010`，shape元素数不符为`EZ0015`，ubSize不足为`EZ0024`）。

## 调用说明

| 调用方式   | 样例代码 | 说明  |
| ------------ | ------------ | ------------ |
| 图模式调用 | [test_geir_prod_virial_se_a](./examples/test_geir_prod_virial_se_a.cpp) | 通过[算子IR](./op_graph/prod_virial_se_a_proto.h)构图方式调用ProdVirialSeA算子 |
