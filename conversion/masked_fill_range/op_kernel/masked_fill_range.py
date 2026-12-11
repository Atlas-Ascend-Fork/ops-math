# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# ruff: noqa: F821
from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
from pypto_pro.runtime.tilingkey import TilingKeyField


@dataclass
class MaskedFillRangeTiling:
    rows: int  # 行视图行数（3D 为 N*C）
    cols: int  # 行视图列数（填充维长度）
    rounds: int  # 填充轮数（start/value 第一维）
    batches: int  # 有效批数 min(B, 行数需求)：行 r 的批 b=r//repeat 仅 b<batches 时填充
    winStride: int  # GM 上 start/end 第二维原值 B：窗口 (i, b) 的 GM flat 索引为 i*winStride+b，
    # 不得用 batches 作步长（1D 恒 batches=1 而 B 可 >1，错位会读成第 0 轮
    # 的第 1/2/... 窗口列）
    repeat: int  # 每 batch 覆盖的 kernel 行数（行 r -> 批 b = r // repeat）
    fillMode: int  # 0=WINDOW 行内 clamp 窗口（1D/2D/3D axis2）；1=ROW_B 3D axis0
    # 整片填充（k=row//repeat=n）；2=ROW_C 3D axis1 整行填充
    # （k=row%repeat=c）
    tileCols: int  # Host 按 dtype tile 上限（maxTileD）、列长度和核心数选取的列块宽度


class MaskedFillRangeTilingKey:
    Dtype = TilingKeyField(bits=2, values=[0, 1, 2, 3])  # 0=FP32 1=FP16 2=INT32 3=INT8
    # Win=1：窗口元数据（start/end/value）常驻 UB，kernel 用 pl.getval 从 UB tile
    # 标量读取（门限见 op_host/arch35/masked_fill_range_tiling.cpp 的 Win 判定，
    # 全 dtype、全 fillMode 通用）；Win=0：逐轮直读 GM 标量。两条路径的向量填充
    # 均为前缀掩码域（_fill_one_chunk），仅元数据读取源不同
    Win = TilingKeyField(bits=1, values=[0, 1])  # 0=元数据直读 GM 1=元数据常驻 UB


# ================================================================
#  Platform & layout constants（dav_3510）
# ================================================================
_REG_BYTES = 256  # 单条向量寄存器字节数；各 dtype lane 数 = _REG_BYTES // 元素字节
_UB_BYTES = 253952  # UB(Vec) 总容量；UB 布局占用见 masked_fill_range 内注释
_DATA_GROUP_DEPTH = 2  # data tile group 双缓冲深度
_META_ELEM_BYTES = 4  # 常驻元数据 start/end 的元素字节数（int32）
_META_GROUP_DEPTH = 1  # 常驻窗口元数据 tile group 深度

# dtype 元素字节数（UB 布局与 tile 容量推导用）
_BYTES_32B = 4  # FP32 / INT32
_BYTES_16B = 2  # FP16
_BYTES_8B = 1  # INT8

# 各 dtype 的向量 lane 数（= _REG_BYTES // _BYTES_*B）
_LANES_32B = _REG_BYTES // _BYTES_32B
_LANES_16B = _REG_BYTES // _BYTES_16B
_LANES_8B = _REG_BYTES // _BYTES_8B
# INT8 掩码安全处理粒度（128 元素 = 半寄存器）：vf.update_mask 的前缀掩码
# VL 枚举上限为 VL128（pypto_pro MaskPattern.VL1..VL128），INT8 全寄存器
# 256 lane 上 sl/el ∈ (128, 256] 越界会产生错误掩码（窗口起点落在 256 lane
# 网格的 lane>=128 处即窗口段整段漏填）。
# 故 INT8 的 update_mask 路径一律按 128 粒度处理；无掩码路径（如
# _fill_whole_tile 的整向量直写）不受此约束，仍可用 256 全宽。
# 与 tiling 侧 INT8 LANE_WIDTH_8B_MASK（op_host/arch35/masked_fill_range_tiling.cpp）统一口径
_LANES_8B_MASK = 128

# dtype 枚举（TilingKeyField.Dtype values 的镜像；与 op_host
# arch35/masked_fill_range_tiling.cpp 的 DTYPE_* constexpr 一一对应，
# 跨文件契约勿单独改动）
_DTYPE_FP32, _DTYPE_FP16, _DTYPE_INT32, _DTYPE_INT8 = 0, 1, 2, 3


# 按 dtype 扩大数据 tile（元素数），维持 data 双缓冲区约 128KB 不变；
# 与 op_host/arch35/masked_fill_range_tiling.cpp 的 TILE_D/TILE_D_FP16/
# TILE_D_INT8 跨文件契约对应，勿单独改动
# INT8 上限必须 <=32768：cols==65536 时 _fill_whole_tile 的 VF 整向量直写
# （lanes=256，256 次 pl.range 迭代）会因循环上界/偏移的 16-bit 溢出整段失效，
# 输出残留 UB 陈旧内容；实测 32768 及以下安全，勿改回 65536
_TILE_D_32B = 16384
_TILE_D_16B = 32768
_TILE_D_8B = 32768
# UB 常驻窗口元数据 tile 容量（int32 lanes）：tiling 侧 META_TILE_LANES=128
# 按 (rounds-1)*winStride+batches<=128 下发 Win=1，保证 getval 索引不越界；
# 128 即 UB 元数据 tile 的静态容量上界
_TILE_R = 128
# 并行度下限：每个 block 至少分到的任务数，行打包因子据此收缩，避免打包后
# 任务数少于 block 数导致部分 block 空转
_MIN_TASKS_PER_BLOCK = 2


@pl.vector_function
def _fill_one_chunk(
    data,  # [1, tile_d] data tile
    s: pl.DT_INT64,
    e: pl.DT_INT64,
    v: pl.DT_FP32,
    v_i: pl.DT_INT64,
    cols: pl.DT_INT64,
    col: pl.DT_INT64,
    base: pl.DT_INT64,
):
    if Dtype == _DTYPE_FP32:  # noqa: F821
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    elif Dtype == _DTYPE_FP16:  # noqa: F821
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    elif Dtype == _DTYPE_INT32:  # noqa: F821
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
    else:
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT8)
    if Dtype in (_DTYPE_FP32, _DTYPE_INT32):  # noqa: F821
        lanes = _LANES_32B
    elif Dtype == _DTYPE_FP16:  # noqa: F821
        lanes = _LANES_16B
    else:
        # INT8 掩码安全粒度 128（update_mask VL 上限），勿改回 _LANES_8B=256
        lanes = _LANES_8B_MASK
    active = pl.min(cols, lanes)
    acc = vf.load_align(data, [0, col])
    # 窗口完全在当前向量右侧时，未钳位的 sl 可能大于有效 lane 数。
    sl = pl.min(pl.max(s - base, 0), active)
    el = pl.min(e - base, active)
    el = pl.max(el, 0)
    if Dtype == _DTYPE_FP32:  # noqa: F821
        below_start = vf.update_mask(sl, dtype=pl.DT_FP32)
    elif Dtype == _DTYPE_FP16:  # noqa: F821
        below_start = vf.update_mask(sl, dtype=pl.DT_FP16)
    elif Dtype == _DTYPE_INT32:  # noqa: F821
        below_start = vf.update_mask(sl, dtype=pl.DT_INT32)
    else:
        below_start = vf.update_mask(sl, dtype=pl.DT_INT8)
    below_start = vf.not_(below_start, lane)
    if Dtype == _DTYPE_FP32:  # noqa: F821
        below_end = vf.update_mask(el, dtype=pl.DT_FP32)
    elif Dtype == _DTYPE_FP16:  # noqa: F821
        below_end = vf.update_mask(el, dtype=pl.DT_FP16)
    elif Dtype == _DTYPE_INT32:  # noqa: F821
        below_end = vf.update_mask(el, dtype=pl.DT_INT32)
    else:
        below_end = vf.update_mask(el, dtype=pl.DT_INT8)
    window = vf.and_(below_end, below_start, lane)
    if Dtype == _DTYPE_INT32:  # noqa: F821
        vreg = vf.full(v_i, lane, dtype=pl.DT_INT32)
    elif Dtype == _DTYPE_FP32:  # noqa: F821
        vreg = vf.full(v, lane, dtype=pl.DT_FP32)
    elif Dtype == _DTYPE_FP16:  # noqa: F821
        vreg = vf.full(v, lane, dtype=pl.DT_FP16)
    else:
        vreg = vf.full(v, lane, dtype=pl.DT_INT8)
    acc = vf.select(vreg, acc, window)
    vf.store_align(data, acc, lane, [0, col])


@pl.vector_function
def _fill_whole_tile(data, v: pl.DT_FP32, v_i: pl.DT_INT64, cols: pl.DT_INT64):
    # 整块直写：两处调用——(1) fillMode!=0 整行/整片命中；(2) fillMode==0 的
    # "最后一轮整块覆盖"快路径（base_idx）。均无需 load x、无需构造掩码。
    # value 的 dtype 与 x 一致（tiling 已校验），FP32/INT64 中转标量往返无损
    if Dtype == _DTYPE_FP32:  # noqa: F821
        lanes = _LANES_32B
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        value = vf.full(v, lane, dtype=pl.DT_FP32)
    elif Dtype == _DTYPE_FP16:  # noqa: F821
        lanes = _LANES_16B
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        value = vf.full(v, lane, dtype=pl.DT_FP16)
    elif Dtype == _DTYPE_INT32:  # noqa: F821
        lanes = _LANES_32B
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
        value = vf.full(v_i, lane, dtype=pl.DT_INT32)
    else:
        # INT8 用 256 全宽直写：本路径不构造 update_mask 前缀掩码（value 广播
        # + 整向量 store），不受 VL128 上限约束
        lanes = _LANES_8B
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT8)
        value = vf.full(v, lane, dtype=pl.DT_INT8)
    for col in pl.range(0, cols, lanes):
        vf.store_align(data, value, lane, [0, col])


@pl.vector_function
def _fill_row_chunk(
    data,  # [1, tile_d] data tile（多行打包）
    s: pl.DT_INT64,  # 本行窗口起点（行内列坐标，调用方已 clamp）
    e: pl.DT_INT64,  # 本行窗口终点（开区间，已 clamp）
    v: pl.DT_FP32,
    v_i: pl.DT_INT64,
    row_len: pl.DT_INT64,  # 本行元素数
    row_off: pl.DT_INT64,  # 本行在 tile 内的起始元素偏移
    chunk: pl.DT_INT64,  # 本 chunk 的 tile 内起始偏移（chunk_lanes 整数倍）
):
    """多行打包路径的行内区间填充：chunk 按 tile 的 lane 网格对齐，行边界用掩码裁切。

    打包后一行的起始偏移 row_off = rr*cols 一般不是 lane 的整数倍。若以行起点为
    基准做 load_align/store_align，访存偏移不对齐（vlds/vsts 要求对齐，实测触发
    VEC_ERROR）；若改用整寄存器直写，末尾 lane 又会落到相邻行的数据区。故这里
    统一以 tile 的 chunk 网格（chunk_lanes 整数倍）为基准：
      - lane 0 对应的行内列号 loff = chunk - row_off（可能为负，即该 chunk 起始
        属于上一行）；
      - 本行落在该 chunk 内的列区间 [lo, hi) = [max(loff,0), min(loff+lanes, row_len))；
      - 窗口 [s, e) 与之求交得到 [ws, we)，再换算成 chunk 内的 lane 区间
        [sl, el) = [ws-loff, we-loff)，天然落在 [0, lanes] 内；
      - 掩码 = prefix(el) & ~prefix(sl)，只会改本行的 lane，相邻行的 lane 保持
        load 到的原值（按行递增顺序处理，每个 store 都不越界写别的行）。
    整行填充（fillMode!=0 命中 / base_idx 覆盖轮）即 s=0、e=row_len 的特例。
    """
    if Dtype == _DTYPE_FP32:  # noqa: F821
        lanes = _LANES_32B
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        vreg = vf.full(v, lane, dtype=pl.DT_FP32)
    elif Dtype == _DTYPE_FP16:  # noqa: F821
        lanes = _LANES_16B
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        vreg = vf.full(v, lane, dtype=pl.DT_FP16)
    elif Dtype == _DTYPE_INT32:  # noqa: F821
        lanes = _LANES_32B
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT32)
        vreg = vf.full(v_i, lane, dtype=pl.DT_INT32)
    else:
        # INT8 掩码安全粒度 128（update_mask VL 上限），勿改回 _LANES_8B=256
        lanes = _LANES_8B_MASK
        lane = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_INT8)
        vreg = vf.full(v, lane, dtype=pl.DT_INT8)
    loff = chunk - row_off
    lo = pl.max(loff, 0)
    hi = pl.min(loff + lanes, row_len)
    ws = pl.max(s, lo)
    we = pl.min(e, hi)
    # 窗口与本 chunk 不相交时 sl/el 钳到 [0, lanes] 后仍有 el <= sl，掩码
    # prefix(el) & ~prefix(sl) 恒为空，select 写回 load 到的原值（同值回写），
    # 故此处不设运行时分支：sl/el 钳制同时保证 update_mask 不超 VL 上限
    sl = pl.min(pl.max(ws - loff, 0), lanes)
    el = pl.min(pl.max(we - loff, 0), lanes)
    acc = vf.load_align(data, [0, chunk])
    if Dtype == _DTYPE_FP32:  # noqa: F821
        below_start = vf.update_mask(sl, dtype=pl.DT_FP32)
        below_end = vf.update_mask(el, dtype=pl.DT_FP32)
    elif Dtype == _DTYPE_FP16:  # noqa: F821
        below_start = vf.update_mask(sl, dtype=pl.DT_FP16)
        below_end = vf.update_mask(el, dtype=pl.DT_FP16)
    elif Dtype == _DTYPE_INT32:  # noqa: F821
        below_start = vf.update_mask(sl, dtype=pl.DT_INT32)
        below_end = vf.update_mask(el, dtype=pl.DT_INT32)
    else:
        below_start = vf.update_mask(sl, dtype=pl.DT_INT8)
        below_end = vf.update_mask(el, dtype=pl.DT_INT8)
    below_start = vf.not_(below_start, lane)
    window = vf.and_(below_end, below_start, lane)
    acc = vf.select(vreg, acc, window)
    vf.store_align(data, acc, lane, [0, chunk])


@pl.jit(auto_mutex=True, tiling_key=MaskedFillRangeTilingKey)
def masked_fill_range(
    x_ptr: pl.Ptr[pl.DT_UINT8],
    start_ptr: pl.Ptr[pl.DT_INT32],
    end_ptr: pl.Ptr[pl.DT_INT32],
    value_ptr: pl.Ptr[pl.DT_UINT8],
    y_ptr: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: MaskedFillRangeTiling,
):
    if Dtype == _DTYPE_FP32:  # noqa: F821
        dtype = pl.DT_FP32
        tile_d = _TILE_D_32B
        elem_bytes = _BYTES_32B
    elif Dtype == _DTYPE_FP16:  # noqa: F821
        dtype = pl.DT_FP16
        tile_d = _TILE_D_16B
        elem_bytes = _BYTES_16B
    elif Dtype == _DTYPE_INT32:  # noqa: F821
        dtype = pl.DT_INT32
        tile_d = _TILE_D_32B
        elem_bytes = _BYTES_32B
    else:
        dtype = pl.DT_INT8
        tile_d = _TILE_D_8B
        elem_bytes = _BYTES_8B
    if Dtype in (_DTYPE_FP32, _DTYPE_INT32):  # noqa: F821
        chunk_lanes = _LANES_32B
    elif Dtype == _DTYPE_FP16:  # noqa: F821
        chunk_lanes = _LANES_16B
    else:
        # INT8 步长 128（掩码安全粒度 _LANES_8B_MASK）：与 _fill_one_chunk 内部
        # 粒度及 tiling 侧 INT8 laneWidth 统一口径；保证 tileCols 切分与
        # update_mask 前缀掩码域（VL<=128）对齐同一向量网格
        chunk_lanes = _LANES_8B_MASK
    x = pl.make_tensor(x_ptr, [tiling.rows, tiling.cols], dtype=dtype)
    y = pl.make_tensor(y_ptr, [tiling.rows, tiling.cols], dtype=dtype)
    # 行视图的平坦别名（同一 GM 指针）：多行打包时 [row0*cols+blk, +m*cols) 就是
    # 连续 m 行的数据，可一次连续 load/store。仅在 colBlocks==1 时使用——此时
    # 行区间无间隙，打包与逐行访存等价
    x_flat = pl.make_tensor(x_ptr, [1, tiling.rows * tiling.cols], dtype=dtype)
    y_flat = pl.make_tensor(y_ptr, [1, tiling.rows * tiling.cols], dtype=dtype)
    starts_t = pl.make_tensor(
        start_ptr, [tiling.rounds * tiling.winStride], dtype=pl.DT_INT32
    )
    ends_t = pl.make_tensor(
        end_ptr, [tiling.rounds * tiling.winStride], dtype=pl.DT_INT32
    )
    values_t = pl.make_tensor(value_ptr, [tiling.rounds], dtype=dtype)
    data_type = pl.TileType(
        shape=[1, tile_d], dtype=dtype, target_memory=pl.MemorySpace.Vec
    )
    meta_type = pl.TileType(
        shape=[1, _TILE_R], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
    )
    # UB(Vec) 布局（32B 对齐）：data 双缓冲按 dtype 统一约 128KB（tile_d × 深度 2
    # × elem_bytes），Win=1 再叠加 start/end/value 三个常驻元数据 tile
    # （3 × _TILE_R × 4B = 1.5KB），总计约 130KB，约 51% of _UB_BYTES=253952B
    data_bytes = _DATA_GROUP_DEPTH * tile_d * elem_bytes
    meta_stride = _TILE_R * _META_ELEM_BYTES
    data_group = pl.make_tile_group(
        type=data_type, addrs=0x0, mutex_ids="auto", depth=_DATA_GROUP_DEPTH
    )
    start_group = pl.make_tile_group(
        type=meta_type, addrs=data_bytes, mutex_ids="auto", depth=_META_GROUP_DEPTH
    )
    end_group = pl.make_tile_group(
        type=meta_type,
        addrs=data_bytes + meta_stride,
        mutex_ids="auto",
        depth=_META_GROUP_DEPTH,
    )
    val_group = pl.make_tile_group(
        type=pl.TileType(
            shape=[1, _TILE_R], dtype=dtype, target_memory=pl.MemorySpace.Vec
        ),
        addrs=data_bytes + 2 * meta_stride,
        mutex_ids="auto",
        depth=_META_GROUP_DEPTH,
    )
    with pl.section_vector():
        if Win:  # noqa: F821
            # 常驻窗口元数据（全 dtype、全 fillMode 通用）：gather/标量索引域
            # i*winStride+b（b<batches），最大索引 (rounds-1)*winStride+batches-1，
            # 拷贝长度以其为上界——tiling 的 Win=1 门限
            # (rounds-1)*winStride+batches<=_TILE_R(128) 保证 getval 不越界。
            # 每 block 拷贝一次（≤512B），把逐任务/逐轮的 GM 标量读摊销为 UB
            # 标量读：小列多行（3D axis1/axis2，行数上万）时这是主要热点的来源
            start_tile = start_group.current()
            end_tile = end_group.current()
            val_tile = val_group.current()
            meta_len = (tiling.rounds - 1) * tiling.winStride + tiling.batches
            pl.set_validshape(start_tile, [1, meta_len])
            pl.load(start_tile, starts_t, [0])
            pl.set_validshape(end_tile, [1, meta_len])
            pl.load(end_tile, ends_t, [0])
            pl.set_validshape(val_tile, [1, tiling.rounds])
            pl.load(val_tile, values_t, [0])
        col_blocks = (tiling.cols + tiling.tileCols - 1) // tiling.tileCols
        # 行打包因子 row_pack：小列多行场景（cols 远小于 tile 容量、行数上万）每行
        # 只有几十~几百个元素，按行分发会让每个任务只搬 32B~2KB，GM 事务效率极低
        # （实测 cols=50 int32 仅 85GB/s）。colBlocks==1 时行视图在 GM 上连续，
        # 可把连续 row_pack 行打包进同一个 data tile 一次连续搬运；行内窗口/整片
        # 填充仍逐行进行（每行 b、k 不同），UB 计算量不变，但 GM 事务与任务调度
        # 开销被摊薄 row_pack 倍。row_pack 上限 = tile 能容纳的整行数，同时保证
        # 每 block 至少 2 个任务（并行度下限）。
        row_pack = 1
        if tiling.cols > 0 and tiling.rows > 0:
            row_pack = pl.min(
                tile_d // tiling.cols,
                pl.max(tiling.rows // (pl.get_block_num() * _MIN_TASKS_PER_BLOCK), 1),
            )
        if col_blocks > 1:
            # 多列块时行区间不连续（行间有 cols-chunk_cols 的间隙），不能打包
            row_pack = 1
        if row_pack < _MIN_TASKS_PER_BLOCK:
            row_pack = 1
        single_tasks = tiling.rows * col_blocks
        packed_tasks = 0
        if row_pack > 1:
            # 打包路径与逐行路径互斥：各自按 task 语义取下标，未选中的那条循环
            # 任务数置 0（零迭代）
            single_tasks = 0
            packed_tasks = ((tiling.rows + row_pack - 1) // row_pack) * col_blocks
        for task in pl.range(pl.get_block_idx(), packed_tasks, pl.get_block_num()):
            row0 = (task // col_blocks) * row_pack
            col_block = task - (task // col_blocks) * col_blocks
            blk = col_block * tiling.tileCols
            chunk_cols = pl.min(tiling.tileCols, tiling.cols - blk)
            m = pl.min(row_pack, tiling.rows - row0)
            block_elems = m * chunk_cols
            data_tile = data_group.next()
            pl.set_validshape(data_tile, [1, block_elems])
            # 一次连续搬运 m 行（colBlocks==1 保证行区间连续）
            pl.load(data_tile, x_flat, [0, row0 * tiling.cols + blk])
            for rr in pl.range(0, m, 1):
                row = row0 + rr
                row_off = rr * chunk_cols
                b = row // tiling.repeat
                covered = 0
                if b < tiling.batches:
                    covered = 1
                k = b
                if tiling.fillMode == 2:
                    k = row - b * tiling.repeat
                # 整行/整片模式（fillMode!=0）：行级先 resolve 最后命中轮
                fill_whole = 0
                fill_idx = 0
                if covered and tiling.fillMode != 0:
                    for i in pl.range(0, tiling.rounds, 1):
                        if Win:  # noqa: F821
                            s = pl.getval(start_tile, i * tiling.winStride + b)
                            e = pl.getval(end_tile, i * tiling.winStride + b)
                        else:
                            s = pl.getval(starts_t, i * tiling.winStride + b)
                            e = pl.getval(ends_t, i * tiling.winStride + b)
                        if k >= s and k < e:
                            fill_whole = 1
                            fill_idx = i
                if fill_whole:
                    if Win:  # noqa: F821
                        fv = pl.getval(val_tile, fill_idx)
                        fvi = pl.getval(val_tile, fill_idx)
                    else:
                        fv = pl.getval(values_t, fill_idx)
                        fvi = pl.getval(values_t, fill_idx)
                    fv = pl.astype(fv, pl.DT_FP32)
                    fvi = pl.astype(fvi, pl.DT_INT64)
                    # 整行填充：按 tile 的 lane 网格逐 chunk 裁切（行起点通常未
                    # 对齐，见 _fill_row_chunk 的对齐口径）
                    g0 = (row_off // chunk_lanes) * chunk_lanes
                    g1 = ((row_off + chunk_cols - 1) // chunk_lanes + 1) * chunk_lanes
                    for g in pl.range(g0, g1, chunk_lanes):
                        _fill_row_chunk(
                            data_tile,
                            0,
                            chunk_cols,
                            fv,
                            fvi,
                            chunk_cols,
                            row_off,
                            g,
                        )
                elif covered and tiling.fillMode == 0:
                    # 窗口路径（打包仅在 colBlocks==1，blk 恒为 0；保留 blk 形式
                    # 以复用同一套 clamp / 向量网格对齐口径）。"最后一轮整块覆盖"
                    # 快路径语义与逐行路径一致：base_idx 之前的轮次被其整体覆盖，
                    # 只需叠加其后的轮次
                    base_idx = -1
                    for i in pl.range(0, tiling.rounds, 1):
                        if Win:  # noqa: F821
                            bs = pl.getval(start_tile, i * tiling.winStride + b)
                            be = pl.getval(end_tile, i * tiling.winStride + b)
                        else:
                            bs = pl.getval(starts_t, i * tiling.winStride + b)
                            be = pl.getval(ends_t, i * tiling.winStride + b)
                        if bs < 0:
                            bs = 0
                        if be > tiling.cols:
                            be = tiling.cols
                        if bs <= blk and be >= blk + chunk_cols:
                            base_idx = i
                    start_round = 0
                    if base_idx >= 0:
                        if Win:  # noqa: F821
                            bv = pl.getval(val_tile, base_idx)
                            bvi = pl.getval(val_tile, base_idx)
                        else:
                            bv = pl.getval(values_t, base_idx)
                            bvi = pl.getval(values_t, base_idx)
                        bv = pl.astype(bv, pl.DT_FP32)
                        bvi = pl.astype(bvi, pl.DT_INT64)
                        # 覆盖轮整行填充（同 fill_whole 的对齐口径）
                        g0 = (row_off // chunk_lanes) * chunk_lanes
                        g1 = (
                            (row_off + chunk_cols - 1) // chunk_lanes + 1
                        ) * chunk_lanes
                        for g in pl.range(g0, g1, chunk_lanes):
                            _fill_row_chunk(
                                data_tile,
                                0,
                                chunk_cols,
                                bv,
                                bvi,
                                chunk_cols,
                                row_off,
                                g,
                            )
                        start_round = base_idx + 1
                    for i in pl.range(start_round, tiling.rounds, 1):
                        if Win:  # noqa: F821
                            s = pl.getval(start_tile, i * tiling.winStride + b)
                            e = pl.getval(end_tile, i * tiling.winStride + b)
                        else:
                            s = pl.getval(starts_t, i * tiling.winStride + b)
                            e = pl.getval(ends_t, i * tiling.winStride + b)
                        if s < 0:
                            s = 0
                        if e > tiling.cols:
                            e = tiling.cols
                        if e > s:
                            # 窗口在 tile 内的区间 [row_off+s, row_off+e) 换算成
                            # chunk_lanes 对齐的 chunk 区间逐块填充：本行起点
                            # row_off 未对齐，故不对行起点做基准，改由 _fill_row_chunk
                            # 用掩码把写入裁切到本行（打包时 colBlocks==1，blk 恒 0）
                            if Win:  # noqa: F821
                                v = pl.getval(val_tile, i)
                                v_i = pl.getval(val_tile, i)
                            else:
                                v = pl.getval(values_t, i)
                                v_i = pl.getval(values_t, i)
                            v = pl.astype(v, pl.DT_FP32)
                            v_i = pl.astype(v_i, pl.DT_INT64)
                            g0 = ((row_off + s) // chunk_lanes) * chunk_lanes
                            g1 = (((row_off + e - 1) // chunk_lanes) + 1) * chunk_lanes
                            for g in pl.range(g0, g1, chunk_lanes):
                                _fill_row_chunk(
                                    data_tile,
                                    s,
                                    e,
                                    v,
                                    v_i,
                                    chunk_cols,
                                    row_off,
                                    g,
                                )
                # 未命中的整行/未覆盖行保持 x 原值（整块已 load，无需逐行回填）
            pl.set_validshape(data_tile, [1, block_elems])
            pl.store(y_flat, data_tile, [0, row0 * tiling.cols + blk])
        # 逐行路径：一个任务负责一行的一个列块，使 1D 长向量也能跨 block 并行；
        # 行内窗口轮次仍按原顺序执行，保持重叠窗口的覆盖语义。
        for task in pl.range(pl.get_block_idx(), single_tasks, pl.get_block_num()):
            row = task // col_blocks
            col_block = task - row * col_blocks
            b = row // tiling.repeat
            covered = 0
            if b < tiling.batches:
                covered = 1
            k = b
            if tiling.fillMode == 2:
                k = row - b * tiling.repeat
            # 整行/整片模式（fillMode!=0）：行级先 resolve 最后命中轮（后轮覆盖
            # 前轮），仅读一次最终 value；命中后各列块跳过 x 的 GM load 直写
            # value。b/k 不随列块变化，行级一次判定对所有列块等价
            fill_whole = 0
            fill_idx = 0
            if covered and tiling.fillMode != 0:
                for i in pl.range(0, tiling.rounds, 1):
                    # Win=1 从 UB 常驻元数据读（每 block 只拷一次表，避免逐任务
                    # GM 标量读，小列多行 3D axis1/axis2 场景的主要热点）；
                    # Win=0 直读 GM。两条路径的判定语义完全一致
                    if Win:  # noqa: F821
                        s = pl.getval(start_tile, i * tiling.winStride + b)
                        e = pl.getval(end_tile, i * tiling.winStride + b)
                    else:
                        s = pl.getval(starts_t, i * tiling.winStride + b)
                        e = pl.getval(ends_t, i * tiling.winStride + b)
                    if k >= s and k < e:
                        fill_whole = 1
                        fill_idx = i
            fill_v = 0.0
            fill_v_i = 0
            if fill_whole:
                if Win:  # noqa: F821
                    fill_v = pl.getval(val_tile, fill_idx)
                    fill_v_i = pl.getval(val_tile, fill_idx)
                else:
                    fill_v = pl.getval(values_t, fill_idx)
                    fill_v_i = pl.getval(values_t, fill_idx)
                fill_v = pl.astype(fill_v, pl.DT_FP32)
                fill_v_i = pl.astype(fill_v_i, pl.DT_INT64)
            for blk in pl.range(
                col_block * tiling.tileCols,
                (col_block + 1) * tiling.tileCols,
                tiling.tileCols,
            ):
                chunk_cols = pl.min(tiling.tileCols, tiling.cols - blk)
                data_tile = data_group.next()
                pl.set_validshape(data_tile, [1, chunk_cols])
                if fill_whole:
                    _fill_whole_tile(data_tile, fill_v, fill_v_i, chunk_cols)
                else:
                    # 窗口模式的"最后一轮整块覆盖"快路径（fillMode==0）：
                    # 先标量扫描出对 [blk, blk+chunk_cols) 整块全覆盖的最后一轮
                    # base_idx。正确性：后轮覆盖前轮，base_idx 之前的所有轮次在
                    # 本列块内都被 base_idx 整体覆盖，故可直接用 value[base_idx]
                    # 整块填充并跳过 x 的 GM load（省一次 GM 读 + 多轮整片掩码）；
                    # 只需在其后按原顺序叠加 base_idx+1..rounds-1 的掩码轮，结果
                    # 与原逐轮覆写逐位等价；宽窗口多轮输入下把 O(rounds) 次整片
                    # 重绘降为 O(尾部轮次)
                    base_idx = -1
                    if covered and tiling.fillMode == 0:
                        for i in pl.range(0, tiling.rounds, 1):
                            if Win:  # noqa: F821
                                bs = pl.getval(start_tile, i * tiling.winStride + b)
                                be = pl.getval(end_tile, i * tiling.winStride + b)
                            else:
                                bs = pl.getval(starts_t, i * tiling.winStride + b)
                                be = pl.getval(ends_t, i * tiling.winStride + b)
                            # clamp 口径与下方逐轮填充完全一致（不 break，取最后一轮）
                            if bs < 0:
                                bs = 0
                            if be > tiling.cols:
                                be = tiling.cols
                            if bs <= blk and be >= blk + chunk_cols:
                                base_idx = i
                    start_round = 0
                    if base_idx >= 0:
                        if Win:  # noqa: F821
                            base_v = pl.getval(val_tile, base_idx)
                            base_v_i = pl.getval(val_tile, base_idx)
                        else:
                            base_v = pl.getval(values_t, base_idx)
                            base_v_i = pl.getval(values_t, base_idx)
                        base_v = pl.astype(base_v, pl.DT_FP32)
                        base_v_i = pl.astype(base_v_i, pl.DT_INT64)
                        _fill_whole_tile(data_tile, base_v, base_v_i, chunk_cols)
                        # 尾部轮次必须继续按原顺序叠加（后轮覆盖前轮）
                        start_round = base_idx + 1
                    else:
                        pl.load(data_tile, x, [row, blk])
                    if covered and tiling.fillMode == 0:
                        # 窗口填充：标量 getval 取窗口边界（Win=1 读 UB 常驻
                        # 元数据，Win=0 直读 GM），仅对与窗口相交的向量做前缀
                        # 掩码填充，避免全 tile 扫描；value 的读取/cast 只在该轮
                        # 触达本 data tile 时发生。start_round>0 时 tile 已由整块
                        # 覆盖轮预填，后续掩码在其上顺序叠加
                        for i in pl.range(start_round, tiling.rounds, 1):
                            if Win:  # noqa: F821
                                s = pl.getval(start_tile, i * tiling.winStride + b)
                                e = pl.getval(end_tile, i * tiling.winStride + b)
                            else:
                                s = pl.getval(starts_t, i * tiling.winStride + b)
                                e = pl.getval(ends_t, i * tiling.winStride + b)
                            if s < 0:
                                s = 0
                            if e > tiling.cols:
                                e = tiling.cols
                            if e > s:
                                tile_start = pl.max(s, blk)
                                tile_end = pl.min(e, blk + chunk_cols)
                                if tile_end > tile_start:
                                    first_col = (
                                        (tile_start - blk) // chunk_lanes
                                    ) * chunk_lanes
                                    end_local = tile_end - blk
                                    last_col = pl.min(
                                        ((end_local + chunk_lanes - 1) // chunk_lanes)
                                        * chunk_lanes,
                                        chunk_cols,
                                    )
                                else:
                                    first_col = 0
                                    last_col = 0
                                if last_col > first_col:
                                    # value 只在该轮真正触达本 data tile 时读取
                                    # （Win=1 读 UB 常驻元数据，Win=0 直读 GM）
                                    if Win:  # noqa: F821
                                        v = pl.getval(val_tile, i)
                                        v_i = pl.getval(val_tile, i)
                                    else:
                                        v = pl.getval(values_t, i)
                                        v_i = pl.getval(values_t, i)
                                    v = pl.astype(v, pl.DT_FP32)
                                    v_i = pl.astype(v_i, pl.DT_INT64)
                                    # 全 dtype 统一走主循环 + _fill_one_chunk
                                    # （单向量函数）。勿改回 vector_function
                                    # 内部 pl.range 循环的 _fill_round_chunks：
                                    # 该形态在 INT8 上实测窗口段整段漏填，与
                                    # 设备/窗口位置无关
                                    for col in pl.range(
                                        first_col, last_col, chunk_lanes
                                    ):
                                        sub = pl.min(chunk_lanes, chunk_cols - col)
                                        _fill_one_chunk(
                                            data_tile,
                                            s,
                                            e,
                                            v,
                                            v_i,
                                            sub,
                                            col,
                                            blk + col,
                                        )
                    # fillMode!=0 且未命中任何轮：保持 x 原值直通 store
                pl.set_validshape(data_tile, [1, chunk_cols])
                pl.store(y, data_tile, [row, blk])
