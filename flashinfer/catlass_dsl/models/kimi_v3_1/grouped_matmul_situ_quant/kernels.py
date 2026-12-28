# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Source: xuanyuandy/flashinfer-ascend PR 48, commit 967a8fd (Kimi W13).

import catlass.tla as tla


@tla.jit
def _load_scales(src, dst, tile, offset, columns: tla.Constexpr[int]):
    # One tile holds the matching gate and up columns.
    for proj in tla.range_constexpr(2):
        row = tile // 24 * 6144 + tile % 24 * 128 + offset + proj * 3072
        scales = tla.make_tensor(
            src.ptr + row * 112,
            tla.make_layout(
                tla.make_shape((2, 56), (1, columns)),
                tla.make_stride((1, 2), (112, 112)),
                origin_shape=tla.make_shape(112, columns),
                layoutTag=tla.arch.ColMajorMxScaleB,
            ),
        )
        tla.copy(tla.tile_view(dst, tla.make_shape(112, columns), tla.make_coord(0, proj)), scales)


@tla.jit
def _load_weight(src, dst, tile, pair, c0: tla.Constexpr[int], offset_n, columns: tla.Constexpr[int]):
    # ND is [E,N,K/2]. NZ is [E,K/(2*C0),N,C0], in bytes.
    width = 16 if tla.const_expr(c0 == 16) else 32
    row = tile % 24 * 128 + offset_n
    base = tile // 24 * 6144 * 1792
    if tla.const_expr(c0 == 0):
        for stripe in tla.range(8):
            offset = base + (row + stripe % 2 * 3072) * 1792 + pair * 128 + stripe // 2 * 32
            gm = tla.make_tensor(
                src.ptr + offset,
                tla.make_layout(tla.make_shape(columns, 32), tla.make_stride(1792, 1), layoutTag=tla.arch.RowMajor),
            )
            ub = tla.make_tensor(
                dst + stripe * columns * 32,
                tla.make_layout(tla.make_shape(columns, 32), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor),
            )
            tla.copy(ub, gm)
    else:
        # Alternating gate/up rows and successive C0 stripes are equidistant in NZ.
        offset = base + pair * 128 * 6144 + row * width
        shape = tla.make_shape(256 // width, columns * width)
        gm = tla.make_tensor(
            src.ptr + offset, tla.make_layout(shape, tla.make_stride(3072 * width, 1), layoutTag=tla.arch.RowMajor)
        )
        ub = tla.make_tensor(
            dst, tla.make_layout(shape, tla.make_stride(columns * width, 1), layoutTag=tla.arch.RowMajor)
        )
        tla.copy(ub, gm, cache_policy=tla.params.CachePolicy.DISABLE)


@tla.jit
def _quantize_rows(
    ub_act_half, ub_gate_half, ub_y_f8, ub_sy_half, active, chunks: tla.Constexpr[int], compact: tla.Constexpr[bool]
):
    beta = 4.0
    linear_beta = 25.0
    out_dtype = tla.Float8E4M3FN
    with tla.vec.func(mode="simd"):
        m_src = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        high_mask = tla.cmp(tla.arange(0, dtype=tla.Int32), 32, "ge")
        m_lo = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
        v7F80 = tla.full(0x7F800000, tla.Int32)
        v_zero = tla.full(0, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo)
        cast_f8 = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.SAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        )
        for r in tla.range(active):
            scale_word = v_zero
            for chunk in tla.range_constexpr(chunks):
                col = chunk * 64
                a_reg = tla.get_tile(ub_act_half, tla.make_coord(r, col), tla.make_shape(1, 64)).load(
                    tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                )
                g_reg = tla.get_tile(ub_gate_half, tla.make_coord(r, col), tla.make_shape(1, 64)).load(
                    tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                )
                widen = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                gate = tla.mul(a_reg.to(tla.Float32, widen), 64.0, mask=m_src)
                up = g_reg.to(tla.Float32, widen)
                one = tla.full(1.0, tla.Float32)
                abs_gate = tla.abs(gate)
                gate_exp = tla.arch.sub_exp(tla.full(0.0, tla.Float32), tla.mul(abs_gate, 2.0 / beta))
                sig_exp = tla.arch.sub_exp(tla.full(0.0, tla.Float32), abs_gate)
                gate_num = tla.sub(one, gate_exp)
                # For larger tiles, select the multiplier independently of the numerator.
                if tla.const_expr(compact):
                    gate_num = tla.mul(gate_num, tla.where(tla.cmp(gate, 0.0, "ge"), one, tla.neg(sig_exp)))
                else:
                    gate_num = tla.where(tla.cmp(gate, 0.0, "ge"), gate_num, tla.neg(tla.mul(gate_num, sig_exp)))
                gate_den = tla.mul(tla.add(gate_exp, 1.0), tla.add(sig_exp, 1.0))
                up_exp = tla.exp(tla.mul(tla.abs(up), -128.0 / linear_beta))
                up_num = tla.sub(one, up_exp)
                up_num = tla.where(tla.cmp(up, 0.0, "ge"), up_num, tla.neg(up_num))
                numerator = tla.mul(tla.mul(gate_num, up_num), beta * linear_beta)
                denominator = tla.mul(gate_den, tla.add(up_exp, 1.0))
                s_val = tla.div(numerator, denominator)
                s_bf = s_val.to(
                    tla.BFloat16,
                    tla.params.CastParams(
                        reg_slot=tla.params.RegSlot.ZERO,
                        sat_mode=tla.params.SatMode.NOSAT,
                        round_mode=tla.params.RoundMode.CAST_RINT,
                    ),
                ).to(tla.Float32, tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO))
                s_bf16 = s_bf.bitcast(tla.Int32)
                exp_bits = tla.shift_right(tla.bitwise_and(s_bf16, v7F80), 23)
                max_lo = exp_bits.reduce(tla.ReductionOp.MAX, mask=m_lo)
                max_hi = exp_bits.reduce(tla.ReductionOp.MAX, mask=high_mask)
                lo_exp = max_lo
                hi_exp = max_hi
                lo_byte = tla.max(tla.sub(lo_exp, 8), v_zero)
                hi_byte = tla.max(tla.sub(hi_exp, 8), v_zero)
                byte_lo = tla.add(lo_byte, tla.shift_left(tla.shift_right(tla.add(lo_exp, 1), 8), 3))
                byte_hi = tla.add(hi_byte, tla.shift_left(tla.shift_right(tla.add(hi_exp, 1), 8), 3))
                index = tla.where(m_lo, tla.full(lo_exp, tla.Int32), tla.full(hi_exp, tla.Int32))
                bounded = tla.max(index, tla.full(8, tla.Int32))
                inv_bits = tla.shift_left(tla.sub(tla.full(262, tla.Int32), bounded), 23)
                inv_bits = tla.where(tla.cmp(index, 0, "eq"), tla.full(0, tla.Int32), inv_bits)
                inv_bits = tla.where(tla.cmp(index, 255, "eq"), tla.full(0x7F810000, tla.Int32), inv_bits)
                inv = inv_bits.bitcast(tla.Float32)
                scaled = tla.mul(s_bf, inv, mask=m_src)
                y_chunk = tla.get_tile(ub_y_f8, tla.make_coord(r, col), tla.make_shape(1, 64))
                y_chunk.store(
                    scaled.to(out_dtype, cast_f8, mask=m_src),
                    tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32),
                )
                word16 = tla.bitwise_or(byte_lo, tla.shift_left(byte_hi, 8))
                scale_word = tla.bitwise_or(scale_word, tla.shift_left(word16, chunk * 16))
            sy_cell = tla.get_tile(ub_sy_half, tla.make_coord(r, 0), tla.make_shape(1, 1))
            sy_cell.store(scale_word)


@tla.jit
def _store_projection(src, destination, second, rows: tla.Constexpr[int], columns: tla.Constexpr[int]):
    # UB rows have room for both projections, including a shared pair of 64-column tiles.
    shape = tla.make_shape(rows, columns)
    dst = tla.make_tensor(destination, tla.make_layout(shape, tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor))
    tla.copy(
        dst,
        tla.get_tile(src, tla.make_coord(0, 0), shape),
        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0),
    )
    tla.copy(
        dst,
        tla.get_tile(src, tla.make_coord(second, 0), shape),
        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1),
    )


@tla.jit
def _accumulator_event(slot, events, release: tla.Constexpr[bool]):
    free0, free1, free2, free3 = events
    if tla.const_expr(release):
        if slot == 0:
            tla.set_flag(free0)
        elif slot == 1:
            tla.set_flag(free1)
        elif slot == 2:
            tla.set_flag(free2)
        else:
            tla.set_flag(free3)
    else:
        if slot == 0:
            tla.wait_flag(free0)
        elif slot == 1:
            tla.wait_flag(free1)
        elif slot == 2:
            tla.wait_flag(free2)
        else:
            tla.wait_flag(free3)


@tla.jit
def _weight_index(tile, chunks):
    # Two 160-row chunks cover the same 24 column tiles in alternating groups
    # of 12. Both projections, their scales and the output use this mapping.
    group = tile // 24 // chunks
    col = tile % 24
    if chunks == 1:
        col = (col % 8) * 3 + col // 8
    if chunks == 2:
        col = tile % 12 + (tile // 24 % 2) * 12
    return group * 24 + col


@tla.jit
def _project(
    gx: tla.Tensor,
    gs: tla.Tensor,
    gw: tla.Tensor,
    gsb: tla.Tensor,
    gm_y: tla.Tensor,
    gm_sy: tla.Tensor,
    route: tla.Tensor,
    cumulative: tla.Constexpr[bool],
    c0: tla.Constexpr[int],
    buffers,
    events,
    worker,
    workers,
    tile_rows: tla.Constexpr[int],
    resident_k_tiles: tla.Constexpr[int],
    cached_k_tiles: tla.Constexpr[int],
):
    la, lbs, aa, bb, cc, scratch, ready, free, result, result_free = buffers
    # UB starts with expanded weights, then BF16 projections, quantized rows and scales.
    # Compressed weights grow down from the end. All sizes below are in KiB.
    # Totals exclude two 1 KiB gaps in the three-slot ring, a 256-byte
    # expansion offset up to 80 rows and 256 bytes above the compressed ring.
    # Rows  expanded  projections  output+scale  compressed  total
    #   16       128           16           2.5          96  242.5
    #   32       128           16           2.5          96  242.5
    #   48       128           16           5.0          96  245
    #   80       128           48           7.5          64  247.5
    #  160        64           80          12.5          64  220.5
    # For 48 rows, pin the first eight K tiles in L0A. Once MTE1 has
    # consumed them, MTE2 can reuse their L1 slots for the final eight.
    pin = tile_rows == 48
    # Start Cube work on the leading panel while MTE2 fetches the tail.
    head_k = (
        6
        if tla.const_expr(pin)
        else (
            4
            if tla.const_expr(tile_rows == 80)
            else (2 if tla.const_expr(tile_rows == 16) else (6 if tla.const_expr(tile_rows == 32) else 2))
        )
    )
    la_slots = 28 - cached_k_tiles if tla.const_expr(pin) else resident_k_tiles
    act_size = tile_rows * 128 * (la_slots + (0 if tla.const_expr(resident_k_tiles == 28) else 4))
    scale_size = tile_rows * 112 * (2 if tla.const_expr(tile_rows <= 80) else 1)
    las = tla.recast_ptr(la + act_size, dtype=tla.Float8E8M0)
    # Stagger the four weight buffers across L1 banks.
    l1_pad = 8192 if tla.const_expr(tile_rows == 48) else (4096 if tla.const_expr(tile_rows == 16) else 4096)
    l1_off = 4096 if tla.const_expr(tile_rows == 48) else 0
    lb = la + act_size + scale_size + (0 if tla.const_expr(tile_rows == 16) else l1_off)
    l1_stride = 65536 + (16384 if tla.const_expr(tile_rows == 16) else l1_pad)
    slots = 3 if tla.const_expr(tile_rows <= 48) else 2
    copies = 1 if tla.const_expr(tile_rows == 48) else 2
    packed_stride = 32768 + (1024 if tla.const_expr(tile_rows <= 48) else 0)
    packed_gap = 256 if tla.const_expr(tile_rows <= 48) else 256
    pk = scratch + (248 * 1024 - 32768 - (slots - 1) * packed_stride - packed_gap)
    ex = scratch
    ex_stride = 0 if tla.const_expr(tile_rows > 96) else (65792 if tla.const_expr(tile_rows <= 48) else 65792)
    scratch = tla.recast_ptr(ex + 65536 + ex_stride, dtype=tla.BFloat16)
    # For 14 experts, assign blocks of 12 columns to alternating row chunks.
    # Below that threshold, a second chunk would reload the same weights.
    # Nonuniform groups larger than a chunk are still processed in waves.
    chunks = 1
    if tla.const_expr(tile_rows == 160):
        chunks = min(28 // route.origin_shape[0], 1 + (gx.origin_shape[0] - 1) // (160 * 3584 * route.origin_shape[0]))
    total_tiles = route.origin_shape[0] * chunks * 24
    vector_rows = ((tile_rows + 31) // 32) * 16
    y = tla.recast_ptr(scratch + copies * vector_rows * 256, dtype=tla.Int32)
    sy = y + vector_rows * 32
    # Adjacent integer boundaries cover every tile once, including uneven grids.
    tile_start = worker * total_tiles // workers
    tile_count = (worker + 1) * total_tiles // workers - tile_start
    side = worker % 2
    shared = tla.as_numeric(-1)
    stride = tla.as_numeric(1)
    head = tile_start
    # For an exact half-tile remainder, neighbors split their middle tile
    # into disjoint 64-column halves. Keep the original traversal order.
    if (total_tiles % workers) * 2 == workers:
        tile_count = total_tiles // workers + 1
        shared = tile_start + (tile_count - 1) * (1 - side)
        stride = 1 - 2 * side
        head = tile_start + (tile_count - 1) * side
        first_pairs = 2 if tla.const_expr(tile_rows <= 32) else (1 if tla.const_expr(tile_rows <= 48) else 0)
        if worker // 2 % 2 < first_pairs:
            stride = 2 * side - 1
            head = shared
    # Schedule SiTU slices between unpack steps. Release each projection only after the final slice.
    epilogue_start = (
        11
        if tla.const_expr(tile_rows == 16)
        else (14 if tla.const_expr(tile_rows <= 32) else 12)
        if tla.const_expr(tile_rows <= 48)
        else (11 if tla.const_expr(tile_rows == 80) else 11)
    )
    slices = (
        ((2 if tla.const_expr(tile_rows == 16) else 1) if tla.const_expr(tile_rows <= 32) else 6)
        if tla.const_expr(tile_rows <= 48)
        else (6 if tla.const_expr(tile_rows == 80) else 7)
    )
    # Full and half tiles use the same buffer slots and ready/free events.
    dt = tla.Float8E4M3FN
    st = tla.Float8E8M0
    (
        tail_ready,
        input_ready,
        input_free,
        cached_ready,
        tail2_ready,
        staged,
        slot0,
        slot1,
        gate0,
        gate1,
        computed,
        cfree0,
        cfree1,
        cfree2,
        cfree3,
        computed1,
        stage1,
        ardy0,
        ardy1,
        afree0,
        afree1,
        scale_ready,
        scale_empty0,
        scale_empty1,
        loaded0,
        loaded1,
        loaded2,
        empty0,
        empty1,
        empty2,
        mapped,
        empty_out0,
        empty_out1,
        wr,
        done,
    ) = events
    accumulator_events = (cfree0, cfree1, cfree2, cfree3)
    with tla.cube():
        ar = tla.make_layout_with_tag((tile_rows, 128), dt, tla.arch.zN)
        br = tla.make_layout_with_tag((128, 256), dt, tla.arch.nZ)
        brh = tla.make_layout_with_tag((128, 128), dt, tla.arch.nZ)
        sbh = tla.make_layout_with_tag((112, 128), st, tla.arch.nNMxScale)
        scale_b = tla.make_layout_with_tag((112, 256), st, tla.arch.nNMxScale)
        if head == shared:
            _load_scales(gsb, tla.make_tensor(lbs, sbh), _weight_index(head, chunks), side * 64, 64)
        else:
            _load_scales(gsb, tla.make_tensor(lbs, scale_b), _weight_index(head, chunks), 0, 128)
        tla.set_flag(scale_ready)
        first_group = tile_start // 24 // chunks
        last_group = (tile_start + tile_count - 1) // 24 // chunks
        first_row = 0
        if tla.const_expr(cumulative):
            if first_group > 0:
                first_row = route[first_group - 1].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32) - first_row
            count1 = route[last_group].to(tla.Int32) - (first_row + count0)
        else:
            for group in tla.range(first_group):
                first_row = first_row + route[group].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32)
            count1 = route[last_group].to(tla.Int32)

        maximum = count0
        if last_group != first_group and count1 > maximum:
            maximum = count1
        if chunks == 2:
            maximum = (maximum + 319) // 320 * 160
        if maximum == 0:
            tla.wait_flag(scale_ready)
        for wave in tla.range((maximum + tile_rows - 1) // tile_rows):
            tla.set_flag(afree0)
            tla.set_flag(afree1)
            tla.set_flag(slot0)
            tla.set_flag(slot1)
            if tla.const_expr(tile_rows == 80):
                tla.set_flag(gate0)
                tla.set_flag(gate1)
            tla.set_flag(input_free)
            tla.set_flag(cfree0)
            tla.set_flag(cfree1)
            if tla.const_expr(tile_rows >= 32):
                tla.set_flag(cfree2)
                if tla.const_expr(tile_rows <= 80):
                    tla.set_flag(cfree3)
            prefetched = wave == 0
            if wave > 0:
                tla.set_flag(scale_empty0)
            tla.set_flag(scale_empty1)
            prev = -1
            for turn in tla.range(tile_count):
                c = tla.make_tensor(
                    cc + (turn % 2) * (0 if tla.const_expr(tile_rows > 128) else tile_rows) * 256,
                    tla.make_layout_with_tag((tile_rows, 256), tla.Float32, tla.arch.L0Clayout),
                )
                ch = tla.make_tensor(
                    cc + (turn % 2) * (0 if tla.const_expr(tile_rows > 128) else tile_rows) * 256,
                    tla.make_layout_with_tag((tile_rows, 128), tla.Float32, tla.arch.L0Clayout),
                )
                tile = head + stride * turn
                base_row = first_row
                active = count0
                if tile // 24 // chunks != first_group:
                    base_row = first_row + count0
                    active = count1
                if chunks == 2:
                    base_row = base_row + (wave * 2 + tile // 12 % 2) * 160
                    active = active - (wave * 2 + tile // 12 % 2) * 160
                else:
                    base_row = base_row + wave * tile_rows
                    active = active - wave * tile_rows
                active = min(active, tile_rows)
                compute_rows = tile_rows
                if tla.const_expr(tile_rows == 160):
                    compute_rows = max(80, (active + 15) // 16 * 16)
                if tla.const_expr(tile_rows >= 32):
                    # Gate and up retire independently. A 160 x 128 FP32 accumulator
                    # uses 80 KiB, so three fit in L0C. Narrower tiles use four.
                    c_slots = 4 if tla.const_expr(tile_rows <= 80) else 3
                    sid0 = (turn * 2) % c_slots
                    sid1 = (turn * 2 + 1) % c_slots
                    c128 = tla.make_layout_with_tag((compute_rows, 128), tla.Float32, tla.arch.L0Clayout)
                    ca = tla.make_tensor(cc + sid0 * tile_rows * 128, c128)
                    cb = tla.make_tensor(cc + sid1 * tile_rows * 128, c128)
                weight_tile = _weight_index(tile, chunks)
                if active <= 0:
                    active = 1
                    base_row = 0
                region = tile // (24 // chunks)
                scale_offset = 0
                if tla.const_expr(tile_rows <= 80):
                    scale_offset = (region % 2) * tile_rows * 112
                scale_panel = tla.make_tensor(
                    las + scale_offset, tla.make_layout_with_tag((tile_rows, 112), st, tla.arch.zZMxScale)
                )
                refresh = region != prev
                if refresh:
                    tla.wait_flag(input_free)
                    ga = tla.make_tensor(
                        gx.ptr + base_row * 3584,
                        tla.make_layout(
                            tla.make_shape(active, head_k * 128), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor
                        ),
                    )
                    gsa = tla.make_tensor(
                        gs.ptr + base_row * 112,
                        tla.make_layout(
                            tla.make_shape((1, active), (2, 56)),
                            tla.make_stride((112, 112), (1, 2)),
                            origin_shape=tla.make_shape(active, 112),
                            layoutTag=tla.arch.RowMajorMxScaleA,
                        ),
                    )
                    full_a = tla.make_tensor(la, tla.make_layout_with_tag((tile_rows, la_slots * 128), dt, tla.arch.zN))
                    tla.copy(tla.tile_view(full_a, tla.make_shape(active, head_k * 128), tla.make_coord(0, 0)), ga)
                    tla.copy(tla.tile_view(scale_panel, tla.make_shape(active, 112), tla.make_coord(0, 0)), gsa)
                    prev = region
                if prefetched:
                    tla.wait_flag(scale_ready)
                    if refresh:
                        tla.set_flag(input_ready)
                        tla.wait_flag(input_ready)
                else:
                    if turn % 2 == 0:
                        tla.wait_flag(scale_empty0)
                    else:
                        tla.wait_flag(scale_empty1)
                    if tile == shared:
                        _load_scales(gsb, tla.make_tensor(lbs + (turn % 2) * 28672, sbh), weight_tile, side * 64, 64)
                    else:
                        _load_scales(gsb, tla.make_tensor(lbs + (turn % 2) * 28672, scale_b), weight_tile, 0, 128)
                    tla.set_flag(input_ready)
                    tla.wait_flag(input_ready)
                if refresh:
                    tail_a = tla.make_tensor(la, tla.make_layout_with_tag((tile_rows, la_slots * 128), dt, tla.arch.zN))
                    gtail = tla.make_tensor(
                        gx.ptr + base_row * 3584 + head_k * 128,
                        tla.make_layout(
                            tla.make_shape(active, la_slots * 128 - head_k * 128),
                            tla.make_stride(3584, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    tla.copy(
                        tla.get_tile(
                            tail_a,
                            tla.make_coord(0, head_k * 128),
                            tla.make_shape(active, la_slots * 128 - head_k * 128),
                        ),
                        gtail,
                    )
                    tla.set_flag(tail_ready)
                if tla.const_expr(tile_rows < 32):
                    if turn % 2 == 0:
                        tla.wait_flag(cfree0)
                    else:
                        tla.wait_flag(cfree1)
                for batch_no in tla.range(7):
                    if batch_no == 2 and turn < tile_count - 1:
                        if turn % 2 == 0:
                            tla.wait_flag(scale_empty1)
                        else:
                            tla.wait_flag(scale_empty0)
                        if tile + stride == shared:
                            _load_scales(
                                gsb,
                                tla.make_tensor(lbs + ((turn + 1) % 2) * 28672, sbh),
                                _weight_index(tile + stride, chunks),
                                side * 64,
                                64,
                            )
                        else:
                            _load_scales(
                                gsb,
                                tla.make_tensor(lbs + ((turn + 1) % 2) * 28672, scale_b),
                                _weight_index(tile + stride, chunks),
                                0,
                                128,
                            )
                        tla.set_flag(scale_ready)
                    epoch = turn * 7 + batch_no
                    for j in tla.range_constexpr(4):
                        k = batch_no * 4 + j
                        if k == head_k and refresh:
                            tla.wait_flag(tail_ready)
                        if tla.const_expr(pin):
                            if refresh and k == cached_k_tiles:
                                tla.wait_flag(cached_ready)
                                rest = tla.make_tensor(
                                    gx.ptr + base_row * 3584 + la_slots * 128,
                                    tla.make_layout(
                                        tla.make_shape(active, cached_k_tiles * 128),
                                        tla.make_stride(3584, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                head_dst = tla.make_tensor(
                                    la, tla.make_layout_with_tag((tile_rows, cached_k_tiles * 128), dt, tla.arch.zN)
                                )
                                tla.copy(
                                    tla.tile_view(
                                        head_dst, tla.make_shape(active, cached_k_tiles * 128), tla.make_coord(0, 0)
                                    ),
                                    rest,
                                )
                                tla.set_flag(tail2_ready)
                            if refresh and k == la_slots:
                                tla.wait_flag(tail2_ready)
                        if j % 2 == 0 and k >= resident_k_tiles - 2 and k < 28 - 2:
                            ahead = k + 2
                            bank = (ahead // 2) % 2
                            if bank == 0:
                                tla.wait_flag(afree0)
                            else:
                                tla.wait_flag(afree1)
                            stream_src = tla.make_tensor(
                                gx.ptr + base_row * 3584 + ahead * 128,
                                tla.make_layout(
                                    tla.make_shape(active, 256), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            stream_dst = tla.make_tensor(
                                la + (resident_k_tiles + bank * 2) * tile_rows * 128,
                                tla.make_layout_with_tag((tile_rows, 256), dt, tla.arch.zN),
                            )
                            tla.copy(
                                tla.tile_view(stream_dst, tla.make_shape(active, 256), tla.make_coord(0, 0)), stream_src
                            )
                            if bank == 0:
                                tla.set_flag(ardy0)
                            else:
                                tla.set_flag(ardy1)
                        apos = k
                        if tla.const_expr(pin):
                            if k >= la_slots:
                                apos = k - la_slots
                        if k >= resident_k_tiles:
                            current_bank = (k // 2) % 2
                            apos = resident_k_tiles + current_bank * 2 + j % 2
                            if j % 2 == 0:
                                if current_bank == 0:
                                    tla.wait_flag(ardy0)
                                else:
                                    tla.wait_flag(ardy1)
                        if tla.const_expr(tile_rows == 80):
                            if j % 2 == 0:
                                tla.wait_flag(gate0)
                            else:
                                tla.wait_flag(gate1)
                            a_bank = cached_k_tiles + j
                        else:
                            if j % 2 == 0:
                                tla.wait_flag(slot0)
                            else:
                                tla.wait_flag(slot1)
                            a_bank = cached_k_tiles + j % 2
                        reuse = k < cached_k_tiles
                        if reuse:
                            a_bank = k
                        panel_a = tla.get_tile(
                            tla.make_tensor(la + apos * tile_rows * 128, ar),
                            tla.make_coord(0, 0),
                            tla.make_shape(compute_rows, 128),
                        )
                        a = tla.make_tensor_like(aa + a_bank * tile_rows * 128, panel_a, tla.arch.zN)
                        b_up = tla.make_tensor(bb + (j % 2) * 32768 + 16384, brh)
                        bh = tla.make_tensor(bb + (j % 2) * 128 * 256, brh)
                        b = tla.make_tensor(bb + (j % 2) * 128 * 256, br)
                        if refresh or not reuse:
                            tla.copy(
                                a,
                                panel_a,
                                scale=tla.tile_view(scale_panel, tla.make_shape(compute_rows, 4), tla.make_coord(0, k)),
                            )
                        if tla.const_expr(pin):
                            if refresh and k == cached_k_tiles - 1:
                                tla.set_flag(cached_ready)
                        if j == 0:
                            tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                        elif j == 2:
                            tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                        if tile == shared:
                            tla.copy(
                                bh,
                                tla.make_tensor(lb + ((epoch % 2) * 2 + j // 2) * l1_stride + j % 2 * 16384, brh),
                                scale=tla.tile_view(
                                    tla.make_tensor(lbs + (turn % 2) * 28672, sbh),
                                    tla.make_shape(4, 128),
                                    tla.make_coord(k, 0),
                                ),
                            )
                        else:
                            if tla.const_expr(tile_rows >= 32):
                                panel_b = tla.make_tensor(
                                    lb + ((epoch % 2) * 2 + j // 2) * l1_stride + (j % 2) * 32768, br
                                )
                                panel_s = tla.make_tensor(lbs + (turn % 2) * 28672, scale_b)
                                tla.copy(
                                    bh,
                                    tla.tile_view(panel_b, tla.make_shape(128, 128), tla.make_coord(0, 0)),
                                    scale=tla.tile_view(panel_s, tla.make_shape(4, 128), tla.make_coord(k, 0)),
                                )
                                tla.set_flag(stage1)
                                if tla.const_expr(tile_rows == 80):
                                    if j % 2 == 0:
                                        tla.wait_flag(slot0)
                                    else:
                                        tla.wait_flag(slot1)
                                tla.copy(
                                    b_up,
                                    tla.tile_view(panel_b, tla.make_shape(128, 128), tla.make_coord(0, 1)),
                                    scale=tla.tile_view(panel_s, tla.make_shape(4, 128), tla.make_coord(k, 1)),
                                )
                            else:
                                tla.copy(
                                    b,
                                    tla.make_tensor(lb + ((epoch % 2) * 2 + j // 2) * l1_stride + (j % 2) * 32768, br),
                                    scale=tla.tile_view(
                                        tla.make_tensor(lbs + (turn % 2) * 28672, scale_b),
                                        tla.make_shape(4, 256),
                                        tla.make_coord(k, 0),
                                    ),
                                )
                        if tla.const_expr(tile_rows == 80):
                            if tile == shared:
                                if j % 2 == 0:
                                    tla.wait_flag(slot0)
                                else:
                                    tla.wait_flag(slot1)
                        if k >= resident_k_tiles and j % 2 == 1:
                            if (k // 2) % 2 == 0:
                                tla.set_flag(afree0)
                            else:
                                tla.set_flag(afree1)
                        if batch_no == 6 and j == 3:
                            if turn % 2 == 0:
                                tla.set_flag(scale_empty0)
                            else:
                                tla.set_flag(scale_empty1)
                        release_k = 27
                        if tla.const_expr(tile_rows <= 80):
                            release_k = resident_k_tiles - 1
                        if k == release_k:
                            if turn == tile_count - 1 or region != (tile + stride) // (24 // chunks):
                                tla.set_flag(input_free)
                        if j == 1:
                            tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                        elif j == 3:
                            tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                        tla.set_flag(staged)
                        if tla.const_expr(tile_rows >= 32):
                            if tile == shared:
                                tla.wait_flag(staged)
                            else:
                                tla.wait_flag(stage1)
                            if k == 0:
                                _accumulator_event(sid0, accumulator_events, False)
                            tla.mmad_mx(ca, a, bh, init_c=(k == 0))
                            if tla.const_expr(tile_rows == 80):
                                if j % 2 == 0:
                                    tla.set_flag(gate0)
                                else:
                                    tla.set_flag(gate1)
                            if k == 27:
                                tla.set_flag(computed)
                            if tile != shared:
                                tla.wait_flag(staged)
                                if k == 0:
                                    _accumulator_event(sid1, accumulator_events, False)
                                tla.mmad_mx(cb, a, b_up, init_c=(k == 0))
                                if k == 27:
                                    tla.set_flag(computed1)
                        else:
                            tla.wait_flag(staged)
                            if tile == shared:
                                tla.mmad_mx(ch, a, bh, init_c=(k == 0))
                            else:
                                tla.mmad_mx(c, a, b, init_c=(k == 0))
                        if j % 2 == 0:
                            tla.set_flag(slot0)
                        else:
                            tla.set_flag(slot1)
                prefetched = turn < tile_count - 1
                projection = scratch + (turn % copies) * vector_rows * 256
                second = min((active + 1) // 2, compute_rows - vector_rows)
                if tla.const_expr(tile_rows >= 32):
                    if turn >= copies:
                        tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
                    tla.wait_flag(computed)
                    _store_projection(ca, projection, second, vector_rows, 128)
                    _accumulator_event(sid0, accumulator_events, True)
                    if tile != shared:
                        tla.wait_flag(computed1)
                        _store_projection(cb, projection + 128, second, vector_rows, 128)
                        _accumulator_event(sid1, accumulator_events, True)
                else:
                    tla.set_flag(computed)
                    tla.wait_flag(computed)
                    if turn >= copies:
                        tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
                    if tile == shared:
                        _store_projection(ch, projection, second, vector_rows, 128)
                    else:
                        _store_projection(c, projection, second, vector_rows, 256)
                    if turn % 2 == 0:
                        tla.set_flag(cfree0)
                    else:
                        tla.set_flag(cfree1)
                tla.cross_core_set_flag(result, tla.pipes.FIX)
            tla.wait_flag(cfree0)
            tla.wait_flag(cfree1)
            if tla.const_expr(tile_rows >= 32):
                tla.wait_flag(cfree2)
                if tla.const_expr(tile_rows <= 80):
                    tla.wait_flag(cfree3)
            tla.wait_flag(slot0)
            tla.wait_flag(slot1)
            if tla.const_expr(tile_rows == 80):
                tla.wait_flag(gate0)
                tla.wait_flag(gate1)
            tla.wait_flag(afree0)
            tla.wait_flag(afree1)
            tla.wait_flag(scale_empty0)
            tla.wait_flag(scale_empty1)
            tla.wait_flag(input_free)
            tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
            if tla.const_expr(copies == 2):
                tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
    with tla.vector():
        tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        out_dtype = tla.Float8E4M3FN
        pk_layout = tla.make_layout(tla.make_shape(32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        vector_layout = tla.make_layout(tla.make_shape(2 * 32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        transport = tla.make_layout_with_tag((4 * 128, 128), dt, tla.arch.zN)
        if head == shared:
            _load_weight(gw, pk, _weight_index(head, chunks), 1 - tla.arch.sub_block_idx(), c0, side * 64, 64)
        else:
            _load_weight(gw, pk, _weight_index(head, chunks), 1 - tla.arch.sub_block_idx(), c0, 0, 128)
        tla.set_flag(loaded0)
        if tla.const_expr(slots == 3):
            if head == shared:
                _load_weight(
                    gw, pk + packed_stride, _weight_index(head, chunks), 3 - tla.arch.sub_block_idx(), c0, side * 64, 64
                )
            else:
                _load_weight(
                    gw, pk + packed_stride, _weight_index(head, chunks), 3 - tla.arch.sub_block_idx(), c0, 0, 128
                )
            tla.set_flag(loaded1)
        first_group = tile_start // 24 // chunks
        last_group = (tile_start + tile_count - 1) // 24 // chunks
        first_row = 0
        if tla.const_expr(cumulative):
            if first_group > 0:
                first_row = route[first_group - 1].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32) - first_row
            count1 = route[last_group].to(tla.Int32) - (first_row + count0)
        else:
            for group in tla.range(first_group):
                first_row = first_row + route[group].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32)
            count1 = route[last_group].to(tla.Int32)

        maximum = count0
        if last_group != first_group and count1 > maximum:
            maximum = count1
        if chunks == 2:
            maximum = (maximum + 319) // 320 * 160
        if maximum == 0:
            tla.wait_flag(loaded0)
            if tla.const_expr(slots == 3):
                tla.wait_flag(loaded1)
        for wave in tla.range((maximum + tile_rows - 1) // tile_rows):
            if wave > 0:
                if head == shared:
                    _load_weight(gw, pk, _weight_index(head, chunks), 1 - tla.arch.sub_block_idx(), c0, side * 64, 64)
                else:
                    _load_weight(gw, pk, _weight_index(head, chunks), 1 - tla.arch.sub_block_idx(), c0, 0, 128)
                tla.set_flag(loaded0)
                if tla.const_expr(slots == 3):
                    if head == shared:
                        _load_weight(
                            gw,
                            pk + packed_stride,
                            _weight_index(head, chunks),
                            3 - tla.arch.sub_block_idx(),
                            c0,
                            side * 64,
                            64,
                        )
                    else:
                        _load_weight(
                            gw,
                            pk + packed_stride,
                            _weight_index(head, chunks),
                            3 - tla.arch.sub_block_idx(),
                            c0,
                            0,
                            128,
                        )
                    tla.set_flag(loaded1)
            if tla.const_expr(slots == 2):
                tla.set_flag(empty1)
            tla.set_flag(empty2)
            tla.set_flag(empty_out0)
            tla.set_flag(empty_out1)
            tla.set_flag(done)
            for step in tla.range(slots - 1, (tile_count - 1) * 7 + epilogue_start + 1):
                if step < tile_count * 7:
                    logical_tile = head + stride * (step // 7)
                    tile_write = _weight_index(logical_tile, chunks)
                    if step % slots == 0:
                        tla.wait_flag(empty0)
                    elif step % slots == 1:
                        tla.wait_flag(empty1)
                    else:
                        tla.wait_flag(empty2)
                    packed_ptr = pk + (step % slots) * packed_stride
                    pair = (step % 7) * 2 + 1 - tla.arch.sub_block_idx()
                    if logical_tile == shared:
                        _load_weight(gw, packed_ptr, tile_write, pair, c0, side * 64, 64)
                    else:
                        _load_weight(gw, packed_ptr, tile_write, pair, c0, 0, 128)
                    if step % slots == 0:
                        tla.set_flag(loaded0)
                    elif step % slots == 1:
                        tla.set_flag(loaded1)
                    else:
                        tla.set_flag(loaded2)
                if step < tile_count * 7 + slots - 1:
                    epoch = step - (slots - 1)
                    ofs = epoch % 2
                    if epoch % slots == 0:
                        tla.wait_flag(loaded0)
                    elif epoch % slots == 1:
                        tla.wait_flag(loaded1)
                    else:
                        tla.wait_flag(loaded2)
                    if ofs == 0:
                        tla.wait_flag(empty_out0)
                    else:
                        if tla.const_expr(tile_rows > 96):
                            tla.wait_flag(empty_out0)
                        else:
                            tla.wait_flag(empty_out1)
                    n_vectors = tla.as_numeric(128)
                    if head + stride * (epoch // 7) == shared:
                        n_vectors = 64
                    compressed = tla.make_tensor(pk + (epoch % slots) * packed_stride, pk_layout)
                    expanded = tla.make_tensor(ex + ofs * ex_stride, vector_layout)
                    with tla.vec.func(mode="simd"):
                        # Each 16 packed bytes form a 32-element K stripe. For
                        # 32-byte loads, group the first and second stripes separately.
                        # Permute 4-byte words, keeping adjacent E2M1 pairs together.
                        lane = tla.arange(0, dtype=tla.Int32)
                        idx = tla.bitwise_or(
                            tla.bitwise_and(lane, tla.full(3, tla.Int32)),
                            tla.bitwise_or(
                                tla.shift_left(tla.bitwise_and(lane, tla.full(28, tla.Int32)), 1),
                                tla.shift_right(tla.bitwise_and(lane, tla.full(32, tla.Int32)), 3),
                            ),
                        )
                        if tla.const_expr(tile_rows == 48 and c0 == 16):
                            # Issue adjacent loads together and decode E2M1 directly in byte lanes.
                            sign_lo = tla.full(8, tla.Int8)
                            sign_hi = tla.full(-128, tla.Int8)
                            mag_lo = tla.full(7, tla.Int8)
                            mag_hi = tla.full(112, tla.Int8)
                            for batch in tla.range(n_vectors // 2):
                                bits0 = tla.tile_view(
                                    compressed, tla.make_shape(256), tla.make_coord(batch * 2 + 0)
                                ).load()
                                bits1 = tla.tile_view(
                                    compressed, tla.make_shape(256), tla.make_coord(batch * 2 + 1)
                                ).load()
                                low0 = tla.bitwise_or(
                                    tla.shift_left(tla.bitwise_and(bits0, sign_lo), 4),
                                    tla.shift_left(tla.bitwise_and(bits0, mag_lo), 2),
                                )
                                high0 = tla.bitwise_or(
                                    tla.bitwise_and(bits0, sign_hi), tla.shift_right(tla.bitwise_and(bits0, mag_hi), 2)
                                )
                                low1 = tla.bitwise_or(
                                    tla.shift_left(tla.bitwise_and(bits1, sign_lo), 4),
                                    tla.shift_left(tla.bitwise_and(bits1, mag_lo), 2),
                                )
                                high1 = tla.bitwise_or(
                                    tla.bitwise_and(bits1, sign_hi), tla.shift_right(tla.bitwise_and(bits1, mag_hi), 2)
                                )
                                tla.tile_view(expanded, tla.make_shape(512), tla.make_coord(batch * 2 + 0)).store(
                                    (low0, high0),
                                    tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B8),
                                )
                                tla.tile_view(expanded, tla.make_shape(512), tla.make_coord(batch * 2 + 1)).store(
                                    (low1, high1),
                                    tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B8),
                                )
                        else:
                            for unit in tla.range(n_vectors):
                                sv = tla.tile_view(compressed, tla.make_shape(256), tla.make_coord(unit)).load()
                                if tla.const_expr(c0 != 16):
                                    sv = tla.gather(sv.bitcast(tla.Int32), idx).bitcast(tla.Int8)
                                # Encode E2M1 / 64 exactly as E4M3. The epilogue restores the exponent.
                                bits = sv.bitcast(tla.Int32)
                                sign = tla.full(-2139062144, tla.Int32)
                                magnitude = tla.full(0x1C1C1C1C, tla.Int32)
                                low = tla.bitwise_or(
                                    tla.bitwise_and(tla.shift_left(bits, 4), sign),
                                    tla.bitwise_and(tla.shift_left(bits, 2), magnitude),
                                ).bitcast(tla.Int8)
                                high = tla.bitwise_or(
                                    tla.bitwise_and(bits, sign), tla.bitwise_and(tla.shift_right(bits, 2), magnitude)
                                ).bitcast(tla.Int8)
                                if tla.const_expr(c0 == 16):
                                    tla.tile_view(expanded, tla.make_shape(512), tla.make_coord(unit)).store(
                                        (low, high),
                                        tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_INTLV_B8),
                                    )
                                else:
                                    first, second = tla.interleave(low, high)
                                    stripe_vectors = n_vectors // 4
                                    dst = unit // stripe_vectors * (2 * stripe_vectors) + unit % stripe_vectors
                                    tla.tile_view(expanded, tla.make_shape(256), tla.make_coord(dst)).store(first)
                                    tla.tile_view(
                                        expanded, tla.make_shape(256), tla.make_coord(dst + stripe_vectors)
                                    ).store(second)
                    if epoch % slots == 0:
                        tla.set_flag(empty0)
                    elif epoch % slots == 1:
                        tla.set_flag(empty1)
                    else:
                        tla.set_flag(empty2)
                    tla.set_flag(mapped)
                    tla.wait_flag(mapped)
                    if epoch >= 2:
                        if tla.arch.sub_block_idx() == 0:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                        else:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                    destination = lb + (ofs * 2 + (1 - tla.arch.sub_block_idx())) * l1_stride
                    if head + stride * (epoch // 7) == shared:
                        tiny = tla.make_layout_with_tag((2 * 128, 128), dt, tla.arch.zN)
                        tla.copy(
                            tla.make_tensor(destination, tiny),
                            tla.make_tensor(tla.recast_ptr(ex + ofs * ex_stride, dtype=dt), tiny),
                        )
                    else:
                        tla.copy(
                            tla.make_tensor(destination, transport),
                            tla.make_tensor(tla.recast_ptr(ex + ofs * ex_stride, dtype=dt), transport),
                        )
                    if tla.const_expr(tile_rows > 96):
                        tla.set_flag(empty_out0)
                    elif ofs == 0:
                        tla.set_flag(empty_out0)
                    else:
                        tla.set_flag(empty_out1)
                    if tla.arch.sub_block_idx() == 0:
                        tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=1)
                slice_step = (step - epilogue_start) % 7
                local_slices = tla.as_numeric(slices)
                if step >= (tile_count - 1) * 7 + epilogue_start:
                    local_slices = 1
                if step >= epilogue_start and slice_step < local_slices:
                    part = slice_step
                    turn = (step - epilogue_start) // 7
                    tile = head + stride * turn
                    if part == 0:
                        tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
                    base_row = first_row
                    active = count0
                    if tile // 24 // chunks != first_group:
                        base_row = first_row + count0
                        active = count1
                    if chunks == 2:
                        base_row = base_row + (wave * 2 + tile // 12 % 2) * 160
                        active = active - (wave * 2 + tile // 12 % 2) * 160
                    else:
                        base_row = base_row + wave * tile_rows
                        active = active - wave * tile_rows
                    active = min(active, tile_rows)
                    compute_rows = tile_rows
                    if tla.const_expr(tile_rows == 160):
                        compute_rows = max(80, (active + 15) // 16 * 16)
                    split = (active + 1) // 2
                    # The second Fixpipe window may start before the nominal midpoint.
                    # For 19 active rows this assigns 10 and 9 rows instead of 16 and 3.
                    first_in_second = min(split, compute_rows - vector_rows)
                    split = min(split, vector_rows)
                    input_offset = 0
                    if tla.arch.sub_block_idx() == 1:
                        input_offset = split - first_in_second
                        active = active - split
                        base_row = base_row + split
                    elif active > split:
                        active = split
                    if part == 0:
                        tla.wait_flag(done)
                    total_rows = active
                    total_rows = max(total_rows, 0)
                    if tla.const_expr(tile_rows == 48):
                        # Keep a fixed stride and drain the remainder in the last slice.
                        span_rows = total_rows // 6
                        row_offset = span_rows * part
                        active = span_rows
                        if part == local_slices - 1:
                            active = total_rows - row_offset
                    else:
                        row_offset = total_rows * part // local_slices
                        active = total_rows * (part + 1) // local_slices - row_offset
                    if active > 0:
                        row_y = tla.make_layout(
                            tla.make_shape(vector_rows, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                        )
                        row_c = tla.make_layout(
                            tla.make_shape(vector_rows, 128), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor
                        )
                        row_s = tla.make_layout(
                            tla.make_shape(vector_rows, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                        )
                        ub_y_f8 = tla.make_tensor(tla.recast_ptr(y + row_offset * 32, dtype=out_dtype), row_y)
                        ub_sy_half = tla.make_tensor(sy + row_offset * 8, row_s)
                        ub_act_half = tla.make_tensor(
                            scratch + (turn % copies) * vector_rows * 256 + (input_offset + row_offset) * 256,
                            row_c,
                        )
                        if tile == shared:
                            gate = tla.make_tensor(ub_act_half.ptr + 64, row_c)
                            _quantize_rows(ub_act_half, gate, ub_y_f8, ub_sy_half, active, 1, tile_rows >= 48)
                        else:
                            gate = tla.make_tensor(ub_act_half.ptr + 128, row_c)
                            _quantize_rows(ub_act_half, gate, ub_y_f8, ub_sy_half, active, 2, tile_rows >= 48)
                    if part == local_slices - 1 and total_rows > 0:
                        out_col = _weight_index(tile, chunks) % 24
                        tla.set_flag(wr)
                        tla.wait_flag(wr)
                        if tile == shared:
                            out_y = tla.make_tensor(
                                gm_y.ptr + base_row * 768 + out_col * 32 + side * 16,
                                tla.make_layout(
                                    tla.make_shape(total_rows, 16), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            src_y = tla.make_tensor(
                                y,
                                tla.make_layout(
                                    tla.make_shape(total_rows, 16), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            out_s = tla.make_tensor(
                                tla.recast_ptr(gm_sy.ptr, dtype=tla.Int16) + base_row * 48 + out_col * 2 + side,
                                tla.make_layout(
                                    tla.make_shape(total_rows, 1), tla.make_stride(48, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            src_s = tla.make_tensor(
                                tla.recast_ptr(sy, dtype=tla.Int16),
                                tla.make_layout(
                                    tla.make_shape(total_rows, 1), tla.make_stride(16, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            tla.copy(out_y, src_y)
                            tla.copy(out_s, src_s)
                        else:
                            out_y = tla.make_tensor(
                                gm_y.ptr + base_row * 768 + out_col * 32,
                                tla.make_layout(
                                    tla.make_shape(total_rows, 32), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            src_y = tla.make_tensor(
                                y,
                                tla.make_layout(
                                    tla.make_shape(total_rows, 32), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            out_s = tla.make_tensor(
                                gm_sy.ptr + base_row * 24 + out_col,
                                tla.make_layout(
                                    tla.make_shape(total_rows, 1), tla.make_stride(24, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            src_s = tla.make_tensor(
                                sy,
                                tla.make_layout(
                                    tla.make_shape(total_rows, 1), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            tla.copy(out_y, src_y)
                            tla.copy(out_s, src_s)
                    if part == local_slices - 1:
                        tla.set_flag(done)
                        tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
            tla.wait_flag(done)
            tla.wait_flag(empty0)
            tla.wait_flag(empty1)
            tla.wait_flag(empty2)
            tla.wait_flag(empty_out0)
            tla.wait_flag(empty_out1)
            if tla.arch.sub_block_idx() == 0:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
            if tla.arch.sub_block_idx() == 0:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)


@tla.kernel
def grouped_matmul_situ_quant(
    x: tla.Tensor,
    xs: tla.Tensor,
    w: tla.Tensor,
    ws: tla.Tensor,
    output: tla.Tensor,
    ys: tla.Tensor,
    groups: tla.Tensor,
    cumulative: tla.Constexpr[bool],
    c0: tla.Constexpr[int],
):
    # The five mutually exclusive schedules share all allocations and pipeline events.
    dt = tla.Float8E4M3FN
    st = tla.Float8E8M0
    la = tla.allocate(456 * 1024, dt, tla.AddressSpace.l1, 512)
    lbs = tla.allocate(2 * 28 * 1024, st, tla.AddressSpace.l1, 512)
    aa = tla.allocate((3 + 2) * 96 * 128, dt, tla.AddressSpace.l0a, 1024)
    bb = tla.allocate(2 * 128 * 256, dt, tla.AddressSpace.l0b, 1024)
    cc = tla.allocate(3 * 160 * 128, tla.Float32, tla.AddressSpace.l0c, 1024)
    scratch = tla.allocate(248 * 1024, tla.Int8, tla.AddressSpace.ub, 256)
    ready = tla.cross_flag("weight_ready", mode=4)
    free = tla.cross_flag("weight_free", mode=4)
    result = tla.cross_flag("projection_ready")
    result_free = tla.cross_flag("projection_free")
    buffers = (la, lbs, aa, bb, cc, scratch, ready, free, result, result_free)
    tail_ready = tla.flag("activation_tail_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    input_ready = tla.flag("input_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    input_free = tla.flag("input_free", tla.pipes.MTE1, tla.pipes.MTE2)
    cached_ready = tla.flag("a_cached", tla.pipes.MTE1, tla.pipes.MTE2)
    tail2_ready = tla.flag("a_tail2", tla.pipes.MTE2, tla.pipes.MTE1)
    staged = tla.flag("mx_staged", tla.pipes.MTE1, tla.pipes.CUBE)
    slot0 = tla.flag("mx_slot0", tla.pipes.CUBE, tla.pipes.MTE1)
    slot1 = tla.flag("mx_slot1", tla.pipes.CUBE, tla.pipes.MTE1)
    gate0 = tla.flag("gate0", tla.pipes.CUBE, tla.pipes.MTE1)
    gate1 = tla.flag("gate1", tla.pipes.CUBE, tla.pipes.MTE1)
    computed = tla.flag("computed", tla.pipes.CUBE, tla.pipes.FIX)
    cfree0 = tla.flag("c_free0", tla.pipes.FIX, tla.pipes.CUBE)
    cfree3 = tla.flag("c_free3", tla.pipes.FIX, tla.pipes.CUBE)
    cfree2 = tla.flag("c_free2", tla.pipes.FIX, tla.pipes.CUBE)
    computed1 = tla.flag("second_projection", tla.pipes.CUBE, tla.pipes.FIX)
    stage1 = tla.flag("second_staged", tla.pipes.MTE1, tla.pipes.CUBE)
    cfree1 = tla.flag("c_free1", tla.pipes.FIX, tla.pipes.CUBE)
    ardy0 = tla.flag("a_stream_ready0", tla.pipes.MTE2, tla.pipes.MTE1)
    ardy1 = tla.flag("a_stream_ready1", tla.pipes.MTE2, tla.pipes.MTE1)
    afree0 = tla.flag("a_stream_free0", tla.pipes.MTE1, tla.pipes.MTE2)
    afree1 = tla.flag("a_stream_free1", tla.pipes.MTE1, tla.pipes.MTE2)
    scale_ready = tla.flag("scale_prefetch", tla.pipes.MTE2, tla.pipes.MTE1)
    scale_empty0 = tla.flag("scale_empty0", tla.pipes.MTE1, tla.pipes.MTE2)
    scale_empty1 = tla.flag("scale_empty1", tla.pipes.MTE1, tla.pipes.MTE2)
    loaded0 = tla.flag("loaded0", tla.pipes.MTE2, tla.pipes.VECTOR)
    loaded1 = tla.flag("loaded1", tla.pipes.MTE2, tla.pipes.VECTOR)
    loaded2 = tla.flag("loaded2", tla.pipes.MTE2, tla.pipes.VECTOR)
    empty0 = tla.flag("empty0", tla.pipes.VECTOR, tla.pipes.MTE2)
    empty1 = tla.flag("empty1", tla.pipes.VECTOR, tla.pipes.MTE2)
    empty2 = tla.flag("empty2", tla.pipes.VECTOR, tla.pipes.MTE2)
    mapped = tla.flag("mapped", tla.pipes.VECTOR, tla.pipes.MTE3)
    empty_out0 = tla.flag("empty_out0", tla.pipes.MTE3, tla.pipes.VECTOR)
    empty_out1 = tla.flag("empty_out1", tla.pipes.MTE3, tla.pipes.VECTOR)
    wr = tla.flag("write", tla.pipes.VECTOR, tla.pipes.MTE3)
    done = tla.flag("done", tla.pipes.MTE3, tla.pipes.VECTOR)
    events = (
        tail_ready,
        input_ready,
        input_free,
        cached_ready,
        tail2_ready,
        staged,
        slot0,
        slot1,
        gate0,
        gate1,
        computed,
        cfree0,
        cfree1,
        cfree2,
        cfree3,
        computed1,
        stage1,
        ardy0,
        ardy1,
        afree0,
        afree1,
        scale_ready,
        scale_empty0,
        scale_empty1,
        loaded0,
        loaded1,
        loaded2,
        empty0,
        empty1,
        empty2,
        mapped,
        empty_out0,
        empty_out1,
        wr,
        done,
    )
    # Select by mean expert load. Each core loops over waves for any larger local group.
    rows = x.origin_shape[0] // 3584
    experts = groups.origin_shape[0]
    # _project tracks the first and last expert only. Limit each span to
    # one expert's tile count so it can intersect at most two experts.
    blocks = tla.arch.block_num()
    workers = max(blocks, experts)
    for worker in tla.range(tla.arch.block_idx(), workers, blocks):
        if rows <= 16 * experts:
            _project(x, xs, w, ws, output, ys, groups, cumulative, c0, buffers, events, worker, workers, 16, 28, 28)
        elif rows <= 32 * experts:
            _project(x, xs, w, ws, output, ys, groups, cumulative, c0, buffers, events, worker, workers, 32, 28, 12)
        elif rows <= 48 * experts:
            _project(x, xs, w, ws, output, ys, groups, cumulative, c0, buffers, events, worker, workers, 48, 28, 8)
        elif rows <= 80 * experts:
            _project(x, xs, w, ws, output, ys, groups, cumulative, c0, buffers, events, worker, workers, 80, 12, 2)
        else:
            _project(x, xs, w, ws, output, ys, groups, cumulative, c0, buffers, events, worker, workers, 160, 4, 1)
