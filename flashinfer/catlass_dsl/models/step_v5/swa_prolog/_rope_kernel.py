# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""RoPE table loads shared by the Step5 prologues."""

import catlass.tla as tla


@tla.jit
def copy_adjacent_rope(
    src, dst, positions, row0, token_count: tla.Constexpr[int], rows: tla.Constexpr[int], pairs: tla.Constexpr[int]
):
    """Copy both tables and coalesce adjacent token positions when possible."""
    shape4 = tla.make_shape(4, 2 * pairs)
    shape1 = tla.make_shape(1, 2 * pairs)
    for group in tla.range(rows // 4):
        row = group * 4
        token = row0 + row
        if token < token_count:
            pos = positions[token].to(tla.Int32)
            consecutive = tla.as_numeric(False)
            if token + 3 < token_count:
                pos1 = positions[token + 1].to(tla.Int32)
                pos2 = positions[token + 2].to(tla.Int32)
                pos3 = positions[token + 3].to(tla.Int32)
                consecutive = pos1 == pos + 1 and pos2 == pos + 2 and pos3 == pos + 3
            if consecutive:
                tla.copy(
                    tla.get_tile(dst, tla.make_coord(row, 0), shape4), tla.get_tile(src, tla.make_coord(pos, 0), shape4)
                )
            else:
                for offset in tla.range_constexpr(4):
                    if token + offset < token_count:
                        slot = positions[token + offset].to(tla.Int32)
                        tla.copy(
                            tla.get_tile(dst, tla.make_coord(row + offset, 0), shape1),
                            tla.get_tile(src, tla.make_coord(slot, 0), shape1),
                        )
    for tail_row in tla.range_constexpr(rows // 4 * 4, rows):
        if row0 + tail_row < token_count:
            tail_pos = positions[row0 + tail_row].to(tla.Int32)
            tla.copy(
                tla.get_tile(dst, tla.make_coord(tail_row, 0), shape1),
                tla.get_tile(src, tla.make_coord(tail_pos, 0), shape1),
            )
