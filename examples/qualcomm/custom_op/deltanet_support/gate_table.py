# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Lossless block packing for the U16 AR1 decay table."""

import numpy as np
import torch


_CODES_PER_HEAD = 65536
_BLOCK_SIZE = 64
_BLOCKS_PER_HEAD = _CODES_PER_HEAD // _BLOCK_SIZE
_ROW_WORDS = 128


def pack_gate_table(payload: bytes, heads: int) -> torch.Tensor:
    """Encode the SDK table, using blocks only when their padded size is smaller."""
    if not 1 <= heads <= 256 or len(payload) != heads * _CODES_PER_HEAD * 2:
        raise ValueError("Expected 65536 little-endian U16 gate codes per head")
    blocks = np.frombuffer(payload, dtype="<u2").reshape(heads, _BLOCKS_PER_HEAD, -1)
    minima = blocks.min(axis=2)
    spans = blocks.max(axis=2) - minima
    widths = np.searchsorted(1 << np.arange(16), spans, side="right").astype(np.uint32)
    # Two directory words per block: absolute word offset, then width:minimum.
    sizes = widths * 2  # 64 deltas of width bits occupy 2 * width words.
    ends = widths.size * 2 + np.cumsum(sizes, dtype=np.uint32).reshape(sizes.shape)
    offsets = ends - sizes
    rows = (int(ends[-1, -1]) + _ROW_WORDS - 1) // _ROW_WORDS
    if rows * _ROW_WORDS * 4 >= len(payload):
        return torch.frombuffer(bytearray(payload), dtype=torch.int32).reshape(
            1, heads, 256, 128
        )

    words = np.zeros(rows * _ROW_WORDS, dtype="<u4")
    directory = words[: widths.size * 2].reshape(heads, _BLOCKS_PER_HEAD, 2)
    directory[:, :, 0] = offsets
    directory[:, :, 1] = (widths << 16) | minima
    bits = np.arange(16, dtype=np.uint16)
    for head in range(heads):
        for width in range(1, 17):
            selected = widths[head] == width
            if not selected.any():
                continue
            deltas = blocks[head, selected] - minima[head, selected, None]
            planes = ((deltas[:, :, None] >> bits[:width]) & 1).astype(np.uint8)
            packed = np.packbits(
                planes.reshape(len(deltas), -1), axis=1, bitorder="little"
            )
            positions = offsets[head, selected, None] + np.arange(2 * width)
            words[positions] = packed.view("<u4")
    return torch.from_numpy(words.view("<i4")).reshape(1, rows, 1, _ROW_WORDS)


def lookup_gate_codes(table: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """Look up a U16 activation code per head in either serialized layout."""
    words = table.flatten()
    head = torch.arange(codes.shape[-1], device=codes.device)
    codes = codes.long()
    if table.shape[2] == 256:
        word = words[head * (_CODES_PER_HEAD // 2) + codes // 2]
        return ((word >> ((codes % 2) * 16)) & 0xFFFF).int()

    entry = 2 * (head * _BLOCKS_PER_HEAD + codes // _BLOCK_SIZE)
    offset = words[entry].long()
    metadata = words[entry + 1]
    minimum, width = metadata & 0xFFFF, metadata >> 16
    torch._assert_async(
        (
            (width >= 0)
            & (width <= 16)
            & (offset >= codes.shape[-1] * _BLOCKS_PER_HEAD * 2)
            & (offset + 2 * width <= words.numel())
        ).all(),
        "Invalid packed GDN gate table entry",
    )
    bit = (codes % _BLOCK_SIZE) * width
    shift = bit % 32
    # Constant blocks have no payload; their offset may be one past the end.
    first = torch.where(width == 0, 0, offset + bit // 32)
    low = words[first].long() & 0xFFFFFFFF
    high = words[first + (shift + width > 32)].long() & 0xFFFF
    delta = ((low >> shift) | (high << (32 - shift))) & ((1 << width) - 1)
    result = minimum + delta.int()
    torch._assert_async((result <= 0xFFFF).all(), "Invalid packed GDN gate table value")
    return result
