# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Serialize the N2 expert banks consumed by the Native MoE runner."""

from contextlib import contextmanager
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
import torch

EXPERT_COUNT = 256
HEADER_BYTES = 4096
INDEX_BYTES = HEADER_BYTES + EXPERT_COUNT * 8


def pack_projection(codes, scales, levels):
    n, k = codes.shape
    indices = torch.bucketize(
        codes.float().contiguous(), (levels[:-1] + levels[1:]) / 2
    )
    assert torch.equal(levels[indices], codes.float())
    c = (
        indices.reshape(n // 32, 32, k // 128, 4, 4, 2, 4)
        .permute(0, 2, 3, 4, 1, 6, 5)
        .contiguous()
        .to(torch.uint8)
    )
    pairs = ((c[..., 0] & 3) | ((c[..., 1] & 3) << 2)).reshape(-1, 2)
    packed = (pairs[:, 0] | (pairs[:, 1] << 4)).cpu().numpy().tobytes()
    sums = codes.reshape(n // 32, 32, k // 128, 128).sum(-1).permute(0, 2, 1)
    grids = scales.reshape(n // 32, 32, -1).transpose(1, 2).contiguous()
    return (
        packed,
        grids.cpu().numpy().astype("<f4").tobytes(),
        sums.cpu().numpy().astype("<i2").tobytes(),
    )


def write_record(stream, layer, expert, payload):
    start = stream.tell()
    length = 128
    parts = []
    for part in payload:
        parts.append(length)
        length += len(part)
    header = struct.pack("<12I", 0x4E324D45, 512, 512, length, *parts, expert, layer)
    stream.write(header.ljust(128, b"\0"))
    for part in payload:
        stream.write(part)
    stream.write(bytes(-stream.tell() % 128))
    return start, length


@contextmanager
def open_expert_bank(path, index_path, layer, levels):
    path.parent.mkdir(parents=True, exist_ok=True)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with TemporaryDirectory(dir=path.parent) as bank_dir, TemporaryDirectory(
        dir=index_path.parent
    ) as index_dir:
        bank = Path(bank_dir) / path.name
        index = Path(index_dir) / index_path.name
        with bank.open("wb") as stream:
            stream.write(bytes(HEADER_BYTES))

            def write_expert(expert, gate_codes, gate_scales, down_codes, down_scales):
                if expert != len(records):
                    raise ValueError("Expert bank records must be in order")
                payload = (
                    *pack_projection(gate_codes, gate_scales, levels),
                    *pack_projection(down_codes, down_scales, levels),
                )
                records.append(write_record(stream, layer, expert, payload))

            yield write_expert
            if len(records) != EXPERT_COUNT:
                raise ValueError(f"Expected a complete layer of {EXPERT_COUNT} experts")
            offsets, lengths = zip(*records)
            header = (
                struct.pack("<8I", 0x4E32424B, 2, EXPERT_COUNT, 2048, 512, 1024, 512, 7)
                + np.asarray(offsets, dtype="<u8").tobytes()
            ).ljust(HEADER_BYTES, b"\0")
            stream.write(bytes(-stream.tell() % 4096))
            stream.seek(0)
            stream.write(header)
        index.write_bytes(header + np.asarray(lengths, dtype="<u8").tobytes())
        bank.replace(path)
        index.replace(index_path)
