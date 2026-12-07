# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import mmap
from typing import Iterator, Optional

from executorch.exir._serialize._flatbuffer_program import (
    _patch_generated_flatbuffer_aliases,
)
from executorch.exir._serialize._program import (
    _ExtendedHeader,
    _flatbuffer_to_program,
    _get_extended_header,
)
from executorch.exir._serialize.generated.executorch_flatbuffer.Program import (
    Program as FlatBufferProgram,
)
from torch.utils.data import DataLoader


def safe_dataloader_iter(dataloader: Optional[DataLoader]) -> Iterator:
    """Infinite iterator over a DataLoader; yields empty lists when dataloader is None."""
    if dataloader is not None:
        return itertools.chain(dataloader, itertools.repeat([]))
    return itertools.repeat([])


def read_pte_methods(pte_path: str) -> dict:
    with open(pte_path, "rb") as f:
        header = _get_extended_header(f.read(_ExtendedHeader.NUM_HEAD_BYTES))
        f.seek(0)
        # Delegate and weight segments can be gigabytes. The execution plans
        # and constant methods are in the initial flatbuffer.
        size = header.program_size if header is not None and header.is_valid() else -1
        program = _flatbuffer_to_program(f.read(size))
    return {method.name: method for method in program.execution_plan}


def pte_has_method(pte_path: str, name: str) -> bool:
    # Read only the plan names, including when a legacy PTE has inline weights.
    _patch_generated_flatbuffer_aliases()
    with open(pte_path, "rb") as file, mmap.mmap(
        file.fileno(), 0, access=mmap.ACCESS_READ
    ) as mapped:
        program = FlatBufferProgram.GetRootAs(mapped)
        encoded_name = name.encode()
        return any(
            program.ExecutionPlan(index).Name() == encoded_name
            for index in range(program.ExecutionPlanLength())
        )


def retrieve_info_from_pte(pte_path: str) -> dict:
    """Read quantization metadata from a compiled .pte binary."""
    output_vocab_size = None
    pte_max_context_len = None
    pte_max_seq_len = None
    logits_scale = None
    logits_zero_point = None
    kv_io_bit_width = 32

    for method in read_pte_methods(pte_path).values():
        if method.name == "get_vocab_size":
            # pyre-ignore
            output_vocab_size = method.values[0].val.int_val
        if method.name == "get_max_seq_len":
            # pyre-ignore
            pte_max_seq_len = method.values[0].val.int_val
        if method.name == "get_max_context_len":
            # pyre-ignore
            pte_max_context_len = method.values[0].val.int_val
        if method.name == "get_logits_scale":
            logits_scale = method.values[0].val.double_val
        if method.name == "get_logits_zero_point":
            logits_zero_point = method.values[0].val.int_val
        if method.name == "get_kv_io_bit_width":
            kv_io_bit_width = method.values[0].val.int_val
    if pte_max_context_len is None:
        pte_max_context_len = pte_max_seq_len

    # FP has no scale/zero_point; use identity values (no dequantize effect).
    if kv_io_bit_width == 32:
        logits_scale = 1
        logits_zero_point = 0
    elif logits_scale is None or logits_zero_point is None:
        raise RuntimeError(
            "Unable to find scale/offset. The .pte file might be deprecated. Please generate a new .pte file"
        )
    assert output_vocab_size is not None, "Couldn't find the vocab size"
    assert pte_max_seq_len is not None, "Couldn't find the max_seq_len from pte"
    return {
        "output_vocab_size": output_vocab_size,
        "pte_max_context_len": pte_max_context_len,
        "pte_max_seq_len": pte_max_seq_len,
        "logits_scale": logits_scale,
        "logits_zero_point": logits_zero_point,
        "kv_io_bit_width": kv_io_bit_width,
    }
