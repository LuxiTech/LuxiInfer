# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Split and verify shared QNN contexts using SDK-reported weight ranges."""

import hashlib
import json
import shutil
import struct

from executorch.examples.qualcomm.oss_scripts.moe.model.layout import group_context

_HEADER = struct.Struct("<8s4Q")
_SECTION = struct.Struct("<3Q")


def _context_table(size, graph_records, weight_records):
    header = _HEADER.pack(b"Q35CTX01", 1, size, len(graph_records), len(weight_records))
    return header + b"".join(
        _SECTION.pack(*record) for record in graph_records + weight_records
    )


def verify_separated_context(directory):
    """Check the split file table and hash the original QNN image in logical order."""
    report = json.loads((directory / "WEIGHTS.json").read_text())
    graph_path, weight_path = directory / "graph.qnn", directory / "weights.bin"
    graph_size, weight_size = graph_path.stat().st_size, weight_path.stat().st_size
    if (
        not isinstance(report, dict)
        or report.get("version") != 1
        or report.get("graph_bytes") != graph_size
        or report.get("weight_bytes") != weight_size
    ):
        raise ValueError(f"Invalid separated context sizes: {directory}")
    try:
        size = report["logical_context_bytes"]
        graph_records = report["graph_sections"]
        weight_records = report["weight_sections"]
        if not (0 < len(graph_records) <= 4096 and 0 < len(weight_records) <= 4096):
            raise ValueError(f"Invalid separated context section count: {directory}")
        table = _context_table(size, graph_records, weight_records)
    except (KeyError, TypeError, struct.error) as error:
        raise ValueError(f"Invalid separated context table: {directory}") from error

    digest = hashlib.sha256()
    cursor = 0
    with graph_path.open("rb") as graph, weight_path.open("rb") as weights:
        padding = -len(table) % 4096
        if graph.read(len(table)) != table or graph.read(padding) != bytes(padding):
            raise ValueError(
                f"Separated graph table differs from WEIGHTS.json: {directory}"
            )
        sections = [(record, graph) for record in graph_records]
        sections.extend((record, weights) for record in weight_records)
        for (offset, length, file_offset), stream in sorted(
            sections, key=lambda item: item[0][0]
        ):
            if (
                offset != cursor
                or file_offset != stream.tell()
                or offset % 4096
                or file_offset % 4096
                or not length
                or offset + length > size
            ):
                raise ValueError(f"Invalid separated context range: {directory}")
            remaining = length
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError(f"Truncated separated context: {directory}")
                digest.update(chunk)
                remaining -= len(chunk)
            cursor += length
        if graph.tell() != graph_size or weights.tell() != weight_size:
            raise ValueError(f"Unclaimed data in separated context: {directory}")
    if cursor != size or digest.hexdigest() != report.get("source_sha256"):
        raise ValueError(
            f"Separated context does not match its source SHA-256: {directory}"
        )


def separate_context(context, requests, output, manifest=None):
    ranges = sorted(
        {tuple(map(int, row.split()[:2])) for row in requests.read_text().splitlines()}
    )
    size = context.stat().st_size
    if not ranges:
        raise ValueError("No weight requests were captured")
    cursor, metadata = 0, []
    for offset, length in ranges:
        if (
            offset % 4096
            or length % 4096
            or length <= 0
            or offset < cursor
            or offset + length > size
        ):
            raise ValueError("Expected disjoint page-aligned callback sections")
        if offset > cursor:
            metadata.append((cursor, offset - cursor))
        cursor = offset + length
    if cursor < size:
        metadata.append((cursor, size - cursor))
    output.mkdir(parents=True, exist_ok=True)
    graph_path = output / "graph.qnn"
    weight_path = output / "weights.bin"
    if context.resolve() in (graph_path.resolve(), weight_path.resolve()):
        raise ValueError("Output must differ from the source context")
    with context.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    manifest = manifest or context.parent / "GRAPHS.json"
    if manifest.is_file():
        group_context(
            manifest.parent, json.loads(manifest.read_bytes()), source_sha256=digest
        )
    table_size = _HEADER.size + _SECTION.size * (len(metadata) + len(ranges))
    graph_cursor = (table_size + 4095) & ~4095
    graph_records, weight_records = [], []
    with context.open("rb") as source, graph_path.open("wb") as graph:
        graph.seek(graph_cursor)
        for offset, length in metadata:
            graph_records.append((offset, length, graph_cursor))
            source.seek(offset)
            graph.write(source.read(length))
            graph_cursor += length
        with weight_path.open("wb") as weights:
            for offset, length in ranges:
                weight_records.append((offset, length, weights.tell()))
                source.seek(offset)
                remaining = length
                while remaining:
                    block = source.read(min(remaining, 4 * 1024 * 1024))
                    if not block:
                        raise ValueError("Truncated source context")
                    weights.write(block)
                    remaining -= len(block)
        graph.seek(0)
        graph.write(_context_table(size, graph_records, weight_records))
    report = dict(
        version=1,
        source=str(context.resolve()),
        source_sha256=digest,
        logical_context_bytes=size,
        graph_bytes=graph_path.stat().st_size,
        weight_bytes=weight_path.stat().st_size,
        graph_sections=graph_records,
        weight_sections=weight_records,
        layout="Opaque context image reconstructed with read-only file mappings; no weight copy into graph file",
    )
    (output / "WEIGHTS.json").write_text(json.dumps(report, indent=2) + "\n")
    if manifest.is_file():
        for path in [manifest, *sorted(manifest.parent.glob("*.io"))]:
            target = output / path.name
            if path.resolve() != target.resolve():
                shutil.copy2(path, target)
    return report
