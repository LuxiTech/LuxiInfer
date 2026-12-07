# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""One standard PTE with file-backed named data for every model resource."""

import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path, PurePosixPath
import zlib

from executorch.examples.qualcomm.oss_scripts.moe.checkpoint import StageCheckpoint

from executorch.examples.qualcomm.oss_scripts.moe.model.descriptor import (
    DESCRIPTOR_FILE,
    ModelDescriptor,
    QWEN35_DESCRIPTOR,
)

MANIFEST_KEY = "__et_moe_package_manifest__"
V1_MANIFEST_KEY = "__qwen35_package_manifest__"
EXTRACT_STATE = "EXTRACT_STATE.json"
CHUNK_BYTES = 8 * 1024 * 1024


def relative_name(name):
    path = PurePosixPath(name)
    if (
        not name
        or name.startswith(EXTRACT_STATE)
        or path.is_absolute()
        or str(path) != name
        or ".." in path.parts
        or "\\" in name
        or "\0" in name
    ):
        raise ValueError(f"Unsafe model resource name: {name!r}")
    return path


def file_digest(path):
    digest = hashlib.sha256()
    crc = 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
            crc = zlib.crc32(chunk, crc)
    return dict(bytes=path.stat().st_size, sha256=digest.hexdigest(), crc32=crc)


def create_package(destination, files, links=None, plans=(), *, descriptor=None):
    """Write a portable model or, when no descriptor is supplied, a legacy v1 package."""
    if descriptor is None:
        return _write_package(destination, files, links, plans)
    if DESCRIPTOR_FILE in files:
        raise ValueError(f"Reserved model resource name: {DESCRIPTOR_FILE}")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / DESCRIPTOR_FILE
        path.write_text(json.dumps(descriptor.to_dict(), sort_keys=True))
        return _write_package(
            destination, {**files, DESCRIPTOR_FILE: path}, links, plans
        )


def _write_package(destination, files, links, plans):
    from executorch.exir._serialize._cord import FileBackedData
    from executorch.exir._serialize._named_data_store import NamedDataStoreOutput
    from executorch.exir._serialize._program import (
        PTEFile,
        deserialize_pte_binary,
        serialize_pte_binary,
    )
    from executorch.exir._serialize.data_serializer import DataEntry
    from executorch.exir.schema import Program, Buffer, SubsegmentOffsets

    destination = Path(destination)
    files = dict(sorted((name, Path(path)) for name, path in files.items()))
    for name, path in files.items():
        relative_name(name)
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing model resource: {path}")
    version = 2 if DESCRIPTOR_FILE in files else 1
    manifest_key = MANIFEST_KEY if version == 2 else V1_MANIFEST_KEY
    if version == 2:
        ModelDescriptor.from_dict(json.loads(files[DESCRIPTOR_FILE].read_text()))
    if {MANIFEST_KEY, V1_MANIFEST_KEY} & files.keys():
        raise ValueError("Reserved model resource name")
    snapshots = {
        name: (path.stat().st_size, path.stat().st_mtime_ns)
        for name, path in files.items()
    }
    assets = {name: file_digest(path) for name, path in files.items()}
    manifest = dict(version=version, files=assets, links=links or {})
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest["id"] = identity
    program = Program(0, [], [Buffer(b"")], [], [], SubsegmentOffsets(0, []))
    # Only the small host plans are deserialized. Multi-GiB resources stay on disk.
    for path in plans:
        current = deserialize_pte_binary(Path(path).read_bytes()).program
        for plan in current.execution_plan:
            plan = copy.deepcopy(plan)
            for delegate in plan.delegates:
                delegate.processed.index += len(program.backend_delegate_data)
            program.execution_plan.append(plan)
        program.backend_delegate_data.extend(current.backend_delegate_data)
    buffers = []
    entries = {}
    unique = {}
    for name, path in files.items():
        key = (assets[name]["bytes"], assets[name]["sha256"])
        if key not in unique:
            unique[key] = len(buffers)
            buffers.append(FileBackedData(str(path)))
        entries[name] = DataEntry(unique[key], 4096, None)
    entries[manifest_key] = DataEntry(len(buffers), 4096, None)
    buffers.append(json.dumps(manifest, sort_keys=True).encode())
    payload = PTEFile(program, named_data=NamedDataStoreOutput(buffers, entries, {}))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=f".{destination.name}-"
    ) as directory:
        temporary = Path(directory) / destination.name
        with temporary.open("wb") as stream:
            serialize_pte_binary(payload, segment_alignment=4096).write_to_file(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if snapshots != {
            name: (p.stat().st_size, p.stat().st_mtime_ns) for name, p in files.items()
        }:
            raise RuntimeError("Model resources changed while packing")
        temporary.replace(destination)
    return manifest


class PackageReader:
    def __init__(self, path):
        from executorch.exir._serialize._program import _get_extended_header
        from executorch.exir._serialize._flatbuffer_program import (
            _flatbuffer_to_program,
        )

        self.path = Path(path).resolve()
        size = self.path.stat().st_size
        with self.path.open("rb") as stream:
            head = stream.read(64)
            header = _get_extended_header(head)
            if (
                header is None
                or not header.is_valid()
                or not 64 <= header.program_size <= 16 * 1024 * 1024
                or header.segment_base_offset > size
                or header.segment_data_size > size - header.segment_base_offset
            ):
                raise ValueError("Invalid or truncated model PTE")
            stream.seek(0)
            program = _flatbuffer_to_program(stream.read(header.program_size))
            self.entries = {}
            for item in program.named_data or ():
                if item.key in self.entries or not 0 <= item.segment_index < len(
                    program.segments
                ):
                    raise ValueError("Invalid named data table")
                segment = program.segments[item.segment_index]
                offset = header.segment_base_offset + segment.offset
                if offset > size or segment.size > size - offset:
                    raise ValueError("Truncated model resource")
                self.entries[item.key] = (offset, segment.size)
            keys = {MANIFEST_KEY, V1_MANIFEST_KEY} & self.entries.keys()
            if len(keys) != 1:
                raise ValueError("PTE is not a complete MoE model package")
            manifest_key = keys.pop()
            offset, length = self.entries[manifest_key]
            if length > 8 * 1024 * 1024:
                raise ValueError("Oversized model manifest")
            stream.seek(offset)
            self.manifest = json.loads(stream.read(length))
        manifest = dict(self.manifest)
        identity = manifest.pop("id")
        if (
            manifest["version"] != (2 if manifest_key == MANIFEST_KEY else 1)
            or hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
            != identity
            or set(self.entries) != set(manifest["files"]) | {manifest_key}
        ):
            raise ValueError("Model manifest does not match PTE named data")
        for name, info in manifest["files"].items():
            relative_name(name)
            if self.entries[name][1] != info["bytes"]:
                raise ValueError(f"Incorrect resource length: {name}")

        if manifest_key == MANIFEST_KEY and DESCRIPTOR_FILE not in self.entries:
            raise ValueError("Missing MoE model descriptor")
        self.descriptor = (
            ModelDescriptor.from_dict(self.read_json(DESCRIPTOR_FILE))
            if manifest_key == MANIFEST_KEY
            else QWEN35_DESCRIPTOR
        )

    def read_json(self, name):
        offset, size = self.entries[name]
        if size > 8 * 1024 * 1024:
            raise ValueError(f"Oversized package metadata: {name}")
        with self.path.open("rb") as source:
            source.seek(offset)
            data = source.read(size)
        info = self.manifest["files"][name]
        if (
            len(data) != size
            or hashlib.sha256(data).hexdigest() != info["sha256"]
            or zlib.crc32(data) != info["crc32"]
        ):
            raise ValueError(f"Corrupt model resource: {name}")
        return json.loads(data)

    def cache_root(self, cache=None):
        directory = (
            ".qwen35-model-cache"
            if self.manifest["version"] == 1
            else ".moe-model-cache"
        )
        base = Path(cache) if cache else self.path.parent / directory
        return base.resolve() / self.manifest["id"]

    def extract(self, cache=None):
        target = self.cache_root(cache)
        identity = dict(package=self.manifest["id"])
        if target.is_symlink():
            raise ValueError("Model cache root cannot be a symlink")
        with StageCheckpoint(target, identity, EXTRACT_STATE) as state:
            with self.path.open("rb") as source:
                for name, info in self.manifest["files"].items():
                    output = target / name
                    previous = state.state["stages"].get(name, {})
                    if output.is_file() and not output.is_symlink():
                        current = output.stat()
                        if (
                            previous
                            == dict(bytes=current.st_size, mtime_ns=current.st_mtime_ns)
                            and current.st_size == info["bytes"]
                        ):
                            continue
                    for parent in output.parents:
                        if parent == target:
                            break
                        if parent.is_symlink():
                            raise ValueError("Symlink in model cache path")
                    output.parent.mkdir(parents=True, exist_ok=True)
                    temporary = output.with_name(output.name + ".tmp")
                    source.seek(self.entries[name][0])
                    remaining = info["bytes"]
                    digest = hashlib.sha256()
                    crc = 0
                    try:
                        with temporary.open("wb") as stream:
                            while remaining:
                                chunk = source.read(min(remaining, CHUNK_BYTES))
                                if not chunk:
                                    raise ValueError(
                                        f"Truncated model resource: {name}"
                                    )
                                remaining -= len(chunk)
                                digest.update(chunk)
                                crc = zlib.crc32(chunk, crc)
                                stream.write(chunk)
                            stream.flush()
                            os.fsync(stream.fileno())
                        if crc != info["crc32"] or digest.hexdigest() != info["sha256"]:
                            raise ValueError(f"Corrupt model resource: {name}")
                        temporary.replace(output)
                    finally:
                        temporary.unlink(missing_ok=True)
                    current = output.stat()
                    state.update(
                        name, bytes=current.st_size, mtime_ns=current.st_mtime_ns
                    )
            for name, link in self.manifest["links"].items():
                relative_name(name)
                output = target / name
                resolved = (output.parent / link).resolve()
                if not resolved.is_relative_to(target) or resolved == target:
                    raise ValueError(f"Unsafe resource link: {name}")
                output.parent.mkdir(parents=True, exist_ok=True)
                if output.is_symlink():
                    if output.resolve() == resolved:
                        continue
                    output.unlink()
                if output.exists():
                    raise ValueError(f"Resource link conflicts with a file: {name}")
                output.symlink_to(link)
        return target


def pack_export(config, groups=None, descriptor=QWEN35_DESCRIPTOR):
    from executorch.examples.qualcomm.oss_scripts.moe.model.resources import (
        pack_qwen_export,
    )

    return pack_qwen_export(config, groups, descriptor=descriptor)
