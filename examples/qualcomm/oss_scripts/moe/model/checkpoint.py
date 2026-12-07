# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Resolve model-specific checkpoint names once, including sharded expert tensors."""

from contextlib import contextmanager
import json
from pathlib import Path

from executorch.examples.qualcomm.oss_scripts.moe import create_model
from executorch.examples.qualcomm.oss_scripts.moe.model.base import ModelAdapter


def checkpoint_mapping_identity(family):
    adapter = create_model(family)
    if type(adapter).canonical_checkpoint_key is ModelAdapter.canonical_checkpoint_key:
        return None
    version = adapter.checkpoint_mapping_version
    if type(version) is not int or version < 1:
        raise ValueError("checkpoint_mapping_version must be a positive integer")
    return {"model_family": family, "version": version}


class CheckpointWeights:
    def __init__(self, path, family="qwen35"):
        self.path = Path(path)
        index = json.loads((self.path / "model.safetensors.index.json").read_text())
        self.mapping = index["weight_map"]
        adapter = create_model(family)
        self._source_keys = {}
        for source in self.mapping:
            key = adapter.canonical_checkpoint_key(source)
            if not isinstance(key, str) or not key:
                raise ValueError(f"Invalid canonical checkpoint key for {source!r}")
            if key in self._source_keys:
                raise ValueError(
                    f"Ambiguous checkpoint key {key!r}: {self._source_keys[key]!r} and {source!r}"
                )
            self._source_keys[key] = source

    def by_shard(self, key_prefix):
        """Group canonical and original keys so bulk readers can open each shard once."""
        shards = {}
        for key, source in self._source_keys.items():
            if key.startswith(key_prefix):
                shards.setdefault(self.mapping[source], []).append((key, source))
        return shards

    @contextmanager
    def _open(self, key):
        from safetensors import safe_open

        source = self._source_keys[key]
        with safe_open(
            self.path / self.mapping[source], framework="pt", device="cpu"
        ) as handle:
            yield handle, source

    def tensor(self, key):
        with self._open(key) as (handle, source):
            return handle.get_tensor(source)

    def layer_tensor(self, index, name):
        return self.tensor(f"model.language_model.layers.{index}.{name}")

    @contextmanager
    def layer_slice(self, index, name):
        with self._open(f"model.language_model.layers.{index}.{name}") as (
            handle,
            source,
        ):
            yield handle.get_slice(source)
