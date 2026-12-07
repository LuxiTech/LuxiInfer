# This file is part of LuxiInfer.
# Copyright (c) 2026 深圳陆兮科技有限公司 (LuxiTech Co., Ltd.)
# SPDX-License-Identifier: LicenseRef-LuxiTech-NC
#
# See LICENSES/LicenseRef-LuxiTech-NC.txt for the full terms.
# Commercial use requires a separate written license: https://www.luxitech.cn/

"""Resolve local JSON profiles and their paths before applying schema defaults."""

from copy import deepcopy
import json
from pathlib import Path


def _merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def resolve_target_profile(data, soc_model=None, variant=None):
    """Select the model, export and explicit runtime settings from one model-family file."""
    sections = ("model", "export", "runtime")
    unknown = data.keys() - {
        *sections,
        "version",
        "model_family",
        "default_target",
        "targets",
    }
    if unknown:
        raise ValueError(f"Unknown model-family configuration keys: {sorted(unknown)}")
    if type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Expected a version 1 model-family configuration")
    targets = data.get("targets")
    default = data.get("default_target")
    if (
        not isinstance(targets, dict)
        or not isinstance(default, str)
        or default not in targets
    ):
        raise ValueError("default_target must name an entry in targets")
    soc = default if soc_model is None else soc_model
    if soc not in targets:
        raise ValueError(f"No configuration for {soc!r}; choose from {sorted(targets)}")
    target = targets[soc]
    if not isinstance(target, dict) or target.keys() - {*sections, "variants"}:
        raise ValueError(f"Invalid target settings for {soc}")
    variants = target.get("variants", {})
    if not isinstance(variants, dict):
        raise ValueError(f"{soc}.variants must be an object")
    layers = [data, target]
    if variant is not None:
        if variant not in variants:
            raise ValueError(
                f"Unknown variant {variant!r} for {soc}; available: {sorted(variants)}"
            )
        overrides = variants[variant]
        if not isinstance(overrides, dict) or overrides.keys() - set(sections):
            raise ValueError(f"Invalid variant settings for {soc}.{variant}")
        layers.append(overrides)
    selected = {section: {} for section in sections}
    for layer in layers:
        for section in sections:
            values = layer.get(section, {})
            if not isinstance(values, dict):
                raise ValueError(f"{section} settings must be an object")
            _merge(selected[section], deepcopy(values))
    model = selected["model"]
    if "target" in model or "version" in model:
        raise ValueError(
            "Set the schema version at the top level and the SoC in targets"
        )
    model.update(version=1, target={"soc_model": soc})
    return selected


def load_profile(path, *, relative_paths=(), sources=None):
    """Load one local profile, resolving each explicit path at its declaring file."""
    path = Path(path).resolve()
    profiles = {}
    while True:
        if path in profiles:
            chain = " -> ".join(str(p) for p in (*profiles, path))
            raise ValueError(f"Circular profile inheritance: {chain}")
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}: {error}") from error
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a JSON profile object")
        for key in relative_paths:
            if key in data and data[key] is not None:
                value = data[key]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{path}: {key} must name a path")
                data[key] = str((path.parent / value).resolve())
        profiles[path] = data
        if "extends" not in data:
            break
        parent = data.pop("extends")
        if not isinstance(parent, str) or not parent.strip():
            raise ValueError(f"{path}: extends must name a parent JSON profile")
        path = (path.parent / parent).resolve()

    merged = {}
    for data in reversed(profiles.values()):
        _merge(merged, data)
    if sources is not None:
        sources.extend(profiles)
    return merged
