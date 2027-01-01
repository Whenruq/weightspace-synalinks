"""KerasNetwork bridge: architecture + weights-by-path JSON (subject 3.2/6).

The hackathon subject welcomes a pure-NumPy variant with from_keras/to_keras
converters. This module converts between our strict MLP config and the
KerasNetwork variable shape proposed in issue #390:

    {"architecture": <Keras Sequential config dict>,
     "weights": {"dense_1/kernel": [[...]], "dense_1/bias": [...]},
     "description": "what inputs/outputs mean"}

No keras import: conversion is dict-to-dict, so it runs anywhere and the
host can rebuild with keras.Model.from_config(architecture) in safe mode.
Validation mirrors subject 3.2: every weight path must match a layer
variable with the right shape, unknown paths are rejected, shapes must
still match input/output dims, and serialized code (Lambda layers,
callables, class names outside a small allowlist) is refused.
"""
from __future__ import annotations

import copy

from .network import ACTIVATIONS, ConfigError, validate_config

_ALLOWED_LAYER_CLASSES = {"InputLayer", "Dense"}
_KERAS_ACTIVATIONS = set(ACTIVATIONS) | {"linear"}


def to_keras_network(config, description="") -> dict:
    cfg = validate_config(copy.deepcopy(config))
    layers = [{"class_name": "InputLayer",
               "config": {"batch_shape": [None, cfg["input_dim"]], "name": "input"}}]
    weights = {}
    for i, layer in enumerate(cfg["layers"]):
        name = f"dense_{i + 1}"
        act = "linear" if layer["activation"] == "identity" else layer["activation"]
        layers.append({"class_name": "Dense", "config": {
            "name": name, "units": layer["units"], "activation": act,
            "use_bias": True}})
        weights[f"{name}/kernel"] = copy.deepcopy(layer["weights"])
        weights[f"{name}/bias"] = list(layer["bias"])
    return {
        "architecture": {"class_name": "Sequential",
                         "config": {"name": "weightspace_mlp", "layers": layers}},
        "weights": weights,
        "description": str(description),
    }


def from_keras_network(variable, max_params=None) -> dict:
    """Validate a KerasNetwork variable and return our strict MLP config."""
    if not isinstance(variable, dict) or set(variable) - {"architecture", "weights", "description"}:
        raise ConfigError("KerasNetwork must have architecture/weights[/description] only")
    arch, weights = variable.get("architecture"), variable.get("weights")
    if not isinstance(arch, dict) or arch.get("class_name") != "Sequential":
        raise ConfigError("architecture must be a Sequential config")
    layers_cfg = (arch.get("config") or {}).get("layers")
    if not isinstance(layers_cfg, list) or not layers_cfg:
        raise ConfigError("architecture.config.layers must be a non-empty list")
    if not isinstance(weights, dict):
        raise ConfigError("weights must be an object keyed by variable path")

    input_dim, dense = None, []
    for entry in layers_cfg:
        if not isinstance(entry, dict):
            raise ConfigError("layer entry must be an object")
        cls = entry.get("class_name")
        if cls not in _ALLOWED_LAYER_CLASSES:
            raise ConfigError(f"layer class {cls!r} refused (safe mode allowlist)")
        c = entry.get("config") or {}
        if cls == "InputLayer":
            shape = c.get("batch_shape") or c.get("batch_input_shape")
            if (not isinstance(shape, list) or len(shape) != 2
                    or not isinstance(shape[1], int)):
                raise ConfigError("InputLayer needs batch_shape [None, input_dim]")
            input_dim = shape[1]
        else:
            if c.get("use_bias", True) is not True:
                raise ConfigError("Dense without bias is not representable")
            act = c.get("activation", "linear")
            if act not in _KERAS_ACTIVATIONS:
                raise ConfigError(f"activation {act!r} not supported")
            dense.append({"name": c.get("name"), "units": c.get("units"),
                          "activation": "identity" if act == "linear" else act})
    if input_dim is None or not dense:
        raise ConfigError("need one InputLayer and at least one Dense layer")
    names = [d["name"] for d in dense]
    if len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ConfigError("Dense layer names must be unique non-empty strings")

    expected = {f"{n}/{kind}" for n in names for kind in ("kernel", "bias")}
    extra, missing = set(weights) - expected, expected - set(weights)
    if extra:
        raise ConfigError(f"weight paths matching nothing are rejected: {sorted(extra)}")
    if missing:
        raise ConfigError(f"missing weight paths: {sorted(missing)}")

    layers = []
    for d in dense:
        layers.append({"units": d["units"], "activation": d["activation"],
                       "weights": copy.deepcopy(weights[f"{d['name']}/kernel"]),
                       "bias": list(weights[f"{d['name']}/bias"])})
    cfg = validate_config({
        "format": "weightspace-mlp/v1", "input_dim": input_dim,
        "output_dim": dense[-1]["units"], "layers": layers})
    if max_params is not None:
        from .network import count_params
        if count_params(cfg) > max_params:
            raise ConfigError(f"config exceeds max_params={max_params}")
    return cfg
