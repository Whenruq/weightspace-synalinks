"""A tiny MLP whose architecture and weights live in one JSON document.

The JSON document *is* the trainable variable: an agent (heuristic or LM)
reads it, proposes edits to it, and the sandbox evaluates the edited copy.
No gradient training anywhere.
"""
from __future__ import annotations

import copy
import json
import math
import os

import numpy as np

FORMAT = "weightspace-mlp/v1"
ACTIVATIONS = ("tanh", "sigmoid", "relu", "identity", "softmax")
MAX_LAYERS = 8
MAX_UNITS = 512
MAX_ABS_WEIGHT = 1e4

_TOP_KEYS = {"format", "input_dim", "output_dim", "layers"}
_LAYER_KEYS = {"units", "activation", "weights", "bias"}


class ConfigError(ValueError):
    """Raised when a network config is invalid or unsafe."""


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_config(config) -> dict:
    """Strict-schema validation. Anything unexpected is rejected, including
    extra keys (so a config can never smuggle code, paths, or callables)."""
    if not isinstance(config, dict):
        raise ConfigError("config must be a JSON object")
    extra = set(config) - _TOP_KEYS
    if extra:
        raise ConfigError(f"unexpected top-level keys: {sorted(extra)}")
    if config.get("format") != FORMAT:
        raise ConfigError(f"format must be {FORMAT!r}")
    for dim in ("input_dim", "output_dim"):
        v = config.get(dim)
        if not isinstance(v, int) or isinstance(v, bool) or not (1 <= v <= MAX_UNITS):
            raise ConfigError(f"{dim} must be an int in [1, {MAX_UNITS}]")
    layers = config.get("layers")
    if not isinstance(layers, list) or not (1 <= len(layers) <= MAX_LAYERS):
        raise ConfigError(f"layers must be a list of 1..{MAX_LAYERS} layers")

    fan_in = config["input_dim"]
    for i, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise ConfigError(f"layer {i} must be an object")
        extra = set(layer) - _LAYER_KEYS
        if extra:
            raise ConfigError(f"layer {i}: unexpected keys {sorted(extra)}")
        units = layer.get("units")
        if not isinstance(units, int) or isinstance(units, bool) or not (1 <= units <= MAX_UNITS):
            raise ConfigError(f"layer {i}: units must be an int in [1, {MAX_UNITS}]")
        if layer.get("activation") not in ACTIVATIONS:
            raise ConfigError(f"layer {i}: activation must be one of {ACTIVATIONS}")
        w, b = layer.get("weights"), layer.get("bias")
        if not isinstance(w, list) or len(w) != fan_in:
            raise ConfigError(f"layer {i}: weights must have {fan_in} rows")
        for row in w:
            if not isinstance(row, list) or len(row) != units:
                raise ConfigError(f"layer {i}: each weight row must have {units} entries")
            for v in row:
                if not _is_number(v) or abs(v) > MAX_ABS_WEIGHT:
                    raise ConfigError(f"layer {i}: weights must be finite numbers, |w| <= {MAX_ABS_WEIGHT}")
        if not isinstance(b, list) or len(b) != units or not all(
            _is_number(v) and abs(v) <= MAX_ABS_WEIGHT for v in b
        ):
            raise ConfigError(f"layer {i}: bias must be {units} finite numbers")
        fan_in = units
    if fan_in != config["output_dim"]:
        raise ConfigError("last layer units must equal output_dim")
    return config


def count_params(config) -> int:
    validate_config(config)
    return sum(len(l["weights"]) * l["units"] + l["units"] for l in config["layers"])


def config_hash(config) -> str:
    """Stable hash of architecture+weights; hosts cache rebuilds on it."""
    import hashlib
    validate_config(config)
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def initial_config(input_dim=2, hidden_units=8, output_dim=1, seed=0, scale=0.7,
                   hidden_layers=None, output_activation=None) -> dict:
    """Seeded initial config. hidden_layers=[16, 8] builds a deeper MLP;
    output_activation defaults to sigmoid (1 output) or softmax (>1)."""
    for name, v in (("input_dim", input_dim), ("output_dim", output_dim)):
        if not isinstance(v, int) or isinstance(v, bool) or not (1 <= v <= MAX_UNITS):
            raise ConfigError(f"{name} must be an int in [1, {MAX_UNITS}]")
    hidden = list(hidden_layers) if hidden_layers is not None else [hidden_units]
    if not hidden or len(hidden) > MAX_LAYERS - 1 or any(
            not isinstance(h, int) or isinstance(h, bool) or not (1 <= h <= MAX_UNITS)
            for h in hidden):
        raise ConfigError(f"hidden layers must be 1..{MAX_LAYERS - 1} ints in [1, {MAX_UNITS}]")
    if not _is_number(scale) or scale <= 0:
        raise ConfigError("scale must be a positive finite number")
    if output_activation is None:
        output_activation = "sigmoid" if output_dim == 1 else "softmax"
    if output_activation not in ACTIVATIONS:
        raise ConfigError(f"output_activation must be one of {ACTIVATIONS}")
    rng = np.random.default_rng(seed)
    dims = [input_dim] + hidden + [output_dim]
    acts = ["tanh"] * len(hidden) + [output_activation]
    layers = []
    for i in range(len(dims) - 1):
        w = rng.normal(0.0, scale / math.sqrt(dims[i]), size=(dims[i], dims[i + 1]))
        layers.append({
            "units": dims[i + 1],
            "activation": acts[i],
            "weights": [[float(v) for v in row] for row in w],
            "bias": [0.0] * dims[i + 1],
        })
    return validate_config({
        "format": FORMAT, "input_dim": input_dim,
        "output_dim": output_dim, "layers": layers,
    })


def _activate(name, z):
    if name == "tanh":
        return np.tanh(z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "softmax":
        e = np.exp(z - np.max(z, axis=-1, keepdims=True))
        return e / np.sum(e, axis=-1, keepdims=True)
    return z


class NeuralNetworkVariable:
    """The trainable variable: one validated JSON config, nothing else."""

    def __init__(self, config, max_params=None):
        self._config = validate_config(copy.deepcopy(config))
        if max_params is not None and count_params(self._config) > max_params:
            raise ConfigError(
                f"config has {count_params(self._config)} params > max_params={max_params}")
        self.max_params = max_params

    # -- config round-trip -------------------------------------------------
    def get_config(self) -> dict:
        return copy.deepcopy(self._config)

    @classmethod
    def from_config(cls, config, max_params=None):
        return cls(config, max_params=max_params)

    def to_json(self) -> str:
        return json.dumps(self._config)

    @classmethod
    def from_json(cls, text, max_params=None):
        if not isinstance(text, str):
            raise ConfigError("from_json expects a JSON string")
        try:
            data = json.loads(text)
        except ValueError as e:
            raise ConfigError(f"invalid JSON: {e}") from e
        return cls(data, max_params=max_params)

    def save(self, path):
        """Atomic save: write temp file in same dir, then replace."""
        import tempfile
        directory = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._config, f)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    @classmethod
    def load(cls, path, max_params=None):
        with open(path, encoding="utf-8") as f:
            try:
                data = json.load(f)
            except ValueError as e:
                raise ConfigError(f"invalid JSON in {path}: {e}") from e
        return cls(data, max_params=max_params)

    # -- inference ---------------------------------------------------------
    @property
    def num_params(self) -> int:
        return count_params(self._config)

    def _checked_X(self, X) -> np.ndarray:
        try:
            a = np.asarray(X, dtype=float)
        except (ValueError, TypeError) as e:
            raise ConfigError(f"X must be numeric: {e}") from e
        if a.ndim == 1:
            a = a.reshape(1, -1)
        if a.ndim != 2:
            raise ConfigError(f"X must be 1-D or 2-D, got {a.ndim}-D")
        if a.shape[0] == 0:
            raise ConfigError("X must contain at least one sample")
        if a.shape[1] != self._config["input_dim"]:
            raise ConfigError(f"expected {self._config['input_dim']} features, got {a.shape[1]}")
        if not np.all(np.isfinite(a)):
            raise ConfigError("X contains NaN or infinite values")
        return a

    def _checked_y(self, y, n: int) -> np.ndarray:
        try:
            a = np.asarray(y, dtype=float)
        except (ValueError, TypeError) as e:
            raise ConfigError(f"y must be numeric: {e}") from e
        out = self._config["output_dim"]
        if out == 1 and a.ndim == 1:
            a = a.reshape(-1, 1)
        if a.ndim != 2 or a.shape != (n, out):
            raise ConfigError(f"y must have shape ({n}, {out}), got {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ConfigError("y contains NaN or infinite values")
        return a

    def forward(self, X) -> np.ndarray:
        """Input contract: finite numeric (n, input_dim); a single 1-D
        sample is promoted. Output: finite (n, output_dim)."""
        a = self._checked_X(X)
        for layer in self._config["layers"]:
            a = _activate(layer["activation"],
                          a @ np.asarray(layer["weights"], dtype=float)
                          + np.asarray(layer["bias"], dtype=float))
        if not np.all(np.isfinite(a)):
            raise ConfigError("forward produced non-finite output (weights too large?)")
        return a

    def predict(self, X) -> np.ndarray:
        """Class indices for classification outputs (argmax; threshold for
        single sigmoid output)."""
        out = self.forward(X)
        if out.shape[1] == 1:
            return (out.ravel() >= 0.5).astype(int)
        return np.argmax(out, axis=1)

    def loss(self, X, y) -> float:
        a = self._checked_X(X)
        target = self._checked_y(y, a.shape[0])
        pred = self.forward(a)
        return float(np.mean((pred - target) ** 2))

    def accuracy(self, X, y) -> float:
        """Binary: y in {0,1}. Multiclass: y one-hot rows or class indices
        are both rejected unless one-hot, keeping one strict contract."""
        a = self._checked_X(X)
        target = self._checked_y(y, a.shape[0])
        if self._config["output_dim"] == 1:
            if not np.all(np.isin(target, (0.0, 1.0))):
                raise ConfigError("binary accuracy needs y in {0, 1}")
            return float(np.mean(self.predict(a) == target.ravel()))
        if not np.all(np.isin(target, (0.0, 1.0))) or not np.all(target.sum(axis=1) == 1):
            raise ConfigError("multiclass accuracy needs one-hot y rows")
        return float(np.mean(self.predict(a) == np.argmax(target, axis=1)))
