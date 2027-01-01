"""Declarative feature <-> label adapter (hackathon subject section 6).

The subject flags feature/label translation as an open point: numeric fields
of an input data model become the feature vector and outputs are decoded
into a label enum or numeric fields. This adapter makes that contract
explicit and strict: schema order is fixed, unknown/missing fields are
errors (never silently dropped), categorical values are one-hot encoded
against a declared vocabulary, and decoding validates shape and finiteness.
"""
from __future__ import annotations

import math

from .network import ConfigError


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class FeatureLabelAdapter:
    """Translate between record dicts and network vectors.

    features: list of {"name": str, "kind": "numeric"} or
              {"name": str, "kind": "categorical", "values": [str, ...]}
    labels:   list of str for classification, or None for regression
              (single numeric output), or int n for multi-output regression.
    unknown_category: "error" (default) or "zeros".
    """

    def __init__(self, features, labels=None, unknown_category="error",
                 numeric_range=None):
        if not isinstance(features, list) or not features:
            raise ConfigError("features must be a non-empty list")
        if unknown_category not in ("error", "zeros"):
            raise ConfigError("unknown_category must be 'error' or 'zeros'")
        self.features, self.unknown_category = [], unknown_category
        seen = set()
        for f in features:
            if not isinstance(f, dict) or set(f) - {"name", "kind", "values"}:
                raise ConfigError(f"bad feature spec: {f!r}")
            name, kind = f.get("name"), f.get("kind")
            if not isinstance(name, str) or not name or name in seen:
                raise ConfigError(f"feature name missing/duplicate: {name!r}")
            seen.add(name)
            if kind == "numeric":
                if "values" in f:
                    raise ConfigError(f"numeric feature {name} must not declare values")
                self.features.append({"name": name, "kind": kind, "width": 1})
            elif kind == "categorical":
                values = f.get("values")
                if (not isinstance(values, list) or len(values) < 2
                        or len(set(values)) != len(values)
                        or not all(isinstance(v, str) for v in values)):
                    raise ConfigError(f"categorical feature {name} needs >=2 unique string values")
                self.features.append({"name": name, "kind": kind,
                                      "values": list(values), "width": len(values)})
            else:
                raise ConfigError(f"feature {name}: kind must be numeric|categorical")
        self.input_dim = sum(f["width"] for f in self.features)
        if numeric_range is not None:
            lo, hi = numeric_range
            if not (_finite(lo) and _finite(hi) and lo < hi):
                raise ConfigError("numeric_range must be finite (lo, hi) with lo < hi")
        self.numeric_range = numeric_range
        if labels is None:
            self.labels, self.output_dim, self.mode = None, 1, "regression"
        elif isinstance(labels, int) and not isinstance(labels, bool):
            if labels < 1:
                raise ConfigError("regression output count must be >= 1")
            self.labels, self.output_dim, self.mode = None, labels, "regression"
        elif (isinstance(labels, list) and len(labels) >= 2
              and len(set(labels)) == len(labels)
              and all(isinstance(v, str) for v in labels)):
            self.labels, self.output_dim, self.mode = list(labels), len(labels), "classification"
        else:
            raise ConfigError("labels must be None, an int, or >=2 unique strings")

    def encode_record(self, record) -> list:
        if not isinstance(record, dict):
            raise ConfigError("record must be an object")
        extra = set(record) - {f["name"] for f in self.features}
        if extra:
            raise ConfigError(f"unexpected fields: {sorted(extra)}")
        vec = []
        for f in self.features:
            if f["name"] not in record:
                raise ConfigError(f"missing field: {f['name']}")
            v = record[f["name"]]
            if f["kind"] == "numeric":
                if not _finite(v):
                    raise ConfigError(f"field {f['name']} must be a finite number")
                if self.numeric_range and not (self.numeric_range[0] <= v <= self.numeric_range[1]):
                    raise ConfigError(f"field {f['name']}={v} outside {self.numeric_range}")
                vec.append(float(v))
            else:
                one = [0.0] * f["width"]
                if v in f["values"]:
                    one[f["values"].index(v)] = 1.0
                elif self.unknown_category == "error":
                    raise ConfigError(f"field {f['name']}: unknown category {v!r}")
                vec.extend(one)
        return vec

    def encode_records(self, records) -> list:
        if not isinstance(records, (list, tuple)) or not records:
            raise ConfigError("records must be a non-empty list")
        return [self.encode_record(r) for r in records]

    def encode_label(self, label) -> list:
        if self.mode == "classification":
            if label not in self.labels:
                raise ConfigError(f"unknown label: {label!r}")
            one = [0.0] * self.output_dim
            one[self.labels.index(label)] = 1.0
            return one
        vals = label if isinstance(label, (list, tuple)) else [label]
        if len(vals) != self.output_dim or not all(_finite(v) for v in vals):
            raise ConfigError(f"regression label must be {self.output_dim} finite number(s)")
        return [float(v) for v in vals]

    def decode_output(self, vector) -> dict:
        vals = list(vector)
        if len(vals) != self.output_dim or not all(_finite(v) for v in vals):
            raise ConfigError(f"output must be {self.output_dim} finite numbers")
        if self.mode == "classification":
            best = max(range(len(vals)), key=lambda i: vals[i])
            return {"label": self.labels[best],
                    "scores": {self.labels[i]: float(vals[i]) for i in range(len(vals))}}
        return {"values": [float(v) for v in vals]}

    def description(self) -> str:
        feats = ", ".join(
            f"{f['name']}({'numeric' if f['kind'] == 'numeric' else '|'.join(f['values'])})"
            for f in self.features)
        out = ("label in {" + ", ".join(self.labels) + "}"
               if self.mode == "classification"
               else f"{self.output_dim} numeric value(s)")
        return f"inputs: {feats}; output: {out}"
