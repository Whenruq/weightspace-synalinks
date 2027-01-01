"""Weight-space optimizer: an editor agent rewrites the network JSON,
a sandbox evaluates each candidate under a hard evaluation budget.

Guarantees enforced here, not by the editor:
- budget: at most `budget` candidate evaluations, initial one included;
- max_params: candidates over the cap are rejected before evaluation;
- safety: every candidate passes strict config validation before evaluation;
- restore: the variable only ever holds the best config so far; a failed
  candidate is discarded and the variable is left exactly as it was;
- no validation leakage: `fit` only ever receives the training split, and
  the editor context contains train loss / budget / step only.
"""
from __future__ import annotations

import copy
import json

import numpy as np

from .network import ConfigError, NeuralNetworkVariable, count_params, validate_config

_EDIT_OPS = {"set_weight", "set_bias", "add_unit", "remove_unit",
             "add_layer", "set_activation", "scale_weights"}
MAX_OPS = 4096
_OP_KEYS = {
    "set_weight": {"op", "layer", "row", "col", "value"},
    "set_bias": {"op", "layer", "index", "value"},
    "add_unit": {"op", "layer", "incoming", "bias", "outgoing"},
    "remove_unit": {"op", "layer", "index"},
    "add_layer": {"op", "layer", "units", "activation"},
    "set_activation": {"op", "layer", "activation"},
    "scale_weights": {"op", "layer", "factor"},
}


def _index(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def apply_edit(config, edit) -> dict:
    """Apply an editor's JSON edit ops to a copy of config; validate result.

    Edit format (the same shape an LM is asked to emit):
      {"ops": [{"op": "set_weight", "layer": 0, "row": 1, "col": 2, "value": 0.31},
               {"op": "set_bias",   "layer": 0, "index": 2, "value": -0.1},
               {"op": "add_unit",   "layer": 0, "incoming": [...], "bias": 0.0,
                                    "outgoing": [...]}]}
    add_unit grows a hidden layer: `incoming` feeds the new unit from the
    previous layer, `outgoing` connects it to the next layer.
    """
    if not isinstance(edit, dict) or set(edit) != {"ops"} or not isinstance(edit["ops"], list):
        raise ConfigError("edit must be an object with a single 'ops' list")
    if not edit["ops"]:
        raise ConfigError("edit ops must not be empty (a no-op wastes an evaluation)")
    if len(edit["ops"]) > MAX_OPS:
        raise ConfigError(f"edit has {len(edit['ops'])} ops > MAX_OPS={MAX_OPS}")
    cfg = copy.deepcopy(config)
    layers = cfg["layers"]
    for op in edit["ops"]:
        if not isinstance(op, dict) or op.get("op") not in _EDIT_OPS:
            raise ConfigError(f"unknown edit op: {op!r}")
        if set(op) != _OP_KEYS[op["op"]]:
            raise ConfigError(f"{op['op']} keys must be exactly {sorted(_OP_KEYS[op['op']])}")
        li = op.get("layer")
        if not _index(li) or not (0 <= li < len(layers)):
            raise ConfigError(f"edit layer out of range: {li!r}")
        layer = layers[li]
        if op["op"] == "set_weight":
            r, c = op.get("row"), op.get("col")
            if not (_index(r) and _index(c)
                    and 0 <= r < len(layer["weights"]) and 0 <= c < layer["units"]):
                raise ConfigError("set_weight index out of range")
            layer["weights"][r][c] = op.get("value")
        elif op["op"] == "set_bias":
            i = op.get("index")
            if not (_index(i) and 0 <= i < layer["units"]):
                raise ConfigError("set_bias index out of range")
            layer["bias"][i] = op.get("value")
        elif op["op"] == "add_unit":
            if li == len(layers) - 1:
                raise ConfigError("add_unit cannot grow the output layer")
            incoming, outgoing = op.get("incoming"), op.get("outgoing")
            nxt = layers[li + 1]
            if not isinstance(incoming, list) or len(incoming) != len(layer["weights"]):
                raise ConfigError("add_unit incoming length must match previous fan-in")
            if not isinstance(outgoing, list) or len(outgoing) != nxt["units"]:
                raise ConfigError("add_unit outgoing length must match next layer units")
            for row, v in zip(layer["weights"], incoming):
                row.append(v)
            layer["bias"].append(op.get("bias"))
            layer["units"] += 1
            nxt["weights"].append(list(outgoing))
        elif op["op"] == "remove_unit":
            if li == len(layers) - 1:
                raise ConfigError("remove_unit cannot shrink the output layer")
            i = op.get("index")
            if not (_index(i) and 0 <= i < layer["units"]):
                raise ConfigError("remove_unit index out of range")
            if layer["units"] <= 1:
                raise ConfigError("remove_unit cannot empty a layer")
            for row in layer["weights"]:
                del row[i]
            del layer["bias"][i]
            layer["units"] -= 1
            del layers[li + 1]["weights"][i]
        elif op["op"] == "add_layer":
            # Function-preserving growth (Net2Net): insert an identity layer
            # after a hidden layer with matching width; behavior unchanged.
            if li == len(layers) - 1:
                raise ConfigError("add_layer cannot grow past the output layer")
            units, act = op.get("units"), op.get("activation")
            if units != layer["units"]:
                raise ConfigError("add_layer units must equal the previous layer width "
                                  "(identity initialization is function-preserving)")
            if act not in ("identity", "relu"):
                raise ConfigError("add_layer activation must be identity|relu "
                                  "for function-preserving growth")
            ident = [[1.0 if r == c else 0.0 for c in range(units)]
                     for r in range(units)]
            layers.insert(li + 1, {"units": units, "activation": act,
                                   "weights": ident, "bias": [0.0] * units})
        elif op["op"] == "set_activation":
            if op.get("activation") not in ("tanh", "sigmoid", "relu", "identity", "softmax"):
                raise ConfigError("set_activation: unknown activation")
            layer["activation"] = op["activation"]
        else:  # scale_weights
            factor = op.get("factor")
            if (not isinstance(factor, (int, float)) or isinstance(factor, bool)
                    or factor != factor or abs(factor) in (float("inf"),)
                    or not (0 < abs(factor) <= 10)):
                raise ConfigError("scale_weights factor must be finite, 0 < |f| <= 10")
            layer["weights"] = [[v * factor for v in row] for row in layer["weights"]]
            layer["bias"] = [v * factor for v in layer["bias"]]
    return validate_config(cfg)


class HeuristicEditor:
    """Deterministic stand-in for an LM editor.

    Reads the current config JSON and proposes explicit set_weight/set_bias
    ops: a (1+1)-ES style perturbation of every weight, sigma adapted by
    the optimizer's accept/reject feedback, plus an add_unit growth op
    after long stagnation. Seeded, so runs are reproducible.
    """

    def __init__(self, seed=0, sigma0=0.4, grow_after=30, max_hidden=16):
        self.rng = np.random.default_rng(seed)
        self.sigma = sigma0
        self.grow_after = grow_after
        self.max_hidden = max_hidden
        self._stagnant = 0
        self._grow_cooldown = 0

    def observe(self, accepted: bool):
        if accepted:
            self.sigma = min(self.sigma * 1.25, 1.0)
            self._stagnant = 0
        else:
            self.sigma = max(self.sigma * 0.88, 0.01)
            self._stagnant += 1
        if self._grow_cooldown:
            self._grow_cooldown -= 1

    def propose_edit(self, context) -> dict:
        cfg = context["config"]
        hidden = cfg["layers"][0]
        if (self._stagnant >= self.grow_after and not self._grow_cooldown
                and hidden["units"] < self.max_hidden and len(cfg["layers"]) > 1):
            self._stagnant = 0
            self._grow_cooldown = self.grow_after
            fan_in = len(hidden["weights"])
            return {"ops": [{
                "op": "add_unit", "layer": 0,
                "incoming": [float(v) for v in self.rng.normal(0, 0.7, fan_in)],
                "bias": 0.0,
                "outgoing": [0.0] * cfg["layers"][1]["units"],  # Net2Net: growth starts function-preserving
            }]}
        ops = []
        for li, layer in enumerate(cfg["layers"]):
            for r, row in enumerate(layer["weights"]):
                for c, v in enumerate(row):
                    ops.append({"op": "set_weight", "layer": li, "row": r, "col": c,
                                "value": float(v + self.rng.normal(0, self.sigma))})
            for i, v in enumerate(layer["bias"]):
                ops.append({"op": "set_bias", "layer": li, "index": i,
                            "value": float(v + self.rng.normal(0, self.sigma))})
        return {"ops": ops}


class LMEditor:
    """Adapter for a real language model. `complete` is any callable taking a
    prompt string and returning text; it must return one JSON edit object in
    the apply_edit format. No API is called by this package: wiring a model
    (and paying for it) is the caller's choice. Invalid LM output raises
    ConfigError and is treated by the optimizer as a rejected proposal.
    """

    def __init__(self, complete):
        self.complete = complete

    def observe(self, accepted: bool):
        pass

    def propose_edit(self, context) -> dict:
        prompt = (
            "You edit a neural network stored as JSON. Current train loss "
            f"{context['train_loss']:.6f}, evaluations left "
            f"{context['budget_remaining']}. Reply with ONE JSON object "
            '{"ops": [...]} using set_weight/set_bias/add_unit ops only.\n'
            + json.dumps(context["config"]))
        raw = self.complete(prompt)
        if not isinstance(raw, str):
            raise ConfigError("LM must return text")
        text = raw.strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text[4:] if text.lower().startswith("json") else text
            text = text.strip()
        try:
            edit = json.loads(text)
        except ValueError:
            start, end = text.find("{"), text.rfind("}")
            if start < 0 or end <= start:
                raise ConfigError("LM did not return a JSON edit")
            try:
                edit = json.loads(text[start:end + 1])
            except ValueError as e:
                raise ConfigError(f"LM did not return a JSON edit: {e}") from e
        if not isinstance(edit, dict) or "ops" not in edit:
            raise ConfigError("LM edit must be an object with an 'ops' list")
        return edit


class WeightSpaceOptimizer:
    def __init__(self, editor, max_params=256):
        self.editor = editor
        self.max_params = max_params
        self.history = []          # one entry per evaluation / rejection
        self.evaluations = 0

    @staticmethod
    def _diagnostics(config, X, y, worst=5):
        """Train-batch feedback for the editor: worst samples + activation
        stats, mirroring the subject's evaluate() returning worst samples.
        Train split only, by construction."""
        net = NeuralNetworkVariable(config)
        pred = net.forward(X)
        per_sample = np.mean((pred - y) ** 2, axis=1)
        order = np.argsort(per_sample)[::-1][:worst]
        return {
            "worst_samples": [
                {"x": [float(v) for v in X[i]],
                 "y": [float(v) for v in y[i]],
                 "pred": [float(v) for v in pred[i]],
                 "loss": float(per_sample[i])} for i in order],
            "pred_mean": float(pred.mean()), "pred_std": float(pred.std()),
            "params": count_params(config),
        }

    def fit(self, variable: NeuralNetworkVariable, X_train, y_train, budget: int):
        """Improve `variable` in place using only the training split.

        `budget` counts every candidate evaluation including the initial
        config. Returns the best train loss found. The variable is restored
        to (i.e. never leaves) the best-so-far config after every failure.
        """
        if not _index(budget) or budget < 1:
            raise ValueError("budget must be an int >= 1")
        probe = NeuralNetworkVariable(variable.get_config())
        X_checked = probe._checked_X(X_train)
        y_checked = probe._checked_y(y_train, X_checked.shape[0])
        if variable.num_params > self.max_params:
            raise ConfigError("initial config already exceeds max_params")
        self.history, self.evaluations = [], 0

        best_config = variable.get_config()
        best_loss = NeuralNetworkVariable(best_config).loss(X_checked, y_checked)
        self.evaluations += 1
        self.history.append({"step": 0, "kind": "initial", "train_loss": best_loss,
                             "params": count_params(best_config)})

        attempts = 0
        max_attempts = budget * 5 + 10  # invalid proposals cannot loop forever
        while self.evaluations < budget and attempts < max_attempts:
            attempts += 1
            context = {  # train-only: no validation data exists in this scope
                "config": copy.deepcopy(best_config),
                "train_loss": best_loss,
                "step": self.evaluations,
                "budget_remaining": budget - self.evaluations,
                "diagnostics": self._diagnostics(best_config, X_checked, y_checked),
            }
            try:
                candidate = apply_edit(best_config, self.editor.propose_edit(context))
            except Exception as e:  # editor crash = rejected proposal, never a fit crash
                if not isinstance(e, ConfigError):
                    e = ConfigError(f"editor failed: {type(e).__name__}: {e}")
                self.history.append({"step": attempts, "kind": "rejected_invalid",
                                     "reason": str(e)})
                self.editor.observe(False)
                continue
            if count_params(candidate) > self.max_params:
                self.history.append({"step": attempts, "kind": "rejected_max_params",
                                     "params": count_params(candidate)})
                self.editor.observe(False)
                continue
            loss = NeuralNetworkVariable(candidate).loss(X_checked, y_checked)  # sandbox copy
            self.evaluations += 1
            if loss < best_loss - 1e-9:
                best_config, best_loss = candidate, loss
                kind = "accepted"
            else:
                kind = "rejected_worse"  # variable untouched: restore by construction
            self.history.append({"step": self.evaluations, "kind": kind,
                                 "train_loss": loss, "best_train_loss": best_loss,
                                 "params": count_params(candidate)})
            self.editor.observe(kind == "accepted")

        variable._config = validate_config(best_config)
        return best_loss
