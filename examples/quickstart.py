"""Quickstart: budgeted weight-space editing on the XOR task.

Run from the repository root:  python3 examples/quickstart.py
No language model is called and no API key is needed; the deterministic
heuristic editor proposes the JSON edits.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from weightspace import (FeatureLabelAdapter, HeuristicEditor,
                         NeuralNetworkVariable, WeightSpaceOptimizer,
                         initial_config, to_keras_network)
from weightspace.tasks import xor_task


def main():
    X_tr, y_tr, X_va, y_va = xor_task(seed=0)
    var = NeuralNetworkVariable(initial_config(seed=0))
    print(f"zero-eval val acc: {var.accuracy(X_va, y_va):.3f}")

    opt = WeightSpaceOptimizer(HeuristicEditor(seed=1000), max_params=256)
    opt.fit(var, X_tr, y_tr, budget=200)
    print(f"after {opt.evaluations} evaluations: "
          f"train acc {var.accuracy(X_tr, y_tr):.3f}, "
          f"val acc {var.accuracy(X_va, y_va):.3f}, "
          f"params {var.num_params}")

    # The whole network is one JSON document.
    clone = NeuralNetworkVariable.from_json(var.to_json())
    assert clone.get_config() == var.get_config()
    print("JSON round-trip: exact")

    # Declarative feature/label translation.
    adapter = FeatureLabelAdapter(
        features=[{"name": "age", "kind": "numeric"},
                  {"name": "plan", "kind": "categorical",
                   "values": ["free", "pro", "team"]}],
        labels=["churn", "stay"])
    print("encoded record:", adapter.encode_record({"age": 0.5, "plan": "pro"}))
    print("decoded output:", adapter.decode_output([0.2, 0.8]))

    # Dict-level KerasNetwork shape (architecture + weights by path).
    # This does not import keras; a live rebuild inside SynaLinks is untested.
    variable = to_keras_network(var.get_config(),
                                 description="XOR MLP, inputs are two bits")
    print("KerasNetwork weight paths:", sorted(variable["weights"]))


if __name__ == "__main__":
    main()
