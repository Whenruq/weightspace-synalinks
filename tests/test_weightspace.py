import copy
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from weightspace import (ConfigError, HeuristicEditor, LMEditor,
                         NeuralNetworkVariable, WeightSpaceOptimizer,
                         apply_edit, count_params, initial_config)
from weightspace.tasks import moons_task, xor_task


class TestConfig(unittest.TestCase):
    def test_json_round_trip(self):
        var = NeuralNetworkVariable(initial_config(seed=3))
        clone = NeuralNetworkVariable.from_json(var.to_json())
        self.assertEqual(var.get_config(), clone.get_config())
        X, *_ = xor_task()
        self.assertTrue((var.forward(X) == clone.forward(X)).all())

    def test_save_load_round_trip(self):
        var = NeuralNetworkVariable(initial_config(seed=4))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "net.json")
            var.save(path)
            self.assertEqual(var.get_config(),
                             NeuralNetworkVariable.load(path).get_config())

    def test_unsafe_configs_rejected(self):
        base = initial_config(seed=0)
        cases = []
        c = copy.deepcopy(base); c["code"] = "import os; os.system('x')"; cases.append(c)
        c = copy.deepcopy(base); c["layers"][0]["weights"][0][0] = float("nan"); cases.append(c)
        c = copy.deepcopy(base); c["layers"][0]["weights"][0][0] = "0.5"; cases.append(c)
        c = copy.deepcopy(base); c["layers"][0]["activation"] = "eval"; cases.append(c)
        c = copy.deepcopy(base); c["layers"][0]["weights"] = [[0.0]]; cases.append(c)
        c = copy.deepcopy(base); c["layers"][0]["units"] = 100000; cases.append(c)
        c = copy.deepcopy(base); c["format"] = "pickle"; cases.append(c)
        for cfg in cases:
            with self.assertRaises(ConfigError):
                NeuralNetworkVariable(cfg)

    def test_max_params_on_construction(self):
        with self.assertRaises(ConfigError):
            NeuralNetworkVariable(initial_config(seed=0), max_params=5)


class _FixedEditor:
    def __init__(self, edit):
        self.edit = edit
    def observe(self, accepted):
        pass
    def propose_edit(self, context):
        return copy.deepcopy(self.edit)


class TestOptimizerGuards(unittest.TestCase):
    def setUp(self):
        self.X, self.y, self.Xv, self.yv = moons_task(seed=0)

    def test_budget_is_enforced_exactly(self):
        var = NeuralNetworkVariable(initial_config(seed=0))
        opt = WeightSpaceOptimizer(HeuristicEditor(seed=1), max_params=256)
        opt.fit(var, self.X, self.y, budget=37)
        self.assertEqual(opt.evaluations, 37)
        with self.assertRaises(ValueError):
            opt.fit(var, self.X, self.y, budget=0)

    def test_failed_candidate_restores_variable(self):
        var = NeuralNetworkVariable(initial_config(seed=0))
        before = var.get_config()
        # Saturate every weight: valid config, terrible loss, must be discarded.
        ops = [{"op": "set_weight", "layer": li, "row": r, "col": c, "value": 500.0}
               for li, layer in enumerate(before["layers"])
               for r, row in enumerate(layer["weights"]) for c in range(len(row))]
        opt = WeightSpaceOptimizer(_FixedEditor({"ops": ops}), max_params=256)
        opt.fit(var, self.X, self.y, budget=6)
        self.assertEqual(var.get_config(), before)
        self.assertTrue(all(h["kind"] != "accepted" for h in opt.history[1:]))

    def test_max_params_candidate_rejected_without_evaluation(self):
        var = NeuralNetworkVariable(initial_config(seed=0, hidden_units=8))
        grow = {"ops": [{"op": "add_unit", "layer": 0,
                         "incoming": [0.1, -0.2], "bias": 0.0, "outgoing": [0.3]}]}
        cap = count_params(var.get_config())  # any growth exceeds the cap
        opt = WeightSpaceOptimizer(_FixedEditor(grow), max_params=cap)
        opt.fit(var, self.X, self.y, budget=5)
        self.assertEqual(opt.evaluations, 1)  # only the initial evaluation spent
        self.assertTrue(any(h["kind"] == "rejected_max_params" for h in opt.history))
        self.assertEqual(var.num_params, cap)

    def test_invalid_edit_rejected_without_evaluation(self):
        var = NeuralNetworkVariable(initial_config(seed=0))
        bad = {"ops": [{"op": "set_weight", "layer": 0, "row": 0, "col": 0,
                        "value": "__import__('os')"}]}
        opt = WeightSpaceOptimizer(_FixedEditor(bad), max_params=256)
        opt.fit(var, self.X, self.y, budget=5)
        self.assertEqual(opt.evaluations, 1)
        self.assertTrue(any(h["kind"] == "rejected_invalid" for h in opt.history))

    def test_no_validation_leakage_into_editor_context(self):
        seen = []

        class SpyEditor(HeuristicEditor):
            def propose_edit(self, context):
                seen.append(copy.deepcopy(context))
                return super().propose_edit(context)

        var = NeuralNetworkVariable(initial_config(seed=0))
        opt = WeightSpaceOptimizer(SpyEditor(seed=2), max_params=256)
        opt.fit(var, self.X, self.y, budget=12)  # validation split never passed in
        self.assertTrue(seen)
        for ctx in seen:
            self.assertEqual(set(ctx),
                             {"config", "train_loss", "step", "budget_remaining", "diagnostics"})
        for h in opt.history:
            self.assertNotIn("val_loss", h)
            self.assertNotIn("val_acc", h)

    def test_add_unit_edit_grows_and_validates(self):
        cfg = initial_config(seed=0, hidden_units=4)
        grown = apply_edit(cfg, {"ops": [{"op": "add_unit", "layer": 0,
                                          "incoming": [0.2, -0.1], "bias": 0.05,
                                          "outgoing": [0.4]}]})
        self.assertEqual(grown["layers"][0]["units"], 5)
        NeuralNetworkVariable(grown)  # must validate + run
        with self.assertRaises(ConfigError):
            apply_edit(cfg, {"ops": [{"op": "add_unit", "layer": 1,
                                      "incoming": [0.0] * 4, "bias": 0.0,
                                      "outgoing": [0.0]}]})  # output layer

    def test_lm_editor_interface_with_fake_model(self):
        # No API: a stub callable proves the LM seam and its JSON contract.
        edit = {"ops": [{"op": "set_bias", "layer": 1, "index": 0, "value": 0.25}]}
        import json as _json
        editor = LMEditor(lambda prompt: _json.dumps(edit))
        ctx = {"config": initial_config(seed=0), "train_loss": 0.2,
               "step": 1, "budget_remaining": 9}
        self.assertEqual(editor.propose_edit(ctx), edit)
        with self.assertRaises(ConfigError):
            LMEditor(lambda prompt: "sure! here is my edit:").propose_edit(ctx)

    def test_optimizer_improves_train_loss_on_xor(self):
        X, y, Xv, yv = xor_task(seed=0)
        var = NeuralNetworkVariable(initial_config(seed=0))
        before = var.loss(X, y)
        opt = WeightSpaceOptimizer(HeuristicEditor(seed=1000), max_params=256)
        after = opt.fit(var, X, y, budget=200)
        self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main()
