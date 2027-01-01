import copy, os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from weightspace import (ConfigError, FeatureLabelAdapter, HeuristicEditor,
                         LMEditor, NeuralNetworkVariable, WeightSpaceOptimizer,
                         apply_edit, config_hash, from_keras_network,
                         initial_config, to_keras_network)
from weightspace.tasks import blobs3_task, circles_task, sine_task, xor_task


class TestStrictIO(unittest.TestCase):
    def setUp(self):
        self.v = NeuralNetworkVariable(initial_config(seed=0))

    def test_forward_rejects_garbage(self):
        for bad in [5, [], [[float("nan"), 0]], [[float("inf"), 0]],
                    [["a", "b"]], np.zeros((2, 2, 2)), np.zeros((0, 2)),
                    [[1, 2, 3]]]:
            with self.assertRaises(ConfigError, msg=repr(bad)):
                self.v.forward(bad)

    def test_loss_accuracy_contract(self):
        with self.assertRaises(ConfigError):
            self.v.loss([[0, 0], [1, 1]], [0, 1, 1])
        with self.assertRaises(ConfigError):
            self.v.loss([[0, 0]], [float("nan")])
        with self.assertRaises(ConfigError):
            self.v.accuracy([[0, 0]], [2])

    def test_from_json_errors_are_config_errors(self):
        with self.assertRaises(ConfigError):
            NeuralNetworkVariable.from_json("{bad")
        with self.assertRaises(ConfigError):
            NeuralNetworkVariable.from_json(123)

    def test_initial_config_validation_and_deep(self):
        for kw in [dict(hidden_units=0), dict(scale=float("nan")),
                   dict(input_dim=True), dict(hidden_layers=[]),
                   dict(output_activation="gelu")]:
            with self.assertRaises(ConfigError, msg=str(kw)):
                initial_config(**kw)
        cfg = initial_config(input_dim=3, hidden_layers=[16, 8], output_dim=3, seed=1)
        net = NeuralNetworkVariable(cfg)
        out = net.forward(np.zeros((4, 3)))
        self.assertEqual(out.shape, (4, 3))
        self.assertTrue(np.allclose(out.sum(axis=1), 1.0))  # softmax
        self.assertEqual(len(config_hash(cfg)), 64)


class TestEditOpsV2(unittest.TestCase):
    def setUp(self):
        self.cfg = initial_config(seed=0, hidden_units=4)

    def test_strict_edit_schema(self):
        bad = [{"ops": []},
               {"ops": [{"op": "set_bias", "layer": True, "index": 0, "value": 1}]},
               {"ops": [{"op": "set_bias", "layer": 0, "index": 0, "value": 1, "x": 1}]},
               {"ops": [{"op": "set_bias", "layer": 0, "index": 0, "value": 1}] * 5000}]
        for edit in bad:
            with self.assertRaises(ConfigError):
                apply_edit(self.cfg, edit)

    def test_remove_add_layer_set_activation_scale(self):
        shrunk = apply_edit(self.cfg, {"ops": [{"op": "remove_unit", "layer": 0, "index": 1}]})
        self.assertEqual(shrunk["layers"][0]["units"], 3)
        NeuralNetworkVariable(shrunk).forward([[0, 0]])
        # add_layer identity is function-preserving
        before = NeuralNetworkVariable(self.cfg).forward([[0.3, -0.7]])
        grown = apply_edit(self.cfg, {"ops": [
            {"op": "add_layer", "layer": 0, "units": 4, "activation": "identity"}]})
        after = NeuralNetworkVariable(grown).forward([[0.3, -0.7]])
        self.assertTrue(np.allclose(before, after))
        with self.assertRaises(ConfigError):  # width mismatch breaks preservation
            apply_edit(self.cfg, {"ops": [
                {"op": "add_layer", "layer": 0, "units": 3, "activation": "identity"}]})
        scaled = apply_edit(self.cfg, {"ops": [
            {"op": "scale_weights", "layer": 0, "factor": 0.5},
            {"op": "set_activation", "layer": 0, "activation": "relu"}]})
        NeuralNetworkVariable(scaled).forward([[1, 1]])
        with self.assertRaises(ConfigError):
            apply_edit(self.cfg, {"ops": [
                {"op": "scale_weights", "layer": 0, "factor": float("inf")}]})

    def test_growth_is_function_preserving(self):
        before = NeuralNetworkVariable(self.cfg).forward([[0.2, 0.9]])
        grown = apply_edit(self.cfg, {"ops": [{"op": "add_unit", "layer": 0,
            "incoming": [0.5, -0.5], "bias": 0.1, "outgoing": [0.0]}]})
        after = NeuralNetworkVariable(grown).forward([[0.2, 0.9]])
        self.assertTrue(np.allclose(before, after))


class TestOptimizerHardening(unittest.TestCase):
    def test_budget_and_data_validation(self):
        X, y, _, _ = xor_task()
        for budget in [0, 2.5, True, "10"]:
            with self.assertRaises(ValueError):
                WeightSpaceOptimizer(HeuristicEditor()).fit(
                    NeuralNetworkVariable(initial_config()), X, y, budget=budget)
        with self.assertRaises(ConfigError):
            WeightSpaceOptimizer(HeuristicEditor()).fit(
                NeuralNetworkVariable(initial_config()),
                [[float("nan"), 0]], [0], budget=3)
        with self.assertRaises(ConfigError):
            WeightSpaceOptimizer(HeuristicEditor()).fit(
                NeuralNetworkVariable(initial_config()),
                np.zeros((0, 2)), [], budget=3)

    def test_editor_crash_is_rejected_proposal(self):
        class Boom:
            def propose_edit(self, ctx): raise RuntimeError("boom")
            def observe(self, accepted): pass
        X, y, _, _ = xor_task()
        var = NeuralNetworkVariable(initial_config(seed=0))
        before = var.to_json()
        opt = WeightSpaceOptimizer(Boom())
        opt.fit(var, X, y, budget=5)
        self.assertEqual(var.to_json(), before)
        self.assertTrue(any("editor failed" in h.get("reason", "")
                            for h in opt.history))

    def test_lm_output_extraction(self):
        ctx = {"config": initial_config(), "train_loss": 0.1, "budget_remaining": 5}
        for raw in ['```json\n{"ops": [{"op": "set_bias", "layer": 0, "index": 0, "value": 0.1}]}\n```',
                    'Here is my edit: {"ops": [{"op": "set_bias", "layer": 0, "index": 0, "value": 0.1}]} hope it helps']:
            edit = LMEditor(lambda p, r=raw: r).propose_edit(ctx)
            apply_edit(ctx["config"], edit)
        with self.assertRaises(ConfigError):
            LMEditor(lambda p: "no json here").propose_edit(ctx)

    def test_diagnostics_worst_samples_train_only(self):
        seen = []
        class Spy(HeuristicEditor):
            def propose_edit(self, ctx):
                seen.append(ctx["diagnostics"]); return super().propose_edit(ctx)
        X, y, _, _ = xor_task()
        WeightSpaceOptimizer(Spy(seed=1)).fit(
            NeuralNetworkVariable(initial_config(seed=0)), X, y, budget=6)
        self.assertTrue(seen and seen[0]["worst_samples"])
        for s in seen[0]["worst_samples"]:
            self.assertIn(list(s["x"]), [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])


class TestAdapterAndKerasBridge(unittest.TestCase):
    def test_adapter_round_trip_and_strictness(self):
        ad = FeatureLabelAdapter(
            [{"name": "age", "kind": "numeric"},
             {"name": "city", "kind": "categorical", "values": ["semarang", "jakarta"]}],
            labels=["approve", "reject"], numeric_range=(0, 120))
        self.assertEqual((ad.input_dim, ad.output_dim), (3, 2))
        self.assertEqual(ad.encode_record({"age": 30, "city": "jakarta"}), [30.0, 0.0, 1.0])
        for bad in [{"age": 30}, {"age": 30, "city": "solo"},
                    {"age": 999, "city": "jakarta"},
                    {"age": 30, "city": "jakarta", "extra": 1}]:
            with self.assertRaises(ConfigError):
                ad.encode_record(bad)
        self.assertEqual(ad.encode_label("reject"), [0.0, 1.0])
        self.assertEqual(ad.decode_output([0.2, 0.8])["label"], "reject")
        with self.assertRaises(ConfigError):
            ad.decode_output([0.5])

    def test_keras_bridge_round_trip_and_safe_mode(self):
        cfg = initial_config(input_dim=3, hidden_layers=[8, 4], output_dim=2, seed=3)
        var = to_keras_network(cfg, description="demo")
        self.assertEqual(from_keras_network(var), cfg)
        evil = copy.deepcopy(var)
        evil["architecture"]["config"]["layers"][1]["class_name"] = "Lambda"
        with self.assertRaises(ConfigError):
            from_keras_network(evil)
        stray = copy.deepcopy(var); stray["weights"]["dense_9/kernel"] = [[1]]
        with self.assertRaises(ConfigError):
            from_keras_network(stray)
        missing = copy.deepcopy(var); del missing["weights"]["dense_1/bias"]
        with self.assertRaises(ConfigError):
            from_keras_network(missing)


class TestComplexTasks(unittest.TestCase):
    def test_circles_blobs_sine_improve(self):
        X, y, Xv, yv = circles_task(seed=0)
        var = NeuralNetworkVariable(initial_config(seed=0, hidden_units=12))
        before = var.accuracy(Xv, yv)
        WeightSpaceOptimizer(HeuristicEditor(seed=0), max_params=512).fit(var, X, y, budget=300)
        self.assertGreater(var.accuracy(Xv, yv), before)

        X, y, Xv, yv = blobs3_task(seed=0)
        var = NeuralNetworkVariable(initial_config(
            input_dim=2, hidden_layers=[12], output_dim=3, seed=0))
        before = var.accuracy(Xv, yv)
        WeightSpaceOptimizer(HeuristicEditor(seed=0), max_params=512).fit(var, X, y, budget=300)
        self.assertGreater(var.accuracy(Xv, yv), 0.8)
        self.assertGreaterEqual(var.accuracy(Xv, yv), before)

        X, y, Xv, yv = sine_task(seed=0)
        var = NeuralNetworkVariable(initial_config(
            input_dim=1, hidden_layers=[12], output_dim=1, seed=0,
            output_activation="identity"))
        before = var.loss(Xv, yv)
        WeightSpaceOptimizer(HeuristicEditor(seed=0), max_params=512).fit(var, X, y, budget=300)
        self.assertLess(var.loss(Xv, yv), before)


if __name__ == "__main__":
    unittest.main()
