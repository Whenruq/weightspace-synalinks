"""Zero-evaluation vs budgeted weight-space optimization, real numbers only.

Usage: python3 experiments/run_experiment.py
Writes RESULTS.md next to the project root and prints the same table.
Validation data is touched only after optimization, for reporting.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from weightspace import (HeuristicEditor, NeuralNetworkVariable,
                         WeightSpaceOptimizer, initial_config)
from weightspace.tasks import moons_task, xor_task

SEEDS = [0, 1, 2, 3, 4]
BUDGETS = [0, 50, 200]  # 0 = zero-evaluation: initial weights as-is
TASKS = {"xor": xor_task, "moons": moons_task}


def run_one(task_fn, seed, budget):
    X_tr, y_tr, X_va, y_va = task_fn(seed=seed)
    var = NeuralNetworkVariable(initial_config(seed=seed))
    if budget > 0:
        opt = WeightSpaceOptimizer(HeuristicEditor(seed=1000 + seed), max_params=256)
        opt.fit(var, X_tr, y_tr, budget=budget)
        assert opt.evaluations == budget, (opt.evaluations, budget)
    return {
        "train_loss": var.loss(X_tr, y_tr), "train_acc": var.accuracy(X_tr, y_tr),
        "val_loss": var.loss(X_va, y_va), "val_acc": var.accuracy(X_va, y_va),
        "params": var.num_params,
    }


def main():
    lines = [
        "# Results: zero-evaluation vs budgeted weight-space editing",
        "",
        f"Seeds {SEEDS}, hidden units 8 (initial), max_params 256, heuristic editor "
        "(deterministic, no LM called). Budget counts every candidate evaluation "
        "including the initial config. Validation is measured only after "
        "optimization and never reaches the editor or the accept/reject decision.",
        "",
        "| task | budget | train loss | train acc | val loss | val acc | params |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, fn in TASKS.items():
        for budget in BUDGETS:
            rows = [run_one(fn, s, budget) for s in SEEDS]
            mean = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
            label = "0 (zero-eval)" if budget == 0 else str(budget)
            lines.append(
                f"| {name} | {label} | {mean['train_loss']:.4f} | {mean['train_acc']:.3f} "
                f"| {mean['val_loss']:.4f} | {mean['val_acc']:.3f} | {mean['params']:.0f} |")
            print(lines[-1])
    lines += ["", "Means over the 5 seeds above. Reproduce: "
              "`python3 experiments/run_experiment.py` (rewrites this file)."]
    out = os.path.join(os.path.dirname(__file__), "..", "RESULTS.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
