# Results: zero-evaluation vs budgeted weight-space editing

Seeds [0, 1, 2, 3, 4], hidden units 8 (initial), max_params 256, heuristic editor (deterministic, no LM called). Budget counts every candidate evaluation including the initial config. Validation is measured only after optimization and never reaches the editor or the accept/reject decision.

| task | budget | train loss | train acc | val loss | val acc | params |
|---|---|---|---|---|---|---|
| xor | 0 (zero-eval) | 0.2519 | 0.450 | 0.2517 | 0.583 | 33 |
| xor | 50 | 0.1970 | 0.850 | 0.2007 | 0.805 | 33 |
| xor | 200 | 0.0956 | 1.000 | 0.1048 | 0.987 | 33 |
| moons | 0 (zero-eval) | 0.2391 | 0.606 | 0.2402 | 0.600 | 33 |
| moons | 50 | 0.0864 | 0.880 | 0.0855 | 0.884 | 33 |
| moons | 200 | 0.0631 | 0.917 | 0.0634 | 0.918 | 33 |

Means over the 5 seeds above. Reproduce: `python3 experiments/run_experiment.py` (rewrites this file).
