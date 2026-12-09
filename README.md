# Pendulum Reliability Lab

**Counterexample-guided robust control, failure atlases, and delay-aware execution for a torque-limited pendulum.**

[Live interactive report](https://sherrywang2017.github.io/pendulum-reliability-lab/) · [中文说明](README.zh-CN.md) · [Measured experiment report](docs/evidence/RESULTS.zh-CN.md) · [Methods](docs/METHODS.md) · [Portfolio guide](docs/PORTFOLIO.zh-CN.md)

An offline policy can work beautifully on its design model and fail on a slightly different plant. This project asks **which failures should enter the controller's uncertainty set, and which failures require an execution fix instead?**

The contribution is a small, inspectable engineering experiment: sample physical model errors, mine failure cases without looking at the holdout, select a compact model ensemble, solve a finite-model min-max Bellman problem, and inspect where it still fails. A separate command-queue predictor addresses known execution delay. Classical methods are attributed; this is not a claim of a new robust-control theorem.

![Holdout success and control cost](docs/evidence/figures/holdout.png)

## What the experiment found

Full run, seed `20261209`, **80 untouched paired parameter/initial-state cases**, 10 s each, ±3 N·m limit. All controllers share the same nominal local LQR, except explicitly labeled ablations.

| Controller | Successes | Success rate | Mean quadratic cost, all cases | Mean ∫u²dt |
| --- | ---: | ---: | ---: | ---: |
| Energy shaping + LQR | 63/80 | 78.75% | 163.53 | 12.85 |
| Nominal quadratic VI + LQR | 76/80 | 95.00% | 95.87 | 11.83 |
| Predefined four-model min-max VI + LQR | 71/80 | 88.75% | 101.29 | 18.30 |
| Failure-selected four-model min-max VI + LQR | 80/80 | 100.00% | 64.36 | 8.63 |
| Approximate minimum-time VI + LQR | 63/80 | 78.75% | 214.92 | 22.28 |

Success means remaining within **0.15 rad angle error and 0.3 rad/s angular speed for the final ≥1 s**. Passing through the upright position does not count. Cost is the undiscounted evaluation integral of `10e² + ω² + 0.1u²`; it differs from the discounted training objective.

The selected ensemble rescued 4 nominal failures, with 0 regressions. The paired exact McNemar p-value is **0.125**; the small success-count difference does **not** meet a conventional 5% significance threshold. The 80/80 success rate has a Wilson 95% interval of approximately **95.4–100%**, not a universal guarantee. The model-selection advantage and cost reduction are observations from this campaign; additional seeds are needed before generalizing them.

Two useful negative findings:

- Adding extreme models indiscriminately made the policy more conservative and performed worse than nominal VI here. The predefined ensemble is one deliberately simple comparator, not the best possible uncertainty set.
- Model robustness did not fix 80/120 ms actuation delay. In a subsequent **14-case targeted diagnostic**, a known-delay predictor improved successful outcomes from **8/14 to 12/14**. The two failures remain published; delay jitter and unknown delay are not solved.

![Failure atlas](docs/evidence/figures/failure_atlas.png)

## Run it

Python 3.10+; NumPy and Matplotlib. No GPU, notebook server, or Drake dependency is required for the main experiment.

```powershell
# Windows, from the repository root
powershell -ExecutionPolicy Bypass -File scripts/run.ps1 -Quick
# Full campaign, including the targeted delay diagnostic:
powershell -ExecutionPolicy Bypass -File scripts/run.ps1
```

Or use the same commands across platforms:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
python -m unittest discover -s tests -v
python -m pendulum_lab.cli run --quick --out results/quick
python -m pendulum_lab.cli run --out results/full
```

Open `results/full/index.html` directly in a browser. Its animation data are embedded, so the report works offline without a server. You can also use the [hosted GitHub Pages report](https://sherrywang2017.github.io/pendulum-reliability-lab/). The Pages workflow publishes the committed `docs/evidence` directory when those files change on `main`; it does not retrain policies or replace the published results with a quick run.

Replay one exact case using a saved policy:

```bash
python -m pendulum_lab.cli replay --policy results/full/policies/mined_robust.npz --design results/full/experiment_design.json --scenario holdout-003
python scripts/verify_integration.py --results results/full
python scripts/evaluate_delay.py --results results/full
```

`--quick` uses smaller grids and fewer cases. Its numbers must not be presented as the full experiment. Training finishes in seconds on the recorded machine; the full simulation campaign takes longer. See each policy's measured training time in `summary.json`.

## The loop

```text
Nominal physics + common local LQR
        ↓
Nominal fitted value iteration
        ↓
48 mining scenarios → rank failure severity → select 3 diverse physical models
        ↓
Nominal model + selected models → min-max fitted value iteration
        ↓
80 untouched paired scenarios → success, costs, uncertainty intervals
        ↓
Diagnostic failure atlas + local-stabilizer ablation + delay/noise/push tests
        ↓
Known-delay failure → command-queue state prediction → separate diagnostic
```

Mining and holdout draws use independent random streams and are saved before training. This is **one pass of sampled failure-guided model selection**, not formal counterexample-guided synthesis or an iterative convergence guarantee. The holdout is never used to tune a policy.

## Inspect the evidence

The committed [`docs/evidence`](docs/evidence) directory contains the measured run, saved policies, raw CSVs, exact scenario definitions, and generated figures. Fresh runs go under ignored `results/` so the displayed evidence is not silently overwritten.

| Artifact | Purpose |
| --- | --- |
| `experiment_design.json` | Exact mining, holdout, and operational cases |
| `mining.csv`, `selected_counterexamples.json` | Why these models were selected |
| `holdout.csv`, `summary.json` | Every paired outcome, costs, statistics, environment |
| `atlas.csv` | Mass/length failure map at down/rest |
| `local_stabilizer_ablation.csv` | Same V with the LQR stabilizer removed |
| `operational.csv` | Noise, delayed actuation, impulse, weakened actuator, out-of-grid state |
| `delay_compensation.csv`, `delay_design.json` | Known-delay prediction diagnostic and assumptions |
| `integration_check.json` | 4→8 RK4 substep refinement on 20 diagnostic controller/case pairs |
| `policies/*.npz`, `traces/*.csv` | Non-pickle policy exports and selected trajectory records |

## Structure and verification

```text
src/pendulum_lab/
  model.py                physics, vector/scalar RK4, continuous LQR
  value_iteration.py      periodic interpolation, nominal and min-max VI
  controllers.py          energy/LQR, shared switching, queue predictor
  simulation.py           sampling, delay, noise, disturbances, metrics
  experiments.py          mining, independent evaluation, paired statistics
  delay_experiment.py     targeted known-delay comparison
  report.py               scientific plots and self-contained replay
  cli.py                  run / replay
tests/                    physics, control, numerics, experiment separation
scripts/                  Windows runner and diagnostic commands
docs/                     methods, career framing, committed evidence
```

Local verification: **18 tests passed; 1 optional Drake comparison skipped** because Drake is unavailable in this Windows environment. The standard editable install, full campaign, saved-policy replay, and offline report interaction were exercised locally. Integration refinement changed **0/20** diagnostic classifications. These checks do not establish global stability.

GitHub Actions runs the checks and a quick experiment on Python 3.11/3.13; both jobs passed on the initial published commit. An optional manually triggered Linux Drake parity check is supplied but has not been run. The Drake check sets physical parameters explicitly and compares derivatives; it does not claim to reproduce the original Drake FVI trajectory.

## Scope and next experiments

The model is a point mass on a rigid massless rod, with ideal torque commands and viscous damping. The algorithm operates on a small 2D grid. Finite-ensemble min-max robustness, shared LQR switching, clipped velocity interpolation, and a fixed known delay all introduce limitations described in [METHODS.md](docs/METHODS.md).

Next useful experiments are independent multi-seed model selection, equal-budget random-ensemble comparisons, a coarse-to-fine parameter search near the failure boundary, unknown-delay/jitter handling, and a measured actuator model on real hardware. None is claimed as completed.

## Sources and lineage

This extends a personal coursework experiment comparing two Drake FVI cost functions. The public package is a new, independently runnable implementation; the original report, personal identifiers, and its external image paths are not distributed. See [provenance](docs/PROVENANCE.md).

- Russ Tedrake, [Underactuated Robotics: The Simple Pendulum](https://underactuated.mit.edu/pend.html), energy shaping and stabilization.
- [Drake PendulumPlant documentation](https://drake.mit.edu/pydrake/pydrake.examples.html), model equations and the optional numerical oracle.
- [Drake dynamic programming options](https://drake.mit.edu/doxygen_cxx/structdrake_1_1systems_1_1controllers_1_1_dynamic_programming_options.html), fitted VI and periodic state treatment.
- G. N. Iyengar, [Robust Dynamic Programming (2005)](https://pubsonline.informs.org/doi/abs/10.1287/moor.1040.0129), foundation for robust Bellman formulations. This implementation uses a finite deterministic model ensemble and does not inherit a continuous-plant guarantee from that paper.

MIT license for the new project code and generated project artifacts; third-party dependencies retain their own licenses.
