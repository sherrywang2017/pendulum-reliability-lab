"""Design/mining/evaluation separation and complete machine-readable evidence."""
from dataclasses import asdict, replace
import csv
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np

from .controllers import Controller
from .model import Plant
from .simulation import Scenario, simulate
from .value_iteration import Grid, train


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def design(seed=20261209, quick=False):
    """Freeze draws in memory before any policy is trained; no new gate needed."""
    mining_rng, eval_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    mining, holdout = [], []
    for i in range(16 if quick else 48):
        p = Plant(mass=float(mining_rng.uniform(0.55, 1.65)), length=float(mining_rng.uniform(0.30, 0.75)), damping=float(mining_rng.uniform(0.03, 0.30)))
        mining.append(Scenario(name=f"mine-{i:03d}", plant=p, seed=seed+i))
    for i in range(16 if quick else 80):
        p = Plant(mass=float(eval_rng.uniform(0.55, 1.65)), length=float(eval_rng.uniform(0.30, 0.75)), damping=float(eval_rng.uniform(0.03, 0.30)))
        x = (float(eval_rng.uniform(-np.pi, np.pi)), float(eval_rng.uniform(-3, 3)))
        holdout.append(Scenario(name=f"holdout-{i:03d}", plant=p, initial=x, seed=seed+1000+i))
    return mining, holdout


def severity(row):
    # Rank failed rollouts first; then final-second RMS and undiscounted cost.
    return (not row["success"], row["terminal_rms_rad"], row["quadratic_cost"])


def select_models(mining, rows, count=3):
    by_name = {s.name: s for s in mining}
    selected = [Plant()]
    names = []
    for row in sorted(rows, key=severity, reverse=True):
        candidate = by_name[row["scenario"]].plant
        vector = np.array([candidate.mass, candidate.length/0.5, candidate.damping/0.1])
        distance = [np.linalg.norm(vector-np.array([p.mass, p.length/0.5, p.damping/0.1])) for p in selected]
        if min(distance) > 0.3:
            selected.append(candidate); names.append(row["scenario"])
        if len(selected) == count+1:
            break
    return selected, names


def evaluate(factories, scenarios, duration=10., dt=0.02):
    rows, traces = [], {}
    for name, factory in factories.items():
        print(f"  evaluating {name}: {len(scenarios)} cases", flush=True)
        controller = factory()
        for scenario in scenarios:
            trajectory = simulate(controller, scenario, duration, dt)
            rows.append({"controller": name, "scenario": scenario.name, **trajectory["metrics"]})
            traces[(name, scenario.name)] = trajectory
    return rows, traces


def wilson(successes, n):
    z = 1.96; p = successes/n
    c = (p+z*z/(2*n))/(1+z*z/n)
    w = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(c-w), float(c+w)]


def aggregate(rows):
    groups = {}
    for name in dict.fromkeys(r["controller"] for r in rows):
        group = [r for r in rows if r["controller"] == name]
        successes = [r for r in group if r["success"]]
        groups[name] = {
            "n": len(group), "successes": len(successes), "success_rate": len(successes)/len(group),
            "wilson_95": wilson(len(successes), len(group)),
            "median_settling_success_only_s": float(np.median([r["settling_time_s"] for r in successes])) if successes else None,
            "mean_cost_all": float(np.mean([r["quadratic_cost"] for r in group])),
            "mean_effort_all": float(np.mean([r["effort_nm2_s"] for r in group])),
            "mean_torque_variation_all": float(np.mean([r["torque_variation_nm"] for r in group])),
            "mean_terminal_rms_all": float(np.mean([r["terminal_rms_rad"] for r in group])),
        }
    return groups


def paired_difference(rows, first="nominal_vi", second="mined_robust_vi"):
    a = {r["scenario"]: r for r in rows if r["controller"] == first}
    b = {r["scenario"]: r for r in rows if r["controller"] == second}
    names = sorted(a.keys() & b.keys())
    differences = np.array([int(b[n]["success"])-int(a[n]["success"]) for n in names])
    boot = np.random.default_rng(9173).choice(differences, size=(5000, len(differences))).mean(axis=1)
    rescued, regressed = int(np.sum(differences == 1)), int(np.sum(differences == -1))
    discordant = rescued+regressed
    # Exact two-sided McNemar/binomial test: bootstrap alone can look optimistic
    # when only a few paired outcomes differ.
    p_exact = min(1., 2*sum(math.comb(discordant, k) for k in range(min(rescued, regressed)+1))/2**discordant) if discordant else 1.
    return {"first": first, "second": second, "delta_success_rate": float(differences.mean()),
            "paired_bootstrap_95": list(map(float, np.quantile(boot, [0.025, 0.975]))),
            "rescued": rescued, "regressed": regressed, "mcnemar_exact_two_sided_p": p_exact}


def operational_cases():
    cases = [Scenario()]
    for delay in (1, 2, 4, 6):
        cases.append(Scenario(name=f"delay-{delay*20}ms", delay_steps=delay))
    cases.extend([
        Scenario(name="sensor-noise", noise_theta=0.02, noise_omega=0.08, seed=120),
        Scenario(name="push", pulse_torque=3.),
        Scenario(name="weak-actuator", actuator_scale=0.65),
        Scenario(name="combined", plant=Plant(1.3, 0.6, 0.18), delay_steps=2,
                 noise_theta=0.02, noise_omega=0.08, pulse_torque=2., seed=121),
        Scenario(name="outside-speed-grid", initial=(0., 11.)),
    ])
    return cases


def run_campaign(out, quick=False, seed=20261209):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out/"policies").mkdir(exist_ok=True); (out/"traces").mkdir(exist_ok=True)
    mining, holdout = design(seed, quick)
    grid = Grid(angles=48, velocities=49, actions=13) if quick else Grid()
    # Same random cases across controllers; holdout never enters model selection.
    write_json(out/"experiment_design.json", {"seed": seed, "quick": quick, "grid": asdict(grid),
               "mining": [s.to_dict() for s in mining], "holdout": [s.to_dict() for s in holdout],
               "operational": [s.to_dict() for s in operational_cases()]})
    print("Training nominal quadratic VI", flush=True)
    nominal = train(grid)
    nominal.save(out/"policies/nominal.npz")
    mine_rows, _ = evaluate({"nominal_vi": lambda: Controller("value", nominal)}, mining)
    write_csv(out/"mining.csv", mine_rows)
    ensemble, selected = select_models(mining, mine_rows)
    write_json(out/"selected_counterexamples.json", {"scenarios": selected, "models": [asdict(p) for p in ensemble],
               "ranking": "failed first, terminal RMS descending, cost descending; model distance >0.3"})
    print(f"Training min-max VI from {len(ensemble)} models: {selected}", flush=True)
    robust = train(grid, ensemble)
    robust.save(out/"policies/mined_robust.npz")
    # Equal-sized, predefined ensemble is an ablation of failure-based selection.
    corners = [Plant(), Plant(0.55, 0.30, 0.03), Plant(1.65, 0.75, 0.30), Plant(1.65, 0.30, 0.30)]
    fixed = train(grid, corners)
    fixed.save(out/"policies/fixed_robust.npz")
    minimum_time = train(grid, mode="min_time")
    minimum_time.save(out/"policies/min_time.npz")
    factories = {
        "energy_lqr": lambda: Controller("energy"),
        "nominal_vi": lambda: Controller("value", nominal),
        "fixed_robust_vi": lambda: Controller("value", fixed),
        "mined_robust_vi": lambda: Controller("value", robust),
        "min_time_vi": lambda: Controller("value", minimum_time),
    }
    print("Evaluating untouched model/initial-state holdout", flush=True)
    rows, traces = evaluate(factories, holdout)
    write_csv(out/"holdout.csv", rows)
    operational_rows, operational_traces = evaluate(factories, operational_cases())
    write_csv(out/"operational.csv", operational_rows)
    # Remove local LQR without changing the trained V: a meaningful ablation.
    ablation_rows, _ = evaluate({"nominal_vi_no_lqr": lambda: Controller("value", nominal, local=False),
                                  "mined_robust_vi_no_lqr": lambda: Controller("value", robust, local=False)}, holdout[:16])
    write_csv(out/"local_stabilizer_ablation.csv", ablation_rows)
    # Atlas is diagnostic only, not additional evidence used to retune policies.
    n_axis = 5 if quick else 9
    atlas_cases = [Scenario(name=f"atlas-{i}-{j}", plant=Plant(float(m), float(l), 0.1))
                   for i, m in enumerate(np.linspace(0.55, 1.65, n_axis))
                   for j, l in enumerate(np.linspace(0.30, 0.75, n_axis))]
    atlas_rows, _ = evaluate({k: factories[k] for k in ("energy_lqr", "nominal_vi", "mined_robust_vi")}, atlas_cases)
    write_csv(out/"atlas.csv", [{**r, "mass_kg": s.plant.mass, "length_m": s.plant.length}
                               for r in atlas_rows for s in atlas_cases if s.name == r["scenario"]])
    a = {r["scenario"]: r for r in rows if r["controller"] == "nominal_vi"}
    b = {r["scenario"]: r for r in rows if r["controller"] == "mined_robust_vi"}
    # Select a demonstration only AFTER evaluation; report that it is selected.
    demo = max(a, key=lambda n: (int(b[n]["success"])-int(a[n]["success"]), a[n]["terminal_rms_rad"]-b[n]["terminal_rms_rad"]))
    demo_scenario = next(s for s in holdout if s.name == demo)
    demo_data = {}
    for name in factories:
        for case, tr in (("nominal", operational_traces[(name, "nominal")]), ("selected_holdout", traces[(name, demo)])):
            key = f"{name}__{case}"
            trace_rows = [{"time_s": float(t), "theta_rad": float(x[0]), "omega_rad_s": float(x[1]),
                           "command_nm": float(tr["command"][min(i, len(tr["command"])-1)]),
                           "applied_nm": float(tr["applied"][min(i, len(tr["applied"])-1)])}
                          for i, (t, x) in enumerate(zip(tr["t"], tr["x"]))]
            # Final timestamp has no outgoing command; leave it blank in CSV.
            trace_rows[-1]["command_nm"] = ""; trace_rows[-1]["applied_nm"] = ""
            write_csv(out/"traces"/f"{key}.csv", trace_rows)
            demo_data[key] = {"t": tr["t"][::2].tolist(), "x": tr["x"][::2].tolist(), "metrics": tr["metrics"]}
    write_json(out/"demo_traces.json", demo_data)
    # Same observation at a fixed time; microbenchmark is explicitly machine dependent.
    timing = {}
    for name, factory in factories.items():
        timing[name] = simulate(factory(), measure_latency=True)["metrics"]
    summary = {
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.system(), "machine": platform.machine()},
        "seed": seed, "quick": quick, "dt_s": 0.02, "integration_substeps": 4, "duration_s": 10.,
        "training": {name: {k: v for k, v in p.statistics.items() if k != "residual_history"}
                     for name, p in (("nominal_vi", nominal), ("mined_robust_vi", robust), ("fixed_robust_vi", fixed), ("min_time_vi", minimum_time))},
        "holdout": aggregate(rows), "paired": paired_difference(rows),
        "operational": aggregate(operational_rows), "local_stabilizer_ablation": aggregate(ablation_rows),
        "action_timing_nominal_trajectory": timing,
        "selected_demo": {"selection": "post-hoc best rescue, then largest terminal RMS improvement", "scenario": demo_scenario.to_dict()},
    }
    write_json(out/"summary.json", summary)
    from .report import render_report
    render_report(out, summary, demo_data)
    from .delay_experiment import evaluate_delay
    evaluate_delay(out)
    print(json.dumps(summary["paired"], indent=2), flush=True)
    return summary
