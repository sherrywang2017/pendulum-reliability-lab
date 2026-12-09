import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Counterexample-guided pendulum reliability experiments")
    subs = parser.add_subparsers(dest="command", required=True)
    run = subs.add_parser("run", help="Train, mine counterexamples, evaluate and render an offline report")
    run.add_argument("--out", type=Path, default=Path("results/full"))
    run.add_argument("--quick", action="store_true", help="Smaller smoke experiment; not comparable to full results")
    run.add_argument("--seed", type=int, default=20261209)
    replay = subs.add_parser("replay", help="Replay one saved scenario with a saved policy")
    replay.add_argument("--policy", type=Path, required=True)
    replay.add_argument("--design", type=Path, required=True)
    replay.add_argument("--scenario", required=True)
    args = parser.parse_args()
    if args.command == "run":
        from .experiments import run_campaign
        run_campaign(args.out, args.quick, args.seed)
    else:
        import json
        from .controllers import Controller
        from .simulation import Scenario, simulate
        from .value_iteration import ValuePolicy
        design = json.loads(args.design.read_text(encoding="utf-8"))
        cases = [s for key in ("mining", "holdout", "operational") for s in design[key] if s["name"] == args.scenario]
        if len(cases) != 1:
            parser.error("Scenario name must identify exactly one saved case")
        result = simulate(Controller("value", ValuePolicy.load(args.policy)), Scenario.from_dict(cases[0]))
        print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
