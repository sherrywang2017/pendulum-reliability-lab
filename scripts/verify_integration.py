"""Check whether integration resolution changes a diagnostic sample's outcomes.

This is not a second holdout. Policies are not updated from these results.
Run from repository root after the full experiment.
"""
import argparse
import json
from pathlib import Path

from pendulum_lab.controllers import Controller
from pendulum_lab.experiments import write_json
from pendulum_lab.simulation import Scenario, simulate
from pendulum_lab.value_iteration import ValuePolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=Path('results/full'))
    args = parser.parse_args()
    design = json.loads((args.results/'experiment_design.json').read_text(encoding='utf-8'))
    cases = [Scenario.from_dict(s) for s in design['holdout'][::10]]
    cases += [Scenario(name='nominal'), Scenario(name='high-speed', initial=(0., 11.))]
    rows = []
    for name, file in [('nominal_vi', 'nominal.npz'), ('mined_robust_vi', 'mined_robust.npz')]:
        policy = ValuePolicy.load(args.results/'policies'/file)
        for case in cases:
            a = simulate(Controller('value', policy), case, substeps=4)
            b = simulate(Controller('value', policy), case, substeps=8)
            # Phase can diverge near switching surfaces; classify rather than demand exact traces.
            rows.append({'controller': name, 'scenario': case.name,
                         'success_4': a['metrics']['success'], 'success_8': b['metrics']['success'],
                         'terminal_rms_4': a['metrics']['terminal_rms_rad'],
                         'terminal_rms_8': b['metrics']['terminal_rms_rad']})
    result = {'interpretation': 'diagnostic integration refinement; same 20ms control sampling',
              'classification_changes': sum(r['success_4'] != r['success_8'] for r in rows), 'cases': rows}
    write_json(args.results/'integration_check.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
