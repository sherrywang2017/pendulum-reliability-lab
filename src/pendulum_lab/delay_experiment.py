"""A targeted diagnostic after identifying delay failures; no VI retraining."""
import argparse
import json
from pathlib import Path

from pendulum_lab.controllers import Controller, DelayPredictor
from pendulum_lab.experiments import write_csv, write_json
from pendulum_lab.model import Plant
from pendulum_lab.simulation import Scenario, simulate
from pendulum_lab.value_iteration import ValuePolicy


def evaluate_delay(out):
    out = Path(out)
    policy = ValuePolicy.load(out/'policies/mined_robust.npz')
    cases = [Scenario(name=f'nominal-delay-{d*20}ms', delay_steps=d) for d in (0, 1, 2, 4, 6, 8, 10)]
    cases += [Scenario(name=f'mismatch-delay-{d*20}ms', delay_steps=d, plant=Plant(1.3, .6, .18),
                       noise_theta=.02, noise_omega=.08, seed=410+d) for d in (0, 1, 2, 4, 6, 8, 10)]
    rows = []
    for case in cases:
        for name, c in [('uncompensated', Controller('value', policy)),
                        ('known_delay_predictor', DelayPredictor(Controller('value', policy), case.delay_steps))]:
            result = simulate(c, case)
            rows.append({'controller': name, 'scenario': case.name, 'delay_ms': case.delay_steps*20,
                         'model': 'nominal' if case.name.startswith('nominal') else 'mismatch+noise', **result['metrics']})
    write_csv(out/'delay_compensation.csv', rows)
    write_json(out/'delay_design.json', {'role': 'post-hoc targeted diagnostic; not an additional holdout',
               'assumptions': 'fixed known delay, nominal prediction model, measured state, zero initial command queue',
               'scenarios': [s.to_dict() for s in cases]})
    # Initializes a writable Matplotlib cache before importing pyplot.
    from . import report
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, model in zip(axes, ('nominal', 'mismatch+noise')):
        for name, color in [('uncompensated', '#4999dc'), ('known_delay_predictor', '#4fc9a7')]:
            selected = [r for r in rows if r['model'] == model and r['controller'] == name]
            ax.plot([r['delay_ms'] for r in selected], [r['terminal_rms_rad'] for r in selected], 'o-', color=color, label=name)
            for r in selected:
                if not r['success']:
                    ax.scatter([r['delay_ms']], [r['terminal_rms_rad']], marker='x', color='#d66565', s=100, zorder=5)
        ax.set(title=model, xlabel='Known fixed actuation delay (ms)', ylabel='Final-second angle RMS (rad)')
        ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.suptitle('Delay prediction diagnostic; red × = failure under full state criterion')
    fig.tight_layout()
    (out/'figures').mkdir(exist_ok=True)
    fig.savefig(out/'figures/delay_compensation.png', dpi=150, bbox_inches='tight', metadata={'Software': None})
    fig.savefig(out/'figures/delay_compensation.svg', bbox_inches='tight', metadata={'Creator': None})
    plt.close(fig)
    successes = {n: sum(r['success'] for r in rows if r['controller'] == n) for n in ('uncompensated', 'known_delay_predictor')}
    write_json(out/'delay_summary.json', {'successes_of_14': successes,
                                         'note': 'diagnostic selected after observing 80/120ms failures; no statistical generalization claim'})
    print(json.dumps(successes, indent=2))
    return rows
