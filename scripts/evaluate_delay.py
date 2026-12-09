"""Reproduce only the targeted known-delay compensation diagnostic."""
import argparse
from pathlib import Path

from pendulum_lab.delay_experiment import evaluate_delay

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=Path('results/full'))
    evaluate_delay(parser.parse_args().results)
