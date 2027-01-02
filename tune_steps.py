"""Chooses the "range_params" step sizes in benchmark_config.py.

Ranks several step sizes of one optimizer against each other. It uses its own seed, so the
minimums and start positions differ from those in a normal benchmark run:
    python tune_steps.py Adam
"""
import argparse

from benchmark_config import base_optimizer_params
from run_benchmark import run_benchmark

TUNING_SEED = 12345
STEP_PARAMS = {"GD": "learning_rate", "Adam": "learning_rate", "CMA-ES": "initial_sigma", "Adaptive": "step_size",
               "SmarterAdaptive": "step_size", "EvenSmarterAdaptive": "step_size"}
FRACTIONS = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]


def tune(name, num_starts, num_workers=-1):
    """Rank one optimizer's step sizes, each a fraction of the start range's width."""
    original = base_optimizer_params[name]
    variants = {f"{name} {fraction}": {**original, "range_params": {**original["range_params"], STEP_PARAMS[name]: fraction}}
                for fraction in FRACTIONS}
    base_optimizer_params.update(variants)
    try:
        run_benchmark(list(variants), num_starts=num_starts, num_workers=num_workers,
                      output_filename=f"tuning_{name}.csv", seed=TUNING_SEED)
    finally:
        for variant in variants:
            del base_optimizer_params[variant]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare step sizes for one optimizer.")
    parser.add_argument("optimizer", choices=STEP_PARAMS)
    parser.add_argument("--num-starts", type=int, default=3, help="The number of independent trials.")
    parser.add_argument("--num-workers", type=int, default=-1, help="The number of CPU cores to use.")
    args = parser.parse_args()
    tune(args.optimizer, args.num_starts, args.num_workers)
