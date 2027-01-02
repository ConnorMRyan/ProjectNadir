# run_benchmark.py
import time
import os
import zlib
import argparse
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
import logging
import warnings
from nevergrad.common import errors as ng_errors
from benchmark_config import DEFAULT_DIMENSIONS, base_optimizer_params, function_properties, get_benchmark_configs, prepare_objective
from benchmark_functions import move_function
from optimizers import NevergradOptimizer
from ranking import SOLVED_ERROR, report
from reporting import ConsoleLogger

logging.basicConfig(
    filename='benchmark_errors.log',
    level=logging.ERROR,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def set_trial_warning_filters(opt_class):
    """Decide which warnings fail a trial."""
    # Numerical warnings (overflow, invalid value, ...) fail the trial.
    warnings.filterwarnings('error', category=RuntimeWarning)
    if issubclass(opt_class, NevergradOptimizer):
        # Nevergrad and the libraries it calls warn about their own internals, e.g. when
        # NGOpt's surrogate model overflows or a solver converges early, and recover.
        # The objective is still checked: an inf or NaN value fails the trial below.
        warnings.filterwarnings('ignore')
        warnings.filterwarnings('error', category=ng_errors.BadLossWarning)

def trial_seed(seed, func_name_dim, trial_num):
    """Seed for one trial. The optimizer is left out, so every optimizer gets the same problem."""
    return zlib.crc32(f"{seed}/{func_name_dim}/{trial_num}".encode())

class BudgetUsed(BaseException):
    """Stops an optimizer. Not an Exception, because some optimizers catch those and carry on."""

class Evaluations:
    """Counts function and gradient calls against one budget, and remembers the best point evaluated."""
    def __init__(self, func, grad, budget, solved_below=None):
        self._func, self._grad, self._solved_below = func, grad, solved_below
        self.budget = budget
        self.func_calls = self.grad_calls = 0
        self.best_val, self.best_pos = np.inf, None
        self.evals_to_solve = None
        self.grad = self._count_grad if grad is not None else None

    @property
    def left(self):
        return self.budget - self.func_calls - self.grad_calls

    def func(self, x):
        if self.left <= 0:
            raise BudgetUsed
        self.func_calls += 1
        val = self._func(x)
        if val < self.best_val:
            self.best_val, self.best_pos = val, np.array(x, dtype=float).ravel()
            if self.evals_to_solve is None and self._solved_below is not None and val <= self._solved_below:
                self.evals_to_solve = self.func_calls + self.grad_calls
        return val

    def _count_grad(self, x):
        if self.left <= 0:
            raise BudgetUsed
        self.grad_calls += 1
        return self._grad(x)

def run_single_trial(config):
    """Runs one trial and returns its row of the results file.

    The optimizer runs until it has used its budget. If it stops earlier, it starts again from
    a new random position, so that giving up early is not an advantage or a penalty. The trial is
    scored by the best point evaluated. With a "seed", the trial is repeatable.
    """
    true_min_val = config['true_min_val']
    score_func = config.get('score_func')
    row = {
        "function_name": config['func_name_dim'],
        "dim": config['dim'],
        "optimizer": config['opt_name'],
        "trial": config['trial_num'],
        "final_val": "ERROR",
        "true_min_val": true_min_val,
        "error": None,
        "runtime_s": 0,
        "budget": config['budget'],
        "func_evals": 0,
        "grad_evals": 0,
        "evals_to_solve": None,
        "restarts": 0,
        "status": "FAIL"
    }

    # The start positions have their own generator, so every optimizer restarts from the same ones.
    starts = np.random.default_rng(config.get('seed'))
    if config.get('seed') is not None:
        np.random.seed(config['seed'])
    # A noisy value can dip below the target by luck, so those functions get no evals_to_solve.
    evals = Evaluations(config['obj_func'], config['grad_func'], config['budget'],
                        None if score_func else true_min_val + SOLVED_ERROR)

    try:
        with warnings.catch_warnings():
            set_trial_warning_filters(config['opt_class'])
            start_time = time.time()
            runs = 0
            try:
                while evals.left > 0:
                    left = evals.left
                    runs += 1
                    start_pos = starts.uniform(*config['start_range'], size=config['dim'])
                    opt = config['opt_class'](obj_func=evals.func, grad_func=evals.grad, **config['opt_params'])
                    opt.optimize(start_pos, left)
                    if evals.left == left:
                        raise RuntimeError("The optimizer stopped without evaluating anything.")
            except BudgetUsed:
                pass
            row["runtime_s"] = time.time() - start_time

            if evals.best_pos is None or not np.isfinite(evals.best_val):
                raise ValueError("Non-finite or unsafe objective value encountered.")
            final_val = score_func(evals.best_pos) if score_func else evals.best_val

            row.update(final_val=final_val, error=final_val - true_min_val, func_evals=evals.func_calls,
                       grad_evals=evals.grad_calls, evals_to_solve=evals.evals_to_solve, restarts=runs - 1,
                       status="PASS")

    except Exception as e:
        logger.error(f"Trial failed: {row['function_name']}, {row['optimizer']}, trial {row['trial']}: {e}", exc_info=True)
        row.update(error=str(e), true_min_val="ERROR")
    return row

def run_benchmark(optimizers_to_run=None, num_starts=10, num_workers=-1, output_filename=None, functions_to_run=None,
                  seed=0, move_functions=True, dims_to_run=None):
    """Orchestrates the full benchmark run based on provided arguments."""
    logger = ConsoleLogger()
    logger.header("Benchmark Initializing")

    start_time = logger.start_timer("Preparing benchmark trials")
    trial_configs = []
    benchmark_configs = get_benchmark_configs()

    if optimizers_to_run:
        logger.info(f"Filtering to run only: {', '.join(optimizers_to_run)}")

    if functions_to_run:
        logger.info(f"Filtering to run only on: {', '.join(functions_to_run)}")

    for func_name_dim, config in benchmark_configs.items():
        # Keys are the function name plus its dimension, such as "Sphere_2D".
        if functions_to_run and func_name_dim.rsplit('_', 1)[0] not in functions_to_run:
            continue
        if dims_to_run and config['dim'] not in dims_to_run:
            continue
        props = function_properties[func_name_dim.rsplit('_', 1)[0]]
        moved = move_functions and config['movable']
        if moved and "same_when_moved" in props and not functions_to_run:
            continue

        all_optimizers = config['optimizers']
        active_optimizers = {k: v for k, v in all_optimizers.items()
                             if (k in optimizers_to_run if optimizers_to_run
                                 else "same_as" not in base_optimizer_params[k])}

        # One version of the function for each trial, shared by every optimizer.
        versions = {}
        for i in range(1, num_starts + 1):
            versions[i] = config['func'], config['grad'], config['score_func']
            if moved:
                def move(func, grad=None):
                    rng = np.random.default_rng([trial_seed(seed, func_name_dim, i), 1])
                    return move_function(func, grad, config['true_min_pos'], config['start_range'], rng)[:2]
                versions[i] = (*move(config['func'], config['grad']),
                               move(config['score_func'])[0] if config['score_func'] else None)

        for opt_name, opt_data in active_optimizers.items():
            if config['grad'] is None and not opt_data['class'].can_run_without_gradient(opt_data['params']):
                continue

            for i in range(1, num_starts + 1):
                func, grad, score_func = versions[i]
                trial_configs.append({
                    "func_name_dim": func_name_dim,
                    "dim": config['dim'],
                    "opt_name": opt_name,
                    "trial_num": i,
                    "obj_func": prepare_objective(func, opt_data['class'], f"{func_name_dim}_{opt_name}"),
                    "grad_func": grad,
                    "score_func": score_func,
                    "true_min_val": config['true_min_val'],
                    "start_range": config['start_range'],
                    "opt_class": opt_data['class'],
                    "opt_params": opt_data['params'],
                    "budget": opt_data['budget'],
                    "seed": trial_seed(seed, func_name_dim, i)
                })

    logger.end_timer(start_time)

    if not trial_configs:
        logger.info("No trials to run based on the provided filters. Exiting.")
        return

    logger.info(f"Total trials to run: {len(trial_configs)}")

    logger.header("Running Benchmark")
    logger.info(f"Using {num_workers if num_workers > 0 else os.cpu_count()} CPU cores...")

    results_dir = "benchmark_results"
    os.makedirs(results_dir, exist_ok=True)

    if output_filename is None:
        output_filename = f"benchmark_results_{int(time.time())}.csv"

    results_path = os.path.join(results_dir, output_filename)
    # Each trial is written as it finishes, so a run that is stopped keeps what it has.
    finished = Parallel(n_jobs=num_workers, return_as="generator_unordered")(
        delayed(run_single_trial)(cfg) for cfg in trial_configs
    )
    rows = []
    with open(results_path, "w", newline="") as file:
        for row in tqdm(finished, total=len(trial_configs), desc="Overall Progress"):
            pd.DataFrame([row]).to_csv(file, index=False, header=not rows)
            file.flush()
            rows.append(row)

    # Trials finish in any order, so put the complete file in a fixed one.
    order = {(c["func_name_dim"], c["opt_name"], c["trial_num"]): i for i, c in enumerate(trial_configs)}
    rows.sort(key=lambda row: order[row["function_name"], row["optimizer"], row["trial"]])
    pd.DataFrame(rows).to_csv(results_path, index=False)

    logger.success(f"Results successfully saved to {results_path}")

    logger.header("Ranking")
    report(results_path)
    logger.header("Benchmark Complete")


def add_benchmark_arguments(parser):
    """Adds the benchmark options, shared by this script and Main.py."""
    parser.add_argument('--optimizer', nargs='+', choices=list(base_optimizer_params), metavar='OPTIMIZER',
                        help='Run only the specified optimizer(s).')
    parser.add_argument('--function', nargs='+', choices=list(function_properties), metavar='FUNCTION',
                        help='Run only on the specified benchmark function(s), in every dimension.')
    parser.add_argument('--dim', nargs='+', type=int, choices=DEFAULT_DIMENSIONS, metavar='N',
                        help='Run only in the specified number(s) of dimensions.')
    parser.add_argument('--num-starts', type=int, default=1, help='The number of independent trials.')
    parser.add_argument('--seed', type=int, default=0,
                        help='Picks the start positions and where the minimums go. The same seed repeats a run.')
    parser.add_argument('--original-functions', action='store_true',
                        help='Leave every minimum where it is in the textbook function instead of moving it.')
    parser.add_argument('--num-workers', type=int, default=-1, help='The number of CPU cores to use.')
    parser.add_argument('--output', type=str, default=None, help='Specify a custom name for the output CSV file.')


def run_from_arguments(args):
    """Runs the benchmark with options parsed by add_benchmark_arguments."""
    run_benchmark(
        optimizers_to_run=args.optimizer,
        functions_to_run=args.function,
        dims_to_run=args.dim,
        num_starts=args.num_starts,
        num_workers=args.num_workers,
        output_filename=args.output,
        seed=args.seed,
        move_functions=not args.original_functions
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the optimizer benchmark suite.")
    add_benchmark_arguments(parser)
    run_from_arguments(parser.parse_args())
