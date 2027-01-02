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
from benchmark_config import base_optimizer_params, function_properties, get_benchmark_configs, prepare_objective
from benchmark_functions import move_function
from optimizers import NevergradOptimizer
from ranking import report
from reporting import ConsoleLogger
from safe_wrappers import safe_scalar_func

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

def count_calls(func):
    """Wrap a function so that .calls holds how often it was called."""
    def counted(x):
        counted.calls += 1
        return func(x)
    counted.calls = 0
    return counted

def run_single_trial(config):
    """Runs a single optimization trial, with overflow safety tracking and error logging.

    With a "seed", the start position and the optimizer's own random choices are repeatable.
    """
    func_name_dim = config['func_name_dim']
    dim = config['dim']
    opt_name = config['opt_name']
    trial_num = config['trial_num']
    obj_func = config['obj_func']
    grad_func = config['grad_func']
    true_min_val = config['true_min_val']
    start_range = config['start_range']
    opt_class = config['opt_class']
    opt_params = config['opt_params']
    iterations = config['iterations']

    if config.get('seed') is not None:
        np.random.seed(config['seed'])
    start_pos = np.random.uniform(start_range[0], start_range[1], size=dim)
    final_pos = None  # Safe initialization

    try:
        with warnings.catch_warnings():
            set_trial_warning_filters(opt_class)

            counted_func = count_calls(obj_func)
            counted_grad = count_calls(grad_func) if grad_func is not None else None
            opt = opt_class(obj_func=counted_func, grad_func=counted_grad, **opt_params)
            start_time = time.time()
            history, _ = opt.optimize(start_pos, iterations)
            runtime = time.time() - start_time

            final_pos = history[-1][0] if isinstance(history[-1], tuple) else history[-1]

            # Underflow to zero is harmless; Michalewicz does it near its domain edges.
            with np.errstate(all='raise', under='ignore'):
                val_result = obj_func(final_pos)

            # Support optional (val, is_safe) return from wrapped functions
            if isinstance(val_result, tuple):
                final_val, was_safe = val_result
            else:
                final_val = val_result
                was_safe = np.isfinite(final_val)

            if not was_safe or not np.isfinite(final_val):
                raise ValueError("Non-finite or unsafe objective value encountered.")

            error = final_val - true_min_val

            return {
                "function_name": func_name_dim,
                "dim": dim,
                "optimizer": opt_name,
                "trial": trial_num,
                "final_val": final_val,
                "true_min_val": true_min_val,
                "error": error,
                "runtime_s": runtime,
                "iterations": iterations,
                "func_evals": counted_func.calls,
                "grad_evals": counted_grad.calls if counted_grad else 0,
                "status": "PASS"
            }

    except Exception as e:
        logger.error(f"Trial failed: {func_name_dim}, {opt_name}, trial {trial_num}: {e}", exc_info=True)
        return {
            "function_name": func_name_dim,
            "dim": dim,
            "optimizer": opt_name,
            "trial": trial_num,
            "final_val": "ERROR",
            "true_min_val": "ERROR",
            "error": str(e),
            "runtime_s": 0,
            "iterations": iterations,
            "status": "FAIL"
        }

def run_benchmark(optimizers_to_run=None, num_starts=10, num_workers=-1, output_filename=None, functions_to_run=None,
                  seed=0, move_functions=True):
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
            versions[i] = config['func'], config['grad']
            if moved:
                rng = np.random.default_rng(trial_seed(seed, func_name_dim, i))
                versions[i] = move_function(config['func'], config['grad'], config['true_min_pos'],
                                            config['start_range'], rng)[:2]

        for opt_name, opt_data in active_optimizers.items():
            if 'grad_func' in opt_data['class'].__init__.__code__.co_varnames and config['grad'] is None:
                continue

            for i in range(1, num_starts + 1):
                func, grad = versions[i]
                trial_configs.append({
                    "func_name_dim": func_name_dim,
                    "dim": config['dim'],
                    "opt_name": opt_name,
                    "trial_num": i,
                    "obj_func": prepare_objective(func, opt_data['class'], f"{func_name_dim}_{opt_name}"),
                    "grad_func": grad,
                    "true_min_val": config['true_min_val'],
                    "start_range": config['start_range'],
                    "opt_class": opt_data['class'],
                    "opt_params": opt_data['params'],
                    "iterations": opt_data.get('iterations'),
                    "seed": trial_seed(seed, func_name_dim, i)
                })

    logger.end_timer(start_time)

    if not trial_configs:
        logger.info("No trials to run based on the provided filters. Exiting.")
        return

    logger.info(f"Total trials to run: {len(trial_configs)}")

    logger.header("Running Benchmark")
    logger.info(f"Using {num_workers if num_workers > 0 else os.cpu_count()} CPU cores...")

    results = Parallel(n_jobs=num_workers)(
        delayed(run_single_trial)(cfg) for cfg in tqdm(trial_configs, desc="Overall Progress")
    )

    logger.header("Processing Results")
    start_time = logger.start_timer("Aggregating and saving results")

    results_df = pd.DataFrame([res for res in results if res is not None])

    results_dir = "benchmark_results"
    os.makedirs(results_dir, exist_ok=True)

    if output_filename is None:
        output_filename = f"benchmark_results_{int(time.time())}.csv"

    results_path = os.path.join(results_dir, output_filename)
    results_df.to_csv(results_path, index=False)

    logger.end_timer(start_time)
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
