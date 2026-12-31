# run_benchmark.py
import time
import os
import argparse
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
import logging
import warnings

# --- FIX: Ignore both Deprecation and Scipy's RuntimeWarnings ---
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
# -----------------------------------------------------------------

from benchmark_config import get_benchmark_configs
from reporting import ConsoleLogger

# Setup logging for fatal trial errors
logging.basicConfig(
    filename='benchmark_errors.log',
    level=logging.ERROR,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
file_logger = logging.getLogger(__name__)

def run_single_trial(config):
    """Runs a single optimization trial, with corrected status reporting."""
    func_name_dim, dim, opt_name, trial_num = config['func_name_dim'], config['dim'], config['opt_name'], config['trial_num']
    obj_func, grad_func, true_min_val, start_range = config['obj_func'], config['grad_func'], config['true_min_val'], config['start_range']
    opt_class, opt_params, iterations = config['opt_class'], config['opt_params'], config['iterations']

    start_pos = np.random.uniform(start_range[0], start_range[1], size=dim)
    # Initialize status as 'fail' by default
    final_pos, final_val, error, status, runtime = None, np.nan, np.nan, "fail", 0.0
    history = None

    try:
        opt = opt_class(obj_func=obj_func, grad_func=grad_func, **opt_params)

        start_time = time.time()
        history, _ = opt.optimize(start_pos, iterations)
        runtime = time.time() - start_time

        if history is not None and len(history) > 0:
            final_pos = history[-1][0] if isinstance(history[-1], tuple) else history[-1]
            final_val = obj_func(final_pos)

            if true_min_val is not None and np.isfinite(true_min_val):
                error = final_val - true_min_val
            else:
                error = np.nan

            # --- CRITICAL FIX: Set status to success ONLY after all calculations are done ---
            status = "success"
        else:
            # This 'else' block might now be redundant, but is harmless
            status = "fail"
            error = "Optimizer returned no history."

    except Exception as e:
        error_info = f"Trial failed: {func_name_dim}, {opt_name}, trial {trial_num}"
        file_logger.exception(error_info)
        error = str(e)
        final_val = np.nan
        # Status is already 'fail' by default, so no need to set it here

    return {
        "function_name": func_name_dim, "dim": dim, "optimizer": opt_name, "trial": trial_num,
        "final_val": final_val, "true_min_val": true_min_val, "error": error,
        "runtime_s": runtime, "iterations": iterations, "status": status
    }

def run_benchmark(optimizers_to_run=None, functions_to_run=None, num_starts=10, num_workers=-1, output_filename=None):
    """Orchestrates the full benchmark run based on provided arguments."""
    logger = ConsoleLogger()
    logger.header("Benchmark Initializing")

    start_time = logger.start_timer("Preparing benchmark trials")
    trial_configs = get_benchmark_configs(
        optimizers_to_run=optimizers_to_run,
        functions_to_run=functions_to_run
    )
    logger.end_timer(start_time)

    if not trial_configs:
        logger.info("No trials to run based on the provided filters. Exiting.")
        return

    all_runs = []
    for cfg in trial_configs:
        for i in range(1, num_starts + 1):
            run_cfg = cfg.copy()
            run_cfg['trial_num'] = i
            all_runs.append(run_cfg)

    logger.info(f"Total trials to run: {len(all_runs)}")
    logger.header("Running Benchmark")
    logger.info(f"Using {num_workers if num_workers > 0 else os.cpu_count()} CPU cores...")

    results = Parallel(n_jobs=num_workers)(
        delayed(run_single_trial)(cfg) for cfg in tqdm(all_runs, desc="Overall Progress")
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
    logger.header("Benchmark Complete")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the optimizer benchmark suite.")

    parser.add_argument('--function', nargs='+', help='Run only on the specified benchmark function(s).')
    parser.add_argument('--optimizer', nargs='+', help='Run only the specified optimizer(s).')
    parser.add_argument('--num-starts', type=int, default=1, help='The number of independent trials.')
    parser.add_argument('--num-workers', type=int, default=-1, help='The number of CPU cores to use.')
    parser.add_argument('--output', type=str, default=None, help='Specify a custom name for the output CSV file.')

    args = parser.parse_args()

    run_benchmark(
        optimizers_to_run=args.optimizer,
        functions_to_run=args.function,
        num_starts=args.num_starts,
        num_workers=args.num_workers,
        output_filename=args.output
    )
