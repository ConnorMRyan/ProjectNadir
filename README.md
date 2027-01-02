# ProjectNadir

[![Tests](https://github.com/ConnorMRyan/ProjectNadir/actions/workflows/tests.yml/badge.svg)](https://github.com/ConnorMRyan/ProjectNadir/actions/workflows/tests.yml)

ProjectNadir is a Python benchmark that runs 17 optimization algorithms on 19 classic test functions and records how close each one gets to the known minimum. It compares SciPy and Nevergrad methods with my own implementations of CMA-ES, gradient descent and an adaptive directional search.

**[Race five of the optimizers in your browser](https://connorryan.dev/nadir/)**, or read about [the bug that failed the benchmark's best optimizer](https://connorryan.dev/notes/benchmark/).

## Results

![Grid of 17 optimizers by 18 functions in 10 dimensions. Powell solves the most at 69%, then NGOpt at 57% and PSO at 39%.](docs/results-10d.png)

*How many of 10 random starts finished within 0.01 of the true minimum, in 10 dimensions. A dash means that the pair was skipped because the function has no gradient. Run on January 1, 2027, with `PSO` and `Adaptive` rerun on January 2 after their code changed.*

Powell's method came first in both sizes tested, solving 79% of its trials in 2 dimensions and 69% in 10. Some cautions when reading the chart:

- **The functions suit Powell.** It searches along one axis at a time, and many of these functions can be solved one axis at a time.
- **Budgets aren't equal.** Each optimizer gets a set number of iterations, and some evaluate the function many more times per iteration than others.
- **Settings matter.** Adam scores 0% because its step size of 0.001 is too small to travel far in 1,000 steps.
- **My adaptive methods don't win.** The best of them solved 21% in 2 dimensions and 8% in 10.

## Getting started

You need Python 3.11 or newer.

```bash
git clone https://github.com/ConnorMRyan/ProjectNadir.git
cd ProjectNadir
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead of the `source` line.

## Running the benchmark

Run every optimizer on every function, once each, using all CPU cores. This takes about 15 minutes on four cores:

```bash
python run_benchmark.py
```

Run only some optimizers, with three random starts for each function:

```bash
python run_benchmark.py --optimizer Adam L-BFGS-B --num-starts 3
```

Run only on some functions:

```bash
python run_benchmark.py --function Rastrigin Ackley
```

`python Main.py benchmark` does the same as `python run_benchmark.py` and takes the same options.

| Option | Default | Meaning |
|---|---|---|
| `--optimizer NAME [NAME ...]` | all | Run only these optimizers. Names are listed below and are case-sensitive. |
| `--function NAME [NAME ...]` | all | Run only on these functions, in every dimension. Names are listed below and are case-sensitive. |
| `--num-starts N` | 1 | Number of independent trials, each from a random start position. |
| `--num-workers N` | -1 | Number of CPU cores to use. -1 uses all of them. |
| `--output NAME` | `benchmark_results_<timestamp>.csv` | File name for the results, inside `benchmark_results/`. |

There is no option to filter by dimension. To do that, edit `DEFAULT_DIMENSIONS` in `benchmark_config.py`.

### Output

Each run writes one CSV file to `benchmark_results/`, with one row per trial:

- `function_name` (such as `Sphere_2D`), `dim`, `optimizer`, `trial` and `iterations` identify the trial.
- `final_val` is the value the optimizer reached, `true_min_val` is the target, and `error` is the difference.
- `runtime_s` is the time the optimizer took.
- `status` is `PASS` if the trial finished and `FAIL` if it crashed. For a failed trial, `error` holds the message. `PASS` does not mean that the optimizer found the minimum.

Tracebacks from failed trials go to `benchmark_errors.log`. Numerical problems caught by the safety wrappers go to `overflow_safety.log`.

To summarize the failures in the newest results file:

```bash
python Failcheck.py
```

## What is included

**Optimizers**, by the name to pass to `--optimizer`:

| Group | Names |
|---|---|
| Gradient descent | `GD`, `Adam`, `LineSearchGD` |
| Adaptive directional search | `Adaptive`, `SmarterAdaptive`, `EvenSmarterAdaptive` |
| SciPy | `L-BFGS-B`, `Nelder-Mead`, `Powell`, `COBYLA` |
| Nevergrad | `Nevergrad`, `PSO`, `DE`, `TwoPointsDE`, `BOBYQA`, `NGOpt` |
| CMA-ES (own implementation) | `CMA-ES` |

**Functions:** Sphere, Rastrigin, Rosenbrock, Ackley, Griewank, Schwefel, Michalewicz, DropWave, LunacekBiRastrigin, ShiftedSphere, ShiftedRastrigin, HybridSphereRastrigin, Ellipsoid, Discus, Zakharov, StyblinskiTang, Step, QuarticNoise and Branin2D.

All of them have gradients except LunacekBiRastrigin and Step, which are skipped for optimizers that need one. Each function runs in 2, 5, 10 and 20 dimensions, except Branin2D, which is only defined in 2.

## Files

```
ProjectNadir/
├── run_benchmark.py         # Runs the benchmark from the command line
├── Main.py                  # The same, as `Main.py benchmark`
├── benchmark_config.py      # Optimizer settings, functions and dimensions
├── benchmark_functions.py   # Objective functions and their gradients
├── optimizers.py            # Optimizer implementations
├── safe_wrappers.py         # Guards against NaN, infinity and exceptions
├── reporting.py             # Console output
├── Failcheck.py             # Summary of failed trials
├── benchmark_results/       # CSV output, created by the first run and not tracked by git
├── tests/                   # Test suite
├── requirements.txt         # Packages needed to run the benchmark
└── requirements-dev.txt     # The same, plus pytest
```

## Adding an optimizer or a function

To add an optimizer, subclass `BaseOptimizer` in `optimizers.py`, then add it to `base_optimizer_params` in `benchmark_config.py`.

To add a function, write it and its gradient in `benchmark_functions.py`, then add both to `function_properties` in `benchmark_config.py`. Set `"grad"` to `None` if it has no gradient. The comment above `function_properties` explains how to give the known minimum. The tests pick up new entries in both dictionaries automatically and compare each gradient with a numerical one.

## Running the tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

GitHub runs the same tests on each pull request.

## References

- [Nevergrad](https://github.com/facebookresearch/nevergrad)
- [CMA-ES](https://cma-es.github.io/)
- [SciPy optimize](https://docs.scipy.org/doc/scipy/reference/optimize.html)

## Author

Connor M. Ryan, [connorryan.dev](https://connorryan.dev)

## License

MIT License © 2025 Connor M. Ryan
