# ProjectNadir

[![Tests](https://github.com/ConnorMRyan/ProjectNadir/actions/workflows/tests.yml/badge.svg)](https://github.com/ConnorMRyan/ProjectNadir/actions/workflows/tests.yml)

ProjectNadir is a Python benchmark that runs 16 optimization algorithms on 17 classic test functions and records how close each one gets to the known minimum. It compares SciPy and Nevergrad methods with my own implementations of CMA-ES, gradient descent and an adaptive directional search.

**[Race six of the optimizers in your browser](https://connorryan.dev/nadir/)**, or read about [the safety check that wrongly failed Powell's method](https://connorryan.dev/notes/benchmark/).

## Results

![Bar chart of the average place of 16 optimizers. L-BFGS-B leads at 3.8, followed by Powell at 5.1, CMA-ES at 5.5 and NGOpt at 6.0. Adaptive is last at 13.4.](docs/ranking.png)

*Each optimizer's average place over 57 problems: 15 functions in up to four sizes, 10 trials each, with equal budgets. All 9,840 trials finished. Run on January 2, 2027, with `python run_benchmark.py --num-starts 10`.*

L-BFGS-B comes first, and it solved 62% of its trials. What to know when reading the chart:

- **Gradients explain L-BFGS-B's lead.** It is given each function's exact gradient, and that counts as one evaluation. When it had to estimate gradients from extra function calls instead, it came 3rd, close behind Powell and CMA-ES.
- **My CMA-ES comes 3rd.** It solved 45% of its trials, more than Powell's 40%, but its likely rank runs from 2nd to 6th.
- **Close places are not real differences.** Redrawing the set of functions puts Powell anywhere from 2nd to 4th, and PSO from 2nd to 7th.
- **Size changes the order.** In 20 dimensions, NGOpt is 2nd and Powell drops to 4th.
- **My adaptive methods don't win.** They come 14th, 15th and 16th of 16. `SmarterAdaptive` and `EvenSmarterAdaptive` gave the same result in 548 of 570 trials, so the extra step in the second one hardly ever matters.

![Grid of 16 optimizers by 16 functions in 10 dimensions. L-BFGS-B solves the most, and no optimizer solves HybridSphereRastrigin, LunacekBiRastrigin, Michalewicz, Rastrigin or Schwefel.](docs/results-10d.png)

*The percentage of trials that got within 0.01 of the true minimum, in 10 dimensions.*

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

Run every optimizer on every function, once each, then rank them and draw the charts:

```bash
python run_benchmark.py
```

It uses all CPU cores and takes about 15 minutes on four. Most of that is BOBYQA in 20 dimensions. For a ranking you can rely on, use `--num-starts 3` or more. The results above took 10 starts and about two and a half hours.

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
| `--dim N [N ...]` | all | Run only in these numbers of dimensions: 2, 5, 10 or 20. |
| `--num-starts N` | 1 | Number of independent trials, each from a random start position. |
| `--seed N` | 0 | Picks the start positions and where the minimums go. The same seed gives the same results again. |
| `--original-functions` | off | Leave every minimum where the textbook puts it, instead of moving it. |
| `--num-workers N` | -1 | Number of CPU cores to use. -1 uses all of them. |
| `--output NAME` | `benchmark_results_<timestamp>.csv` | File name for the results, inside `benchmark_results/`. |

### What keeps it fair

- **Moved minimums.** Many textbook functions have their minimum in the middle of the range and line up with the axes, which helps some optimizers by accident. Each trial moves the minimum to a random place and rotates the function around it. Schwefel and Michalewicz stay as they are, because their minimums only hold inside their own range.
- **Same problem for everyone.** In each trial, every optimizer gets the same function and the same start position.
- **Step sizes that fit the function.** The optimizers written in this project take steps sized to the width of the start range, which runs from 2.56 to 1200. `python tune_steps.py Adam` shows how a size was chosen: it ranks several against each other, on different problems from the ones in the benchmark. SciPy and Nevergrad methods keep their default settings.

- **Equal budgets.** Every optimizer gets the same number of evaluations: 1,200 in 2 dimensions, 3,000 in 5, 6,000 in 10 and 12,000 in 20. A function call and a gradient call each count as one. An optimizer that stops early starts again from a new random position, until its budget is used.
- **The best point counts.** A trial is scored by the best point the optimizer evaluated, not by the one it happened to end on.

Counting a gradient as one evaluation is generous to the methods that use gradients, because a gradient in 20 dimensions often costs more than a single function call.

### Output

Each run writes its files to `benchmark_results/`. Next to the results file, `<name>.csv`, it saves:

- `<name>_ranking.csv` and `<name>_ranking.png`, the ranking.
- `<name>_solved_<dim>d.png`, a grid for each dimension of how many trials each optimizer solved on each function.

Optimizers are ranked by their average place over all problems, where a problem is one function in one dimension. Only problems that every optimizer ran count. QuarticNoise adds random noise to every value the optimizer sees, so it is scored without that noise. The likely rank is the range an optimizer falls in when the set of functions is redrawn at random, so optimizers whose ranges overlap are not clearly different. To rank an older file again:

```bash
python ranking.py benchmark_results/<name>.csv
```

The results file has one row per trial:

- `function_name` (such as `Sphere_2D`), `dim`, `optimizer`, `trial` and `budget` identify the trial.
- `final_val` is the value the optimizer reached, `true_min_val` is the target, and `error` is the difference.
- `func_evals` and `grad_evals` count how often the optimizer called the function and its gradient. `restarts` counts how often it started again.
- `evals_to_solve` is the number of evaluations it took to get within 0.01 of the minimum. It is empty if the trial never did, and for QuarticNoise.
- `runtime_s` is the time the optimizer took.
- `status` is `PASS` if the trial finished and `FAIL` if it crashed. For a failed trial, `error` holds the message. `PASS` does not mean that the optimizer found the minimum.

Tracebacks from failed trials go to `benchmark_errors.log`. Numerical problems caught by the safety wrappers go to `overflow_safety.log`.

To summarize the failures in the newest results file:

```bash
python Failcheck.py
```

Add a path to check another file. If a run is stopped early, the results file keeps the trials that had finished.

## What is included

**Optimizers**, by the name to pass to `--optimizer`:

| Group | Names |
|---|---|
| Gradient descent | `GD`, `Adam`, `LineSearchGD` |
| Adaptive directional search | `Adaptive`, `SmarterAdaptive`, `EvenSmarterAdaptive` |
| SciPy | `L-BFGS-B`, `Nelder-Mead`, `Powell`, `COBYLA` |
| Nevergrad | `Nevergrad`, `PSO`, `DE`, `TwoPointsDE`, `BOBYQA`, `NGOpt` |
| CMA-ES (own implementation) | `CMA-ES` |

`Nevergrad` is the same algorithm as `TwoPointsDE`, so it only runs when you name it.

**Functions:** Sphere, Rastrigin, Rosenbrock, Ackley, Griewank, Schwefel, Michalewicz, DropWave, LunacekBiRastrigin, ShiftedSphere, ShiftedRastrigin, HybridSphereRastrigin, Ellipsoid, Discus, Zakharov, StyblinskiTang, Step, QuarticNoise and Branin2D.

All of them have gradients except LunacekBiRastrigin and Step. Only the gradient descent and adaptive methods and `L-BFGS-B` skip those two, because the others don't need a gradient. Each function runs in 2, 5, 10 and 20 dimensions, except Branin2D, which is only defined in 2. Once moved, ShiftedSphere and ShiftedRastrigin are copies of Sphere and Rastrigin, so they only run with `--original-functions` or when you name them.

## Files

```
ProjectNadir/
├── run_benchmark.py         # Runs the benchmark from the command line
├── Main.py                  # The same, as `Main.py benchmark`
├── ranking.py               # Ranking and charts for a results file
├── tune_steps.py            # Compares step sizes for one optimizer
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

To add an optimizer, subclass `BaseOptimizer` in `optimizers.py`, then add it to `base_optimizer_params` in `benchmark_config.py`. Put step sizes and other distances in `range_params`, as a fraction of the start range's width.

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
