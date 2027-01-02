"""Moved functions, shared starts, repeatable trials and the ranking."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime

import run_benchmark
from benchmark_config import base_optimizer_params, get_benchmark_configs
from benchmark_functions import move_function
from ranking import rank_optimizers, load_results
from test_benchmark import run_script

CONFIGS = get_benchmark_configs()
MOVABLE = [k for k, c in CONFIGS.items() if c["movable"] and not c["score_func"]]


def moved(key, seed=0):
    cfg = CONFIGS[key]
    return move_function(cfg["func"], cfg["grad"], cfg["true_min_pos"], cfg["start_range"], np.random.default_rng(seed))


@pytest.mark.parametrize("key", MOVABLE)
def test_moved_function_keeps_its_minimum(key):
    cfg = CONFIGS[key]
    func, _, min_pos = moved(key)
    lower, upper = cfg["start_range"]
    assert np.all((min_pos > lower) & (min_pos < upper))
    assert func(min_pos) == pytest.approx(cfg["true_min_val"], abs=1e-3)
    points = np.random.default_rng(1).uniform(lower, upper, size=(500, cfg["dim"]))
    assert min(func(p) for p in points) >= cfg["true_min_val"] - 1e-6


@pytest.mark.parametrize("key", [k for k in MOVABLE if CONFIGS[k]["grad"] is not None and CONFIGS[k]["dim"] == 2])
def test_moved_gradient_matches_the_function(key):
    func, grad, min_pos = moved(key)
    x = min_pos + 0.1
    numerical = approx_fprime(x, func, 1e-7)
    np.testing.assert_allclose(grad(x), numerical, rtol=1e-2, atol=1e-2 * (1 + np.linalg.norm(numerical)))


def test_functions_that_hold_only_in_their_domain_stay_put():
    assert {k.rsplit("_", 1)[0] for k, c in CONFIGS.items() if not c["movable"]} == {"Schwefel", "Michalewicz"}


def stub_row(cfg):
    return {"function_name": cfg["func_name_dim"], "optimizer": cfg["opt_name"], "trial": cfg["trial_num"]}


def collect_trials(monkeypatch, tmp_path, **kwargs):
    """The trials run_benchmark would run."""
    trials = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_benchmark, "run_single_trial", lambda cfg: trials.append(cfg) or stub_row(cfg))
    monkeypatch.setattr(run_benchmark, "report", lambda path: None)
    run_benchmark.run_benchmark(num_workers=1, **kwargs)
    return trials


def test_every_optimizer_gets_the_same_problem(monkeypatch, tmp_path):
    trials = collect_trials(monkeypatch, tmp_path, functions_to_run=["Rastrigin"], num_starts=2)
    x = np.array([1.0, 2.0])
    problems = {(t["trial_num"], t["seed"], round(t["obj_func"](x), 9)) for t in trials if t["dim"] == 2}
    assert len(problems) == 2  # One for each trial, whatever the optimizer
    assert len({value for _, _, value in problems}) == 2


def test_copies_are_left_out_unless_named(monkeypatch, tmp_path):
    trials = collect_trials(monkeypatch, tmp_path)
    assert "Nevergrad" not in {t["opt_name"] for t in trials}
    assert not {"ShiftedSphere_2D", "ShiftedRastrigin_2D"} & {t["func_name_dim"] for t in trials}

    trials = collect_trials(monkeypatch, tmp_path, optimizers_to_run=["Nevergrad"], functions_to_run=["ShiftedSphere"])
    assert {t["opt_name"] for t in trials} == {"Nevergrad"}


def test_original_functions_are_not_moved(monkeypatch, tmp_path):
    trials = collect_trials(monkeypatch, tmp_path, optimizers_to_run=["GD"], move_functions=False)
    assert {t["func_name_dim"] for t in trials} == {k for k, c in CONFIGS.items() if c["grad"] is not None}
    sphere = next(t for t in trials if t["func_name_dim"] == "Sphere_2D")
    assert sphere["obj_func"](np.zeros(2)) == 0


@pytest.mark.parametrize("opt_name", [name for name in base_optimizer_params if name != "NGOpt"])
def test_same_seed_repeats_a_trial(opt_name):
    assert_repeats("Rastrigin_2D", opt_name)


def test_same_seed_repeats_ngopt():
    # In 5 dimensions NGOpt uses cma, which used to reseed NumPy from the clock.
    assert_repeats("Rastrigin_5D", "NGOpt", budget=1000)


def assert_repeats(key, opt_name, budget=None):
    cfg = CONFIGS[key]
    opt = cfg["optimizers"][opt_name]
    runs = []
    for noise in (1, 2):
        np.random.seed(noise)  # The state left by an earlier trial must not matter
        runs.append(run_benchmark.run_single_trial({
            "func_name_dim": key, "dim": cfg["dim"], "opt_name": opt_name, "trial_num": 1,
            "obj_func": opt["func"], "grad_func": cfg["grad"], "true_min_val": cfg["true_min_val"],
            "start_range": cfg["start_range"], "opt_class": opt["class"], "opt_params": opt["params"],
            "budget": budget or opt["budget"], "seed": 7}))
    assert runs[0]["status"] == "PASS", runs[0]["error"]
    assert runs[0]["final_val"] == runs[1]["final_val"]
    assert runs[0]["func_evals"] == runs[1]["func_evals"] > 0


def test_step_sizes_scale_with_the_start_range():
    def step(key): return CONFIGS[key]["optimizers"]["Adam"]["params"]["learning_rate"]
    assert step("Griewank_2D") / step("Sphere_2D") == pytest.approx(1200 / 10.24)


def results_file(tmp_path, rows):
    columns = ["function_name", "optimizer", "trial", "error", "status"]
    df = pd.DataFrame(rows, columns=columns).assign(dim=2, evals_to_solve=10, runtime_s=0.1)
    path = tmp_path / "results.csv"
    df.to_csv(path, index=False)
    return path


def test_ranking_uses_shared_problems_and_puts_failures_last(tmp_path):
    table = rank_optimizers(load_results(results_file(tmp_path, [
        ("Sphere_2D", "good", 1, 1e-12, "PASS"),
        ("Sphere_2D", "fine", 1, 0.5, "PASS"),
        ("Sphere_2D", "broken", 1, "Overflow", "FAIL"),
        ("Step_2D", "broken", 1, 0.0, "PASS"),  # The others did not run it
    ])))
    assert list(table.index) == ["good", "fine", "broken"]
    assert list(table["rank"]) == [1, 2, 3]
    assert list(table["average_place"]) == [1, 2, 3]
    assert list(table["solved_pct"]) == [100, 0, 0]
    assert table.loc["broken", "failed_trials"] == 1


def test_errors_at_rounding_level_are_tied(tmp_path):
    table = rank_optimizers(load_results(results_file(tmp_path, [
        ("Sphere_2D", "a", 1, 1e-30, "PASS"), ("Sphere_2D", "b", 1, 1e-12, "PASS")])))
    assert list(table["rank"]) == [1, 1]


def test_one_command_writes_a_ranking_and_charts(tmp_path):
    output = run_script("run_benchmark.py", "--function", "Sphere", "Step", "--optimizer", "GD", "Powell",
                        "--num-workers", "1", "--output", "run.csv", cwd=tmp_path)
    assert "average_place" in output
    folder = tmp_path / "benchmark_results"
    for name in ["run_ranking.csv", "run_ranking.png", "run_solved_2d.png", "run_solved_20d.png"]:
        assert (folder / name).stat().st_size > 0

    (folder / "run_ranking.csv").unlink()
    run_script("ranking.py", "benchmark_results/run.csv", cwd=tmp_path)
    assert list(pd.read_csv(folder / "run_ranking.csv")["optimizer"]) == ["Powell", "GD"]


def test_tuning_ranks_step_sizes(tmp_path, monkeypatch):
    import tune_steps
    seen = collect_trials_for_tuning(monkeypatch, tmp_path, tune_steps)
    assert seen == {f"Adam {fraction}": pytest.approx(fraction * 10.24) for fraction in tune_steps.FRACTIONS}
    assert not [name for name in base_optimizer_params if name.startswith("Adam ")]


def collect_trials_for_tuning(monkeypatch, tmp_path, tune_steps):
    trials = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_benchmark, "run_single_trial", lambda cfg: trials.append(cfg) or stub_row(cfg))
    monkeypatch.setattr(run_benchmark, "report", lambda path: None)
    tune_steps.tune("Adam", num_starts=1, num_workers=1)
    return {t["opt_name"]: t["opt_params"]["learning_rate"] for t in trials if t["func_name_dim"] == "Sphere_2D"}


def run_one(key, opt_name, **overrides):
    cfg = CONFIGS[key]
    opt = cfg["optimizers"][opt_name]
    return run_benchmark.run_single_trial({
        "func_name_dim": key, "dim": cfg["dim"], "opt_name": opt_name, "trial_num": 1, "obj_func": opt["func"],
        "grad_func": cfg["grad"], "score_func": cfg["score_func"], "true_min_val": cfg["true_min_val"],
        "start_range": cfg["start_range"], "opt_class": opt["class"], "opt_params": opt["params"],
        "budget": opt["budget"], "seed": 3, **overrides})


@pytest.mark.parametrize("opt_name", list(base_optimizer_params))
def test_every_optimizer_uses_the_same_budget(opt_name):
    row = run_one("Rastrigin_2D", opt_name, budget=300)
    assert row["status"] == "PASS", row["error"]
    assert row["func_evals"] + row["grad_evals"] == 300


class Wanderer:
    """Visits the minimum, then leaves. Each run uses three evaluations."""
    def __init__(self, obj_func, grad_func):
        self.func = obj_func

    def optimize(self, start_pos, iterations):
        for x in (5.0, 0.0, 9.0):
            self.func(np.full(2, x))


def test_the_best_point_counts_and_early_stoppers_restart():
    row = run_one("Sphere_2D", "GD", opt_class=Wanderer, opt_params={}, budget=10)
    assert row["error"] == 0
    assert row["evals_to_solve"] == 2
    assert row["func_evals"] == 10
    assert row["restarts"] == 3


def test_noise_is_left_out_of_the_score():
    row = run_one("QuarticNoise_2D", "GD")
    assert row["status"] == "PASS"
    assert row["error"] < 0.01  # The noise alone averages 0.5


@pytest.mark.parametrize("opt_name, runs", [
    ("Powell", True), ("Nelder-Mead", True), ("COBYLA", True), ("CMA-ES", True), ("PSO", True),
    ("L-BFGS-B", False), ("GD", False), ("Adam", False), ("LineSearchGD", False), ("Adaptive", False)])
def test_only_optimizers_that_need_a_gradient_skip_step(monkeypatch, tmp_path, opt_name, runs):
    trials = collect_trials(monkeypatch, tmp_path, functions_to_run=["Step"], optimizers_to_run=[opt_name])
    assert bool(trials) == runs


def test_a_stopped_run_keeps_finished_trials(monkeypatch, tmp_path):
    done = []

    def stop_after_two(cfg):
        if len(done) == 2:
            raise KeyboardInterrupt
        done.append(cfg)
        return stub_row(cfg)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_benchmark, "run_single_trial", stop_after_two)
    with pytest.raises(KeyboardInterrupt):
        run_benchmark.run_benchmark(num_workers=1, num_starts=1, output_filename="partial.csv")
    assert len(pd.read_csv(tmp_path / "benchmark_results" / "partial.csv")) == 2
