import numpy as np
from benchmark_functions import *
from optimizers import *
from safe_wrappers import safe_function_wrapper, safe_gradient_wrapper, safe_scalar_func

def get_iterations_for_dim(dim):
    if dim <= 2: return 200
    if dim <= 5: return 500
    if dim <= 10: return 1000
    return 2000

# === Optimizer Configurations ===
# "params" are passed to the optimizer as they are. "range_params" are distances, given as a
# fraction of the width of the function's start range, which runs from 2.56 to 1200. A fixed
# step would be too small on one function and too large on another. They were chosen with
# tune_steps.py, on different problems from the ones the benchmark runs.
# "same_as" marks a copy of another optimizer. Copies run only when named with --optimizer.
base_optimizer_params = {
    "LineSearchGD": {
        "class": LineSearchGDOptimizer,
        "params": {"initial_step_size": 1.0, "momentum_coeff": 0.9, "line_search_shrink": 0.5, "line_search_c": 0.1}
    },
    "Adaptive": {
        "class": AdaptiveOptimizer,
        "params": {
            "jump_threshold": 1e-3, "jump_frequency": 50,
            "anneal_threshold": 0.01, "anneal_factor": 0.95, "momentum_coeff": 0.9, "apply_rotation_to_dirs": True
        },
        "range_params": {"step_size": 0.001, "jump_scale": 0.1}
    },
    "SmarterAdaptive": {
        "class": SmarterAdaptiveOptimizer,
        "params": {
            "jump_threshold": 1e-3, "jump_frequency": 50,
            "anneal_threshold": 0.01, "anneal_factor": 0.95, "momentum_coeff": 0.9,
            "max_directions": 20, "min_directions": 5, "grad_norm_threshold": 5.0
        },
        "range_params": {"step_size": 0.001, "jump_scale": 0.1}
    },
    "EvenSmarterAdaptive": {
        "class": EvenSmarterAdaptiveOptimizer,
        "params": {
            "jump_threshold": 1e-3, "jump_frequency": 25,
            "anneal_threshold": 0.01, "anneal_factor": 0.95, "momentum_coeff": 0.9,
            "max_directions": 20, "min_directions": 5, "grad_norm_threshold": 5.0,
            "escape_probes": 5, "hessian_eps": 1e-4
        },
        "range_params": {"step_size": 0.001, "jump_scale": 0.15}
    },
    "GD": {
        "class": StandardGradientDescent,
        "params": {"anneal_threshold": 1e-3, "anneal_factor": 0.95, "momentum_coeff": 0.9},
        "range_params": {"learning_rate": 0.001}
    },
    "Adam": {
        "class": AdamOptimizer,
        "params": {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8,
                   "anneal_threshold": 1e-3, "anneal_factor": 0.95},
        "range_params": {"learning_rate": 0.03}
    },
    "CMA-ES": {
        "class": CMAESOptimizer,
        "params": {},
        "range_params": {"initial_sigma": 0.1},
        "iterations": 200
    },
    "Nevergrad": {
        "class": NevergradOptimizer,
        "params": {"optimizer_name": "TwoPointsDE"},
        "iterations": None,
        "same_as": "TwoPointsDE"
    },
    "L-BFGS-B": {
        "class": ScipyOptimizerWrapper,
        "params": {"method": "L-BFGS-B"}
    },
    "Nelder-Mead": {
        "class": ScipyOptimizerWrapper,
        "params": {"method": "Nelder-Mead"}
    },
    "Powell": {
        "class": ScipyOptimizerWrapper,
        "params": {"method": "Powell"}
    },
    "COBYLA": {
        "class": ScipyOptimizerWrapper,
        "params": {"method": "COBYLA"}
    },
    "PSO": {
        "class": NevergradOptimizer,
        # Nevergrad's "PSO" searches through an arctan transform of the bounds, which did
        # worse on nearly every function here. This is the same PSO without the transform.
        "params": {"optimizer_name": "RealSpacePSO"}
    },
    "DE": {
        "class": NevergradOptimizer,
        "params": {"optimizer_name": "DE"}
    },
    "BOBYQA": {
        "class": NevergradOptimizer,
        "params": {"optimizer_name": "BOBYQA"}
    },
    "TwoPointsDE": {
        "class": NevergradOptimizer,
        "params": {"optimizer_name": "TwoPointsDE"}
    },
    "NGOpt": {
        "class": NevergradOptimizer,
        "params": {"optimizer_name": "NGOpt"}
    },
}

# === Function Configurations ===
# The known minimum of each function is given by exactly one of:
#   "min_val":        the same value in every dimension
#   "min_val_coeff":  a per-coordinate value, multiplied by the dimension
#   "min_val_by_dim": a separate value for each supported dimension
# "min_pos" is where that minimum is, in every coordinate or as one value per coordinate.
# The benchmark moves the minimum and rotates the function around it (see move_function).
# "movable": False leaves a function as it is, because its minimum only holds inside its domain.
# "same_when_moved" marks a function that moving turns into a copy of another one. It is then
# left out, unless it is named with --function.
# "noisy" functions are left out of the ranking, because the noise hides small errors.
# "dims" limits a function to the dimensions it is defined for (default: DEFAULT_DIMENSIONS).
#
# Schwefel and Michalewicz go below their known minimum outside their domain, so they are
# clipped to it. Every other minimum holds over all real inputs.
DEFAULT_DIMENSIONS = [2, 5, 10, 20]
SCHWEFEL_DOMAIN = (-500, 500)
MICHALEWICZ_DOMAIN = (0, np.pi)

function_properties = {
    "Sphere": {"func": sphere_nd, "grad": grad_sphere_nd, "start_range": [-5.12, 5.12], "min_pos": 0.0, "min_val": 0.0},
    "Rastrigin": {"func": rastrigin_nd, "grad": grad_rastrigin_nd, "start_range": [-5.12, 5.12], "min_pos": 0.0, "min_val": 0.0},
    "Rosenbrock": {"func": rosenbrock_nd, "grad": grad_rosenbrock_nd, "start_range": [-2.0, 2.0], "min_pos": 1.0, "min_val": 0.0},
    "Ackley": {"func": safe_function_wrapper(ackley_nd), "grad": safe_gradient_wrapper(grad_ackley_nd), "start_range": [-32.768, 32.768], "min_pos": 0.0, "min_val": 0.0},
    "Griewank": {"func": safe_function_wrapper(griewank_nd), "grad": safe_gradient_wrapper(grad_griewank_nd), "start_range": [-600, 600], "min_pos": 0.0, "min_val": 0.0},
    "Schwefel": {"func": safe_function_wrapper(schwefel_nd, clip_range=SCHWEFEL_DOMAIN), "grad": safe_gradient_wrapper(grad_schwefel_nd, clip_range=SCHWEFEL_DOMAIN), "start_range": [-500, 500], "min_pos": 420.9687, "min_val": 0.0, "movable": False},
    "Michalewicz": {"func": safe_function_wrapper(michalewicz_nd, clip_range=MICHALEWICZ_DOMAIN), "grad": safe_gradient_wrapper(grad_michalewicz_nd, clip_range=MICHALEWICZ_DOMAIN), "start_range": [0, np.pi], "min_pos": None, "movable": False,
                    "min_val_by_dim": {2: -1.8013034101, 5: -4.6876581791, 10: -9.6601517156, 20: -19.6370135993}},
    "DropWave": {"func": safe_function_wrapper(drop_wave_nd), "grad": safe_gradient_wrapper(grad_drop_wave_nd), "start_range": [-5.12, 5.12], "min_pos": 0.0, "min_val": -1.0},
    "LunacekBiRastrigin": {"func": safe_function_wrapper(lunacek_bi_rastrigin_nd), "grad": None, "start_range": [-5.12, 5.12], "min_pos": 2.0025203666, "min_val_coeff": 0.2487398429},
    "ShiftedSphere": {"func": safe_function_wrapper(shifted_sphere_nd), "grad": safe_gradient_wrapper(grad_shifted_sphere_nd), "start_range": [0.0, 6.0], "min_pos": 3.0, "min_val": 0.0, "same_when_moved": "Sphere"},
    "ShiftedRastrigin": {"func": safe_function_wrapper(shifted_rastrigin_nd), "grad": safe_gradient_wrapper(grad_shifted_rastrigin_nd), "start_range": [0.0, 6.0], "min_pos": 3.0, "min_val": 0.0, "same_when_moved": "Rastrigin"},
    "HybridSphereRastrigin": {"func": hybrid_sphere_rastrigin_nd, "grad": grad_hybrid_sphere_rastrigin_nd, "start_range": [-5.12, 5.12], "min_pos": 0.0, "min_val": 0.0},
    "Ellipsoid": {"func": ellipsoid_nd, "grad": grad_ellipsoid_nd, "start_range": [-5.12, 5.12], "min_pos": 0.0, "min_val": 0.0},
    "Discus": {"func": discus_nd, "grad": grad_discus_nd, "start_range": [-5.12, 5.12], "min_pos": 0.0, "min_val": 0.0},
    "Zakharov": {"func": zakharov_nd, "grad": grad_zakharov_nd, "start_range": [-5, 10], "min_pos": 0.0, "min_val": 0.0},
    "StyblinskiTang": {"func": styblinski_tang_nd, "grad": grad_styblinski_tang_nd, "start_range": [-5, 5], "min_pos": -2.903534, "min_val_coeff": -39.166166},
    "Step": {"func": step_nd, "grad": None, "start_range": [-5.12, 5.12], "min_pos": 0.0, "min_val": 0.0},
    "QuarticNoise": {"func": quartic_with_noise_nd, "grad": grad_quartic_with_noise_nd, "start_range": [-1.28, 1.28], "min_pos": 0.0, "min_val": 0.0, "noisy": True},
    "Branin2D": {"func": branin_2d, "grad": grad_branin_2d, "start_range": [-5, 10], "min_pos": [np.pi, 2.275], "min_val": 0.397887, "dims": [2]}
}

def get_true_min_val(props, dim):
    """Known minimum of a function in the given dimension. Raises KeyError if none is configured."""
    if "min_val_by_dim" in props:
        return props["min_val_by_dim"][dim]
    if "min_val_coeff" in props:
        return props["min_val_coeff"] * dim
    return props["min_val"]

def prepare_objective(func, opt_class, label):
    """Wrap a function for optimizers that need a plain finite float back."""
    if opt_class in [ScipyOptimizerWrapper, NevergradOptimizer, CMAESOptimizer]:
        return safe_scalar_func(func, label=label)
    return func

def get_benchmark_configs():
    benchmark_configs = {}

    for func_name, props in function_properties.items():
        for dim in props.get("dims", DEFAULT_DIMENSIONS):
            key = f"{func_name}_{dim}D"
            obj_func, grad_func = props["func"], props["grad"]
            min_val = get_true_min_val(props, dim)

            min_pos = props.get("min_pos")
            true_min_pos = np.full(dim, min_pos) if min_pos is not None else None

            benchmark_configs[key] = {
                "func": obj_func,
                "grad": grad_func,
                "dim": dim,
                "true_min_pos": true_min_pos,
                "true_min_val": min_val,
                "start_range": props["start_range"],
                "movable": props.get("movable", True),
                "optimizers": {}
            }

            for opt_name, opt_conf in base_optimizer_params.items():
                cfg = opt_conf["params"].copy()
                width = props["start_range"][1] - props["start_range"][0]
                for name, fraction in opt_conf.get("range_params", {}).items():
                    cfg[name] = fraction * width
                iters_val = opt_conf.get("iterations") or get_iterations_for_dim(dim)

                if opt_conf["class"] in [NevergradOptimizer, CMAESOptimizer]:
                    cfg["dim"] = dim
                    if opt_conf["class"] == NevergradOptimizer:
                        cfg["budget"] = int(iters_val * 6)
                        cfg["lower"], cfg["upper"] = props["start_range"]

                if opt_conf["class"] == ScipyOptimizerWrapper:
                    padding = 1e-6
                    lower, upper = props["start_range"]
                    cfg["bounds"] = [[float(lower + padding), float(upper - padding)] for _ in range(dim)]

                benchmark_configs[key]["optimizers"][opt_name] = {
                    "class": opt_conf["class"],
                    "params": cfg,
                    "iterations": iters_val,
                    "func": prepare_objective(obj_func, opt_conf["class"], f"{key}_{opt_name}")
                }

    return benchmark_configs
