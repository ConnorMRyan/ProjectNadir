import numpy as np
from optimizers import *
from benchmark_functions import *
from safe_wrappers import safe_function_wrapper, safe_gradient_wrapper

# --- Helper Functions ---

def get_iterations_for_dim(dim):
    """Provides a scaling number of iterations based on problem dimension."""
    if dim <= 2: return 200
    if dim <= 5: return 500
    if dim <= 10: return 1000
    return 2000

# === Optimizer Configurations ===
# A centralized dictionary to define all optimizers, their classes, and base parameters.
base_optimizer_params = {
    # --- Custom Gradient-Based Optimizers ---
    "EvenSmarterAdaptive": {"class": EvenSmarterAdaptiveOptimizer, "params": {"step_size": 0.05, "jump_threshold": 1e-3, "jump_frequency": 25, "jump_scale": 1.5, "anneal_threshold": 0.01, "anneal_factor": 0.95, "momentum_coeff": 0.9, "max_directions": 20, "min_directions": 5, "grad_norm_threshold": 5.0, "escape_probes": 5, "hessian_eps": 1e-4}},
    "SmarterAdaptive": {"class": SmarterAdaptiveOptimizer, "params": {"step_size": 0.05, "jump_threshold": 1e-3, "jump_frequency": 50, "jump_scale": 1.0, "anneal_threshold": 0.01, "anneal_factor": 0.95, "momentum_coeff": 0.9, "max_directions": 20, "min_directions": 5, "grad_norm_threshold": 5.0}},
    "Adaptive": {"class": AdaptiveOptimizer, "params": {"step_size": 0.05, "jump_threshold": 1e-3, "jump_frequency": 50, "jump_scale": 1.0, "anneal_threshold": 0.01, "anneal_factor": 0.95, "momentum_coeff": 0.9, "apply_rotation_to_dirs": True}},

    # --- Standard Gradient-Based Optimizers ---
    "GD": {"class": StandardGradientDescent, "params": {"learning_rate": 0.001, "anneal_threshold": 1e-3, "anneal_factor": 0.95, "momentum_coeff": 0.9}},
    "Adam": {"class": AdamOptimizer, "params": {"learning_rate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8}},
    "LineSearchGD": {"class": LineSearchGDOptimizer, "params": {"initial_step_size": 1.0, "momentum_coeff": 0.9}},

    # --- Scipy Gradient-Free Wrappers ---
    "L-BFGS-B": {"class": ScipyOptimizerWrapper, "params": {"method": "L-BFGS-B"}},
    "Nelder-Mead": {"class": ScipyOptimizerWrapper, "params": {"method": "Nelder-Mead"}},
    "Powell": {"class": ScipyOptimizerWrapper, "params": {"method": "Powell"}},
    "COBYLA": {"class": ScipyOptimizerWrapper, "params": {"method": "COBYLA"}},

    # --- Research & Gradient-Free Optimizers ---
    "CMA-ES": {"class": CMAESOptimizer, "params": {"initial_sigma": 1.0}},
    "NevergradCMA": {
        "class": NevergradCMAESOptimizer,
        "params": {
            "dim": None,  # filled during config
            "budget": 1000,
            "lower": -5,
            "upper": 5
        }
    },

    "PSO": {
        "class": NevergradOptimizer,
        "params": {
            "nevergrad_optimizer_name": "PSO",
            # Add a new dictionary specifically for nevergrad's internal params
            "nevergrad_params": {
                "popsize": 40,  # A common population size for PSO
                "transform": "tanh" # Transforms the search space, can help with bounds
            }
        }
    },
    "DE": {"class": NevergradOptimizer, "params": {"nevergrad_optimizer_name": "DE"}},
    "BOBYQA": {"class": NevergradOptimizer, "params": {"nevergrad_optimizer_name": "BOBYQA"}},
    "TwoPointsDE": {"class": NevergradOptimizer, "params": {"nevergrad_optimizer_name": "TwoPointsDE"}},
    "NGOpt": {"class": NevergradOptimizer, "params": {"nevergrad_optimizer_name": "NGOpt"}},
}

# === Function Configurations ===
# A centralized dictionary for benchmark functions, their properties, and true minimums.
function_properties = {
    # --- Classic Functions ---
    "Sphere": {"func": sphere_nd, "grad": grad_sphere_nd, "start_range": [-5.12, 5.12], "min_val": 0.0},
    "Rastrigin": {"func": rastrigin_nd, "grad": grad_rastrigin_nd, "start_range": [-5.12, 5.12], "min_val": 0.0},
    "Rosenbrock": {"func": rosenbrock_nd, "grad": grad_rosenbrock_nd, "start_range": [-2.0, 2.0], "min_val": 0.0},
    "Zakharov": {"func": zakharov_nd, "grad": grad_zakharov_nd, "start_range": [-5, 10], "min_val": 0.0},
    "StyblinskiTang": {"func": styblinski_tang_nd, "grad": grad_styblinski_tang_nd, "start_range": [-5, 5], "min_val_coeff": -39.166166}, # Minimum scales with dimension

    # --- Challenging Functions (Ill-Conditioned, Deceptive, Noisy) ---
    "Ackley": {"func": safe_function_wrapper(ackley_nd), "grad": safe_gradient_wrapper(grad_ackley_nd), "start_range": [-32.768, 32.768], "min_val": 0.0},
    "Griewank": {"func": safe_function_wrapper(griewank_nd), "grad": safe_gradient_wrapper(grad_griewank_nd), "start_range": [-600, 600], "min_val": 0.0},
    "Schwefel": {"func": safe_function_wrapper(schwefel_nd), "grad": safe_gradient_wrapper(grad_schwefel_nd), "start_range": [-500, 500], "min_val": 0.0},
    "Ellipsoid": {"func": ellipsoid_nd, "grad": grad_ellipsoid_nd, "start_range": [-5.12, 5.12], "min_val": 0.0},
    "Discus": {"func": discus_nd, "grad": grad_discus_nd, "start_range": [-5.12, 5.12], "min_val": 0.0},
    "Michalewicz": {"func": safe_function_wrapper(michalewicz_nd), "grad": safe_gradient_wrapper(grad_michalewicz_nd), "start_range": [0, np.pi], "min_val": -1.801}, # Note: Minimum depends on dimension in a complex way
    "DropWave": {"func": safe_function_wrapper(drop_wave_nd), "grad": safe_gradient_wrapper(grad_drop_wave_nd), "start_range": [-5.12, 5.12], "min_val": -1.0},
    "Step": {"func": step_nd, "grad": None, "start_range": [-5.12, 5.12], "min_val": 0.0},
    "QuarticNoise": {"func": quartic_with_noise_nd, "grad": grad_quartic_with_noise_nd, "start_range": [-1.28, 1.28], "min_val": 0.0},

    # --- Special Case & 2D Functions ---
    "LunacekBiRastrigin": {"func": safe_function_wrapper(lunacek_bi_rastrigin_nd), "grad": None, "start_range": [-5.12, 5.12], "min_val": None},
    "Branin2D": {"func": branin_2d, "grad": grad_branin_2d, "start_range": [-5, 10], "min_val": 0.397887},
}

# === Main Configuration Builder ===

def get_benchmark_configs(optimizers_to_run=None, functions_to_run=None):
    """
    Builds the list of benchmark trial configurations.
    Dynamically injects dimension-specific parameters into each optimizer.
    """
    benchmark_configs = []
    dimensions_to_test = [2, 5, 10, 20, 50, 100, 200]

    # 1. Apply CLI filters
    active_optimizers = {k: v for k, v in base_optimizer_params.items()
                         if not optimizers_to_run or k in optimizers_to_run}
    active_functions = {k: v for k, v in function_properties.items()
                        if not functions_to_run or k in functions_to_run}

    # 2. Iterate through functions and their dimensions
    for func_name, props in active_functions.items():
        dims_for_func = [2] if "2D" in func_name else dimensions_to_test

        for dim in dims_for_func:
            base_cfg = {
                "func_name_dim": f"{func_name}_{dim}D",
                "dim": dim,
                "obj_func": props["func"],
                "grad_func": props["grad"],
                "start_range": props["start_range"],
            }

            # True minimum value (possibly dimension-scaled)
            if "min_val_coeff" in props:
                base_cfg["true_min_val"] = props["min_val_coeff"] * dim
            else:
                base_cfg["true_min_val"] = props.get("min_val", 0.0)

            # 3. For each optimizer
            for opt_name, opt_conf in active_optimizers.items():
                # Skip gradient-based optimizers if no gradient is available
                if props["grad"] is None and opt_conf["class"] in [
                    StandardGradientDescent,
                    AdamOptimizer,
                    LineSearchGDOptimizer,
                    AdaptiveOptimizer,
                    SmarterAdaptiveOptimizer,
                    EvenSmarterAdaptiveOptimizer
                ]:
                    continue

                cfg = base_cfg.copy()
                cfg['opt_name'] = opt_name
                cfg['opt_class'] = opt_conf['class']
                cfg['opt_params'] = opt_conf['params'].copy()
                cfg['iterations'] = opt_conf.get("iterations") or get_iterations_for_dim(dim)

                # --- Parameter injection based on optimizer class ---
                if opt_conf["class"] == CMAESOptimizer:
                    cfg['opt_params']['dim'] = dim

                if opt_conf["class"] == NevergradOptimizer:
                    cfg['opt_params']['dim'] = dim
                    cfg['opt_params']['budget'] = cfg['iterations']
                    cfg['opt_params']['lower'], cfg['opt_params']['upper'] = props["start_range"]

                if opt_conf["class"] == NevergradCMAESOptimizer:
                    cfg['opt_params']['dim'] = dim
                    cfg['opt_params']['budget'] = cfg['iterations']
                    cfg['opt_params']['lower'], cfg['opt_params']['upper'] = props["start_range"]

                # ✅ Append finalized config
                benchmark_configs.append(cfg)

    # 🔍 Optional debug output
    print(f"[DEBUG] Generated {len(benchmark_configs)} benchmark configs.")
    return benchmark_configs
