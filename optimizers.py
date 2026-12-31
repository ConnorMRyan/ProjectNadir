# ===================================================================
# optimizers.py (Definitive, Audited, and Complete Version)
# Last Audit: June 22, 2025
# ===================================================================

import numpy as np
import nevergrad as ng
from scipy.optimize import minimize

# --- Import only the specific nevergrad classes we KNOW exist and need ---
from nevergrad.optimization.optimizerlib import ConfiguredPSO, DE, TwoPointsDE, CMA

# Assuming safe_scalar_func is in a file named 'safe_wrappers.py'
# If it's not available, this placeholder function will be used.
try:
    from safe_wrappers import safe_scalar_func
except ImportError:
    print("Warning: 'safe_wrappers.py' not found. Using a placeholder for safe_scalar_func.")
    def safe_scalar_func(func, label=""):
        """A placeholder for your safe wrapper function."""
        def wrapper(x):
            try:
                return float(func(x))
            except (ValueError, TypeError, RuntimeError) as e:
                print(f"Error in {label}: {e} with input {x}")
                return np.inf
        return wrapper

# --- Helper Functions for Custom Optimizers ---
def generate_directions(dim, n=20, jitter=0.0, apply_rotation=False):
    if dim == 2:
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        dirs = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    else:
        dirs = np.random.randn(n, dim)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-10
    if apply_rotation and dim == 2:
        angle_offset = np.random.uniform(0, 2 * np.pi)
        rot = np.array([[np.cos(angle_offset), -np.sin(angle_offset)],[np.sin(angle_offset),  np.cos(angle_offset)]])
        dirs = dirs @ rot.T
    if jitter > 0:
        dirs += np.random.randn(*dirs.shape) * jitter
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-10
    return dirs

def generate_smarter_directions(dim, n, grad, momentum=None, exploration_ratio=0.5):
    directions = []
    grad_norm = np.linalg.norm(grad)
    if grad_norm > 1e-8:
        grad_dir = -grad / grad_norm
        directions.append(grad_dir)
    if momentum is not None:
        momentum_norm = np.linalg.norm(momentum)
        if momentum_norm > 1e-8:
            momentum_dir = momentum / momentum_norm
            if not directions or np.dot(directions[0], momentum_dir) < 0.99:
                directions.append(momentum_dir)

    num_guided_dirs = len(directions)
    num_random_dirs = n - num_guided_dirs

    if num_random_dirs > 0:
        rand_dirs = np.random.randn(num_random_dirs, dim)
        rand_dirs /= (np.linalg.norm(rand_dirs, axis=1, keepdims=True) + 1e-10)
        directions.extend(rand_dirs)

    return np.array(directions)

# Note: This function was defined but not used in the audited file. It can be removed if not needed.
def adaptive_k(grad_norm, entropy, total_dirs):
    score = (20 / (grad_norm + 0.1)) * (1 + entropy / (np.log(total_dirs) + 1e-10))
    return int(np.clip(np.ceil(score), 1, total_dirs))


# --- Base Class ---
class BaseOptimizer:
    def __init__(self, obj_func, grad_func=None, **kwargs):
        self.obj_func = obj_func
        self.grad_func = grad_func
        self.learning_rate = kwargs.get('learning_rate', 0.01)
        self.momentum_coeff = kwargs.get('momentum_coeff', 0.9)

    def optimize(self, start_pos, iterations):
        raise NotImplementedError("Subclasses must implement optimize()")


# --- Wrapper Classes (Corrected) ---
class ScipyOptimizerWrapper(BaseOptimizer):
    """FIXED: Wrapper for scipy.optimize.minimize."""
    def __init__(self, obj_func, grad_func=None, method="Powell", **kwargs):
        super().__init__(obj_func, grad_func)
        self.method = method
        self.uses_grad = method in ['L-BFGS-B', 'TNC', 'SLSQP', 'CG', 'BFGS']

    def optimize(self, start_pos, iterations):
        path = [np.asarray(start_pos).copy()]
        def history_callback(xk):
            path.append(xk.copy())

        robust_fun = safe_scalar_func(self.obj_func, label=f"scipy_{self.method}")
        robust_grad = (lambda x: np.asarray(self.grad_func(x)).flatten().astype(float)) if self.uses_grad and self.grad_func else None

        minimize(
            fun=robust_fun,
            x0=np.asarray(start_pos),
            jac=robust_grad,
            method=self.method,
            options={'maxiter': iterations, 'disp': False},
            callback=history_callback
        )
        return path, None

class NevergradOptimizer(BaseOptimizer):
    """FIXED: Wrapper for Nevergrad, handles each optimizer API case correctly."""
    def __init__(self, obj_func, grad_func=None, **params):
        super().__init__(obj_func, grad_func)
        required_keys = ['dim', 'budget', 'lower', 'upper', 'nevergrad_optimizer_name']
        if not all(key in params for key in required_keys):
            raise ValueError(f"NevergradOptimizer requires {required_keys} in params.")

        self.dim = params['dim']
        self.budget = params['budget']
        self.lower = params['lower']
        self.upper = params['upper']
        self.optimizer_name = params['nevergrad_optimizer_name']
        self.ng_params = params.get("nevergrad_params", {})

    def optimize(self, start_pos, iterations):
        instrumentation = ng.p.Array(shape=(self.dim,), lower=self.lower, upper=self.upper)

        # --- DEFINITIVE FIX: Handle each optimizer API case by case ---
        if self.optimizer_name == "PSO":
            optimizer_factory = ConfiguredPSO(**self.ng_params)
            optimizer = optimizer_factory(parametrization=instrumentation, budget=self.budget, num_workers=1)

        elif self.optimizer_name in ["DE", "TwoPointsDE"]:
            optimizer_class = DE if self.optimizer_name == "DE" else TwoPointsDE
            optimizer = optimizer_class(parametrization=instrumentation, budget=self.budget, num_workers=1, **self.ng_params)

        else: # Default case for other nevergrad optimizers (e.g., BOBYQA)
            try:
                optimizer = ng.optimizers.registry[self.optimizer_name](parametrization=instrumentation, budget=self.budget, num_workers=1, **self.ng_params)
                if self.ng_params:
                    print(f"Info: Custom params {self.ng_params} for {self.optimizer_name} were passed to constructor.")
            except TypeError:
                if self.ng_params:
                    print(f"Warning: Custom params {self.ng_params} for {self.optimizer_name} are not supported by constructor. Ignoring them.")
                optimizer = ng.optimizers.registry[self.optimizer_name](parametrization=instrumentation, budget=self.budget, num_workers=1)

        history = []
        for _ in range(self.budget):
            recommendation = optimizer.ask()
            loss = self.obj_func(recommendation.value)
            optimizer.tell(recommendation, loss)
            history.append(optimizer.provide_recommendation().value)

        final_best_position = optimizer.provide_recommendation().value
        final_best_value = self.obj_func(final_best_position)
        return history, final_best_value

# --- Standard Optimizers ---
class StandardGradientDescent(BaseOptimizer):
    def __init__(self, obj_func, grad_func, learning_rate, anneal_threshold, anneal_factor, momentum_coeff, **kwargs):
        super().__init__(obj_func, grad_func, learning_rate=learning_rate, momentum_coeff=momentum_coeff)
        self.anneal_threshold = anneal_threshold
        self.anneal_factor = anneal_factor
    def optimize(self, start_pos, iterations):
        pos = np.array(start_pos, dtype=float)
        path = [pos.copy()]
        current_lr = self.learning_rate
        velocity = np.zeros_like(pos)
        for _ in range(iterations):
            grad = self.grad_func(pos)
            grad_magnitude = np.linalg.norm(grad)
            if grad_magnitude < self.anneal_threshold:
                current_lr *= self.anneal_factor

            # Standard momentum update
            velocity = self.momentum_coeff * velocity - current_lr * grad
            pos += velocity
            path.append(pos.copy())
        return path, None

class AdamOptimizer(BaseOptimizer):
    def __init__(self, obj_func, grad_func, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, **kwargs):
        super().__init__(obj_func, grad_func, learning_rate=learning_rate)
        self.beta1, self.beta2, self.epsilon = beta1, beta2, epsilon
    def optimize(self, start_pos, iterations):
        pos = np.array(start_pos, dtype=float)
        path = [pos.copy()]
        m, v = np.zeros_like(pos), np.zeros_like(pos)
        for t in range(1, iterations + 1):
            grad = self.grad_func(pos)
            m = self.beta1 * m + (1 - self.beta1) * grad
            v = self.beta2 * v + (1 - self.beta2) * (grad ** 2)
            m_hat, v_hat = m / (1 - self.beta1 ** t), v / (1 - self.beta2 ** t)
            pos -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
            path.append(pos.copy())
        return path, None

class LineSearchGDOptimizer(BaseOptimizer):
    def __init__(self, obj_func, grad_func, initial_step_size=1.0, momentum_coeff=0.9, **kwargs):
        super().__init__(obj_func, grad_func, momentum_coeff=momentum_coeff)
        self.initial_step_size = initial_step_size
        self.shrink = kwargs.get('line_search_shrink', 0.5)
        self.c = kwargs.get('line_search_c', 0.1)
    def _backtracking(self, pos, grad, f_val):
        step = self.initial_step_size
        direction = -grad
        while self.obj_func(pos + step * direction) > f_val + self.c * step * np.dot(grad, direction):
            step *= self.shrink
            if step < 1e-10: return 0.0
        return step
    def optimize(self, start_pos, iterations):
        pos = np.array(start_pos, dtype=float)
        velocity = np.zeros_like(pos)
        history = [pos.copy()]
        for _ in range(iterations):
            f_val = self.obj_func(pos)
            grad = self.grad_func(pos)
            step = self._backtracking(pos, grad, f_val)
            velocity = self.momentum_coeff * velocity - step * grad
            pos += velocity
            history.append(pos.copy())
        return history, None

# --- CMA-ES Optimizer (Refined) ---
class CMAESOptimizer(BaseOptimizer):
    def __init__(self, obj_func, grad_func=None, dim=None, initial_sigma=0.5, **kwargs):
        super().__init__(obj_func, grad_func)
        if dim is None:
            raise ValueError("CMAESOptimizer requires 'dim' in params.")
        self.dim = dim
        self.sigma = initial_sigma
        self.lambda_ = 4 + int(3 * np.log(dim))
        self.mu = self.lambda_ // 2
        self.weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights /= np.sum(self.weights)
        self.mu_eff = 1 / np.sum(self.weights**2)
        self.c_c = (4 + self.mu_eff / self.dim) / (self.dim + 4 + 2 * self.mu_eff / self.dim)
        self.c_sigma = (self.mu_eff + 2) / (self.dim + self.mu_eff + 5)
        self.c_1 = 2 / ((self.dim + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1 - self.c_1,
            2 * (self.mu_eff - 2 + 1 / self.mu_eff) / ((self.dim + 2) ** 2 + 2 * self.mu_eff / 2),
            )
        self.d_sigma = 1 + 2 * max(0, np.sqrt((self.mu_eff - 1) / (self.dim + 1)) - 1) + self.c_sigma
        self.p_c = np.zeros(self.dim)
        self.p_sigma = np.zeros(self.dim)
        self.C = np.eye(self.dim)
        self.chi_n = np.sqrt(self.dim) * (1 - 1 / (4 * self.dim) + 1 / (21 * self.dim ** 2))

    def optimize(self, start_pos, iterations):
        x_mean = start_pos.copy()
        history = [x_mean.copy()]
        for g in range(iterations):
            z = np.random.randn(self.dim, self.lambda_)
            z_scaled = self.C @ z  # shape (dim, λ)
            y = self.sigma * z_scaled + x_mean[:, None]  # safe broadcast

            if y.shape != (self.dim, self.lambda_):
                raise ValueError(f"[CMA-ES] y shape mismatch: got {y.shape}, expected ({self.dim}, {self.lambda_})")

            try:
                fitness_values = np.array([self.obj_func(ind) for ind in y.T])
            except Exception as e:
                raise RuntimeError(f"[CMA-ES] Objective evaluation failed at iteration {g}: {e}")

            idx = np.argsort(fitness_values)
            best_y = y[:, idx[:self.mu]]
            x_mean_old = x_mean.copy()
            x_mean = np.dot(best_y, self.weights)

            z_w = np.sum(z[:, idx[:self.mu]] * self.weights, axis=1)
            self.p_sigma = (1 - self.c_sigma) * self.p_sigma + np.sqrt(self.c_sigma * (2 - self.c_sigma) * self.mu_eff) * z_w

            h_sig = (
                    np.linalg.norm(self.p_sigma) / np.sqrt(1 - (1 - self.c_sigma) ** (2 * (g + 1)))
                    < (1.4 + 2 / (self.dim + 1)) * self.chi_n
            )

            self.p_c = (
                    (1 - self.c_c) * self.p_c
                    + h_sig * np.sqrt(self.c_c * (2 - self.c_c) * self.mu_eff) * (x_mean - x_mean_old) / self.sigma
            )

            y_w_diff = (best_y - x_mean_old[:, None]) / self.sigma
            rank_one_update = np.outer(self.p_c, self.p_c)
            rank_mu_update = np.sum(
                [w * np.outer(d, d) for w, d in zip(self.weights, y_w_diff.T)], axis=0
            )

            self.C = (
                    (1 - self.c_1 - self.c_mu) * self.C
                    + self.c_1 * (rank_one_update + (1 - h_sig) * self.c_c * (2 - self.c_c) * self.C)
                    + self.c_mu * rank_mu_update
            )

            self.sigma *= np.exp(
                (self.c_sigma / self.d_sigma) * (np.linalg.norm(self.p_sigma) / self.chi_n - 1)
            )

            history.append(x_mean.copy())

        # === Final position validation ===
        final_pos = np.asarray(x_mean)
        if not np.all(np.isfinite(final_pos)):
            raise ValueError(f"[CMA-ES] Final position is not finite: {final_pos}")

        try:
            final_val = self.obj_func(final_pos)
        except Exception as e:
            raise RuntimeError(f"[CMA-ES] Final objective evaluation failed: {e}")

        return history, final_val

class NevergradCMAESOptimizer(BaseOptimizer):
    def __init__(self, obj_func, grad_func=None, dim=None, budget=1000, lower=-5, upper=5, **kwargs):
        super().__init__(obj_func, grad_func)
        if dim is None:
            raise ValueError("NevergradCMAESOptimizer requires 'dim' in params.")
        self.dim = dim
        self.budget = budget
        self.lower = lower
        self.upper = upper

    def optimize(self, start_pos, iterations):
        import nevergrad as ng
        instrumentation = ng.p.Array(shape=(self.dim,), lower=self.lower, upper=self.upper)

        optimizer = CMA(parametrization=instrumentation, budget=self.budget, num_workers=1)
        history = []

        for _ in range(self.budget):
            candidate = optimizer.ask()
            x = candidate.value
            val = self.obj_func(x)
            optimizer.tell(candidate, val)
            history.append(np.array(x))

        final_pos = optimizer.provide_recommendation().value
        final_val = self.obj_func(final_pos)
        return history, final_val


# --- Custom Adaptive Optimizers ---
class AdaptiveOptimizer(BaseOptimizer):
    def __init__(self, obj_func, grad_func, step_size=0.1, jump_threshold=1e-3, jump_frequency=5, jump_scale=0.1, anneal_threshold=1e-4, anneal_factor=0.5, momentum_coeff=0.9, **kwargs):
        super().__init__(obj_func, grad_func)
        self.step_size, self.jump_threshold, self.jump_frequency, self.jump_scale = step_size, jump_threshold, jump_frequency, jump_scale
        self.anneal_threshold, self.anneal_factor, self.momentum_coeff = anneal_threshold, anneal_factor, momentum_coeff
    def optimize(self, start_pos, iterations):
        pos, prev_pos = np.array(start_pos, dtype=float), np.array(start_pos, dtype=float)
        history = []
        stagnation, step_size = 0, self.step_size
        for _ in range(iterations):
            grad = self.grad_func(pos)
            grad_norm = np.linalg.norm(grad)
            if grad_norm < self.anneal_threshold: step_size *= self.anneal_factor
            if grad_norm < self.jump_threshold: stagnation += 1
            else: stagnation = 0
            if stagnation >= self.jump_frequency:
                pos += np.random.uniform(-self.jump_scale, self.jump_scale, size=pos.shape)
                stagnation = 0
            dirs = generate_directions(len(pos))
            probed = pos + step_size * dirs
            values = np.array([self.obj_func(p) for p in probed])
            best_dir = dirs[np.argmin(values)]
            velocity = pos - prev_pos
            new_pos = pos + step_size * best_dir + self.momentum_coeff * velocity
            history.append((pos.copy(), 1))
            prev_pos, pos = pos.copy(), new_pos
        return history, None

class SmarterAdaptiveOptimizer(AdaptiveOptimizer):
    def __init__(self, obj_func, grad_func, max_directions=20, min_directions=5, grad_norm_threshold=5.0, **kwargs):
        super().__init__(obj_func, grad_func, **kwargs)
        self.max_directions, self.min_directions, self.grad_norm_threshold = max_directions, min_directions, grad_norm_threshold
    def optimize(self, start_pos, iterations):
        pos, prev_pos = np.array(start_pos, dtype=float), np.array(start_pos, dtype=float)
        history = []
        stagnation, step_size = 0, self.step_size
        for _ in range(iterations):
            grad = self.grad_func(pos)
            grad_norm = np.linalg.norm(grad)
            if grad_norm < self.anneal_threshold: step_size *= self.anneal_factor
            if grad_norm < self.jump_threshold: stagnation += 1
            else: stagnation = 0
            if stagnation >= self.jump_frequency:
                pos += np.random.uniform(-self.jump_scale, self.jump_scale, size=pos.shape)
                stagnation = 0
            ratio = min(1.0, grad_norm / self.grad_norm_threshold)
            num_dirs = int(self.max_directions - (self.max_directions - self.min_directions) * ratio)
            velocity = pos - prev_pos
            dirs = generate_smarter_directions(len(pos), n=num_dirs, grad=grad, momentum=velocity)
            probed = pos + step_size * dirs
            values = np.array([self.obj_func(p) for p in probed])
            best_dir = dirs[np.argmin(values)]
            new_pos = pos + step_size * best_dir + self.momentum_coeff * velocity
            history.append((pos.copy(), num_dirs))
            prev_pos, pos = pos.copy(), new_pos
        return history, None

class EvenSmarterAdaptiveOptimizer(SmarterAdaptiveOptimizer):
    def __init__(self, obj_func, grad_func, escape_probes=5, hessian_eps=1e-4, **kwargs):
        super().__init__(obj_func, grad_func, **kwargs)
        self.escape_probes, self.hessian_eps = escape_probes, hessian_eps
    def _find_escape_direction(self, pos, grad):
        for _ in range(self.escape_probes):
            v = np.random.randn(len(pos))
            v /= np.linalg.norm(v)
            grad_new = self.grad_func(pos + self.hessian_eps * v)
            Hv = (grad_new - grad) / self.hessian_eps
            curvature = np.dot(v, Hv)
            if curvature < 0: return -v if np.dot(grad, v) > 0 else v
        return None
    def optimize(self, start_pos, iterations):
        pos, prev_pos = np.array(start_pos, dtype=float), np.array(start_pos, dtype=float)
        history = []
        stagnation, step_size = 0, self.step_size
        for _ in range(iterations):
            grad = self.grad_func(pos)
            grad_norm = np.linalg.norm(grad)
            if grad_norm < self.anneal_threshold: step_size *= self.anneal_factor
            if grad_norm < self.jump_threshold: stagnation += 1
            else: stagnation = 0
            if stagnation >= self.jump_frequency:
                escape = self._find_escape_direction(pos, grad)
                if escape is not None:
                    pos += self.jump_scale * 1.5 * escape
                else:
                    pos += np.random.uniform(-self.jump_scale / 2, self.jump_scale / 2, size=pos.shape)
                stagnation = 0
            ratio = min(1.0, grad_norm / self.grad_norm_threshold)
            num_dirs = int(self.max_directions - (self.max_directions - self.min_directions) * ratio)
            velocity = pos - prev_pos
            dirs = generate_smarter_directions(len(pos), n=num_dirs, grad=grad, momentum=velocity)
            probed = pos + step_size * dirs
            values = np.array([self.obj_func(p) for p in probed])
            best_dir = dirs[np.argmin(values)]
            new_pos = pos + step_size * best_dir + self.momentum_coeff * velocity
            history.append((pos.copy(), num_dirs))
            prev_pos, pos = pos.copy(), new_pos
        return history, None