from typing import Callable

import numpy as np


DynamicsFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def estimate_input_channel_uncertainty(
    dynamics_step: DynamicsFn,
    state: np.ndarray,
    action: np.ndarray,
    next_state: np.ndarray,
    num_iter: int = 5,
    damping: float = 1.0,
    finite_diff_eps: float = 1e-4,
) -> np.ndarray:
    """
    Estimate w in x_next = f(x, u + w) with Gauss-Newton iterations.

    This is the offline residual-estimation path used by GP-RA-MPPI. It is
    intentionally independent of the online controller so real logs can be
    converted into GP training pairs ``u -> w_hat`` before deployment.
    """
    u_act = action.astype(float).copy()
    target = next_state.astype(float)

    for _ in range(num_iter):
        predicted = dynamics_step(state, u_act)
        residual = target - predicted
        jacobian = _finite_difference_jacobian(
            dynamics_step,
            state,
            u_act,
            finite_diff_eps,
        )
        delta_u = np.linalg.pinv(jacobian) @ residual
        u_act = u_act + damping * delta_u

    return u_act - action


def _finite_difference_jacobian(
    dynamics_step: DynamicsFn,
    state: np.ndarray,
    action: np.ndarray,
    eps: float,
) -> np.ndarray:
    base = dynamics_step(state, action)
    jacobian = np.zeros((base.shape[0], action.shape[0]))
    for dim in range(action.shape[0]):
        perturbed = action.copy()
        perturbed[dim] += eps
        jacobian[:, dim] = (dynamics_step(state, perturbed) - base) / eps
    return jacobian
