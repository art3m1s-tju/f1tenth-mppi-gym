from typing import Any, Dict, Optional, Protocol, Tuple

import numpy as np
import torch


class ResidualModel(Protocol):
    def predict(self, X_test: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ...


class KinematicBicycleDynamics:
    """Kinematic bicycle rollout with optional GP residual compensation."""

    def __init__(self, cfg: Dict[str, Any], device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = device
        self.dt: float = cfg["mppi"]["dt"]
        self.wheelbase: float = cfg["env"]["wheelbase"]
        self.velocity_gain: float = cfg["env"].get("velocity_gain", 5.0)

    def rollout(
        self,
        state: torch.Tensor,
        action_seqs: torch.Tensor,
        residual_model: Optional[ResidualModel] = None,
        use_residual_noise: bool = True,
        residual_disturbances: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward simulate action sequences.

        Args:
            state: Current state tensor of shape ``(4,)``.
            action_seqs: Action sequences of shape ``(B, T, 2)``.
            residual_model: Optional GP-like model returning control residuals.
            use_residual_noise: Whether to sample from the residual variance.
        """
        batch_size, horizon, _ = action_seqs.shape
        states = torch.zeros(batch_size, horizon, 4, device=self.device)
        curr_state = state.unsqueeze(0).repeat(batch_size, 1)

        for t in range(horizon):
            theta = curr_state[:, 2]
            v = curr_state[:, 3]
            v_cmd = action_seqs[:, t, 0]
            delta = action_seqs[:, t, 1]
            u_act_v, u_act_delta = self._apply_residual_model(
                v_cmd,
                delta,
                residual_model=residual_model,
                use_residual_noise=use_residual_noise,
                residual_disturbance=(
                    residual_disturbances[:, t, :]
                    if residual_disturbances is not None
                    else None
                ),
            )

            dx = v * torch.cos(theta)
            dy = v * torch.sin(theta)
            dtheta = v * torch.tan(u_act_delta) / self.wheelbase
            dv = (u_act_v - v) * self.velocity_gain

            next_state = curr_state + self.dt * torch.stack([dx, dy, dtheta, dv], dim=1)
            curr_state = next_state
            states[:, t, :] = curr_state

        return states

    def step_numpy(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """One-step fallback update used when the gym simulator is unavailable."""
        next_state = state.copy()
        dx, dy, dtheta, dv = self.nominal_delta_numpy(state, action)
        next_state += np.array([dx, dy, dtheta, dv])
        return next_state

    def nominal_delta_numpy(
        self, state: np.ndarray, action: np.ndarray
    ) -> Tuple[float, float, float, float]:
        """Return the nominal state increment used by the simple GP data mock."""
        v_cmd, delta = action
        dx = state[3] * np.cos(state[2]) * self.dt
        dy = state[3] * np.sin(state[2]) * self.dt
        dtheta = state[3] * np.tan(delta) / self.wheelbase * self.dt
        dv = (v_cmd - state[3]) * self.velocity_gain * self.dt
        return dx, dy, dtheta, dv

    def _apply_residual_model(
        self,
        v_cmd: torch.Tensor,
        delta: torch.Tensor,
        residual_model: Optional[ResidualModel],
        use_residual_noise: bool,
        residual_disturbance: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual_model is None:
            return v_cmd, delta

        gp_input = torch.stack([v_cmd, delta], dim=1)
        mu_u, var_u = residual_model.predict(gp_input)

        u_bar_v = v_cmd - mu_u[:, 0]
        u_bar_delta = delta - mu_u[:, 1]

        if not use_residual_noise:
            return u_bar_v, u_bar_delta

        if residual_disturbance is None:
            residual_disturbance = torch.randn_like(mu_u) * torch.sqrt(var_u)
        noise_u_v = residual_disturbance[:, 0]
        noise_u_delta = residual_disturbance[:, 1]
        return u_bar_v + noise_u_v, u_bar_delta + noise_u_delta
