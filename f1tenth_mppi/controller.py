from typing import Any, Dict, Optional

import numpy as np
import torch

from f1tenth_mppi.costs import RacingCost
from f1tenth_mppi.dynamics import KinematicBicycleDynamics
from f1tenth_mppi.gp import GPResidualModel
from f1tenth_mppi.noise import LowPassNoiseSampler


class MPPIController:
    """
    Enhanced risk-aware SVG-LP-MPPI controller scaffold.

    This class now composes the paper-level building blocks instead of owning
    every implementation detail directly: dynamics, cost, LP noise sampling,
    and GP residual modeling are separate modules with stable APIs.
    """

    def __init__(self, cfg: Dict[str, Any], device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = device

        self.T: int = cfg["mppi"]["T"]
        self.N: int = cfg["mppi"]["N"]
        self.K: int = cfg["mppi"]["K"]
        self.lambda_: float = cfg["mppi"]["lambda_"]
        self.dt: float = cfg["mppi"]["dt"]
        self.sampling_variance_scale: float = cfg["mppi"].get(
            "sampling_variance_scale", 1.0
        )

        self.gp = GPResidualModel(cfg, device=device)
        self.dynamics = KinematicBicycleDynamics(cfg, device=device)
        self.cost = RacingCost(cfg, device=device)
        self.noise_sampler = LowPassNoiseSampler(cfg, device=device)
        self.nominal_seq: torch.Tensor = torch.zeros(self.T, 2, device=self.device)
        self.control_weights = torch.tensor(
            cfg["cost"].get("w_control", [1.0, 1.0]),
            dtype=torch.float32,
            device=self.device,
        )
        self.action_low = torch.tensor(
            [cfg["env"]["min_speed"], -cfg["env"]["max_steering"]],
            dtype=torch.float32,
            device=self.device,
        )
        self.action_high = torch.tensor(
            [cfg["env"]["max_speed"], cfg["env"]["max_steering"]],
            dtype=torch.float32,
            device=self.device,
        )
        self.base_noise_std = torch.tensor(
            cfg["mppi"]["noise_std"],
            dtype=torch.float32,
            device=self.device,
        )
        self.mode_cov_seq: Optional[torch.Tensor] = None

    def get_lp_noise(self) -> torch.Tensor:
        """Compatibility wrapper for the extracted LP noise sampler."""
        if self.mode_cov_seq is None:
            return self.noise_sampler.sample()
        return self.noise_sampler.sample(
            covariance_seq=self.mode_cov_seq.detach().cpu().numpy()
        )

    def rollout(
        self, state: torch.Tensor, action_seqs: torch.Tensor, use_noise: bool = True
    ) -> torch.Tensor:
        """Compatibility wrapper for the extracted dynamics rollout."""
        return self.dynamics.rollout(
            state,
            action_seqs,
            residual_model=self.gp,
            use_residual_noise=use_noise,
        )

    def risk_rollout(self, state: torch.Tensor, action_seqs: torch.Tensor) -> torch.Tensor:
        """RA-MPPI disturbed rollout with Sigma_w = diag(GP variance)."""
        flat_actions = action_seqs.reshape(-1, 2)
        _, flat_variance = self.gp.predict(flat_actions)
        variance = flat_variance.reshape(action_seqs.shape)
        disturbances = torch.randn_like(action_seqs) * torch.sqrt(variance)
        return self.dynamics.rollout(
            state,
            action_seqs,
            residual_model=self.gp,
            use_residual_noise=True,
            residual_disturbances=disturbances,
        )

    def compute_cost(
        self,
        states: torch.Tensor,
        raceline: torch.Tensor,
        obstacles: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compatibility wrapper for the extracted racing cost."""
        return self.cost.compute(states, raceline, obstacles)

    def run_svgd(
        self,
        state: torch.Tensor,
        raceline: torch.Tensor,
        obstacles: Optional[torch.Tensor],
    ) -> None:
        """Run SVG-MPPI guide transport and select the lowest-cost mode."""
        num_particles = self.cfg["svgd"]["num_particles"]
        local_samples = self.cfg["svgd"].get("local_samples", 32)
        local_noise_std = torch.tensor(
            self.cfg["svgd"].get("local_noise_std", self.cfg["mppi"]["noise_std"]),
            dtype=torch.float32,
            device=self.device,
        )

        guide_particles = self.nominal_seq.unsqueeze(0).repeat(num_particles, 1, 1)
        std_tensor = torch.tensor(self.cfg["mppi"]["noise_std"], device=self.device)
        guide_particles = (
            guide_particles + torch.randn_like(guide_particles) * std_tensor * 0.5
        )
        history = [guide_particles.clone()]

        for _ in range(self.cfg["svgd"]["num_iter"]):
            guide_particles = self._transport_guide_particles(
                state,
                raceline,
                obstacles,
                guide_particles,
                local_samples,
                local_noise_std,
            )
            guide_particles = self.clamp_actions(guide_particles)
            history.append(guide_particles.clone())

        with torch.no_grad():
            states = self.rollout(state, guide_particles, use_noise=False)
            final_costs = self.compute_cost(states, raceline, obstacles)
            best_idx = final_costs.argmin()
            self.nominal_seq = guide_particles[best_idx].clone()
            transport = torch.stack([item[best_idx] for item in history], dim=0)
            self.mode_cov_seq = self._fit_mode_covariance(transport)

    def _fit_mode_covariance(self, transport: torch.Tensor) -> torch.Tensor:
        """Fit one 2x2 covariance matrix per horizon step from SVG transport."""
        centered = transport - transport.mean(dim=0, keepdim=True)
        denom = max(1, transport.shape[0] - 1)
        cov = torch.einsum("ltd,lte->tde", centered, centered) / denom
        base_var = self.base_noise_std**2
        min_cov = torch.diag(0.01 * base_var).expand(self.T, 2, 2)
        max_var = base_var.view(1, 2)
        diag = torch.diagonal(cov, dim1=-2, dim2=-1)
        scale = torch.minimum(torch.ones_like(diag), max_var / (diag + 1e-8))
        cov = cov * torch.sqrt(scale[:, :, None] * scale[:, None, :])
        return cov + min_cov

    def _transport_guide_particles(
        self,
        state: torch.Tensor,
        raceline: torch.Tensor,
        obstacles: Optional[torch.Tensor],
        guide_particles: torch.Tensor,
        local_samples: int,
        local_noise_std: torch.Tensor,
    ) -> torch.Tensor:
        """Modified SVG-MPPI surrogate-gradient update from local samples."""
        num_particles = guide_particles.shape[0]
        eps = torch.randn(
            num_particles,
            local_samples,
            self.T,
            2,
            device=self.device,
        ) * local_noise_std
        candidates = guide_particles[:, None, :, :] + eps
        flat_candidates = candidates.reshape(num_particles * local_samples, self.T, 2)
        flat_candidates = self.clamp_actions(flat_candidates)

        states = self.rollout(state, flat_candidates, use_noise=False)
        costs = self.compute_cost(states, raceline, obstacles).view(
            num_particles, local_samples
        )
        shifted = costs - costs.min(dim=1, keepdim=True)[0]
        weights = torch.exp(-shifted / self.lambda_)
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)

        inv_var = 1.0 / (local_noise_std.view(1, 1, 1, 2) ** 2 + 1e-8)
        score = eps * inv_var
        direction = (weights[:, :, None, None] * score).sum(dim=1)
        return guide_particles + self.cfg["svgd"]["lr"] * direction

    def clamp_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return torch.maximum(torch.minimum(actions, self.action_high), self.action_low)

    def compute_importance_cost(
        self,
        nominal_actions: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """Williams et al. special-case covariance-variable MPPI correction."""
        nu = self.sampling_variance_scale
        eps_quad = (noise**2 * self.control_weights).sum(dim=(1, 2))
        cross = (nominal_actions.unsqueeze(0) * noise * self.control_weights).sum(
            dim=(1, 2)
        )
        control_quad = (
            nominal_actions.unsqueeze(0) ** 2 * self.control_weights
        ).sum(dim=(1, 2))
        return 0.5 * (1.0 - 1.0 / nu) * eps_quad + cross + 0.5 * control_quad

    def compute_cvar(self, risk_costs: torch.Tensor, alpha: float) -> torch.Tensor:
        if alpha <= 0.0:
            return risk_costs.mean(dim=1)
        tail_count = max(1, int(np.ceil((1.0 - alpha) * risk_costs.shape[1])))
        sorted_costs, _ = torch.sort(risk_costs, dim=1, descending=True)
        return sorted_costs[:, :tail_count].mean(dim=1)

    def compute_weights(self, costs: torch.Tensor) -> torch.Tensor:
        beta = costs.min()
        weights = torch.exp(-1.0 / self.lambda_ * (costs - beta))
        return weights / (weights.sum() + 1e-8)

    def get_action(
        self,
        state: np.ndarray,
        raceline: np.ndarray,
        obstacles: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run one MPPI control iteration and return ``[v_cmd, delta]``."""
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device)
        raceline_tensor = torch.tensor(raceline, dtype=torch.float32, device=self.device)
        obs_tensor = (
            torch.tensor(obstacles, dtype=torch.float32, device=self.device)
            if obstacles is not None
            else None
        )

        self.run_svgd(state_tensor, raceline_tensor, obs_tensor)

        noise = self.get_lp_noise()
        actions = self.clamp_actions(self.nominal_seq.unsqueeze(0) + noise)
        effective_noise = actions - self.nominal_seq.unsqueeze(0)

        states_nom = self.rollout(state_tensor, actions, use_noise=False)
        S_tau = self.compute_cost(states_nom, raceline_tensor, obs_tensor)
        S_tau = S_tau + self.compute_importance_cost(self.nominal_seq, effective_noise)

        actions_rep = actions.repeat_interleave(self.K, dim=0)
        states_rep = self.risk_rollout(state_tensor, actions_rep)
        L_tau = self.compute_cost(states_rep, raceline_tensor, obs_tensor)

        L_tau = L_tau.view(self.N, self.K)
        alpha = self.cfg["mppi"].get("cvar_alpha", 0.95)
        cvar_costs = self.compute_cvar(L_tau, alpha)

        weight_nominal = self.cfg["mppi"].get("A", 0.1)
        weight_risk = self.cfg["mppi"].get("B", 0.9)
        total_costs = weight_nominal * S_tau + weight_risk * cvar_costs

        weights = self.compute_weights(total_costs)

        optimal_seq = self.nominal_seq + (
            weights.view(-1, 1, 1) * effective_noise
        ).sum(dim=0)
        optimal_seq = self.clamp_actions(optimal_seq)

        action = optimal_seq[0].detach().cpu().numpy()
        u_init = torch.zeros_like(optimal_seq[-1:])
        self.nominal_seq = torch.cat([optimal_seq[1:], u_init], dim=0)

        return action
