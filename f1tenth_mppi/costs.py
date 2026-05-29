from typing import Any, Dict, Optional

import torch


class RacingCost:
    """Raceline tracking, speed tracking, and obstacle proximity cost."""

    def __init__(self, cfg: Dict[str, Any], device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = device

    def __call__(
        self,
        states: torch.Tensor,
        raceline: torch.Tensor,
        obstacles: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return self.compute(states, raceline, obstacles)

    def compute(
        self,
        states: torch.Tensor,
        raceline: torch.Tensor,
        obstacles: Optional[torch.Tensor],
    ) -> torch.Tensor:
        xy = states[..., :2]

        dists = torch.cdist(xy, raceline[:, :2])
        min_dists, nearest_idx = dists.min(dim=-1)
        state_cost = min_dists.sum(dim=-1) * self.cfg["cost"]["w_raceline"]

        heading_ref = raceline[nearest_idx, 2]
        heading_err = torch.atan2(
            torch.sin(states[..., 2] - heading_ref),
            torch.cos(states[..., 2] - heading_ref),
        )
        heading_cost = (heading_err**2).sum(dim=-1) * self.cfg["cost"].get("w_heading", 0.0)

        v = states[..., 3]
        target_v = self.cfg["cost"]["target_v"]
        v_cost = ((v - target_v) ** 2).sum(dim=-1) * self.cfg["cost"]["w_v"]

        obs_cost = torch.zeros_like(state_cost)
        if obstacles is not None and len(obstacles) > 0:
            obs_dists = torch.cdist(xy, obstacles)
            min_obs_dists, _ = obs_dists.min(dim=-1)
            margin = max(self.cfg["cost"]["car_width"], self.cfg["cost"]["car_length"])
            collision_penalty = torch.relu(margin - min_obs_dists)
            obs_cost = collision_penalty.sum(dim=-1) * self.cfg["cost"]["w_obs"]

        return state_cost + heading_cost + v_cost + obs_cost
