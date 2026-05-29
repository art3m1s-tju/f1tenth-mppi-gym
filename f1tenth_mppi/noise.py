from typing import Any, Dict, Optional

import numpy as np
import scipy.signal
import torch


class LowPassNoiseSampler:
    """Low-pass filtered action-noise sampler for LP-MPPI."""

    def __init__(self, cfg: Dict[str, Any], device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = device
        self.num_samples: int = cfg["mppi"]["N"]
        self.horizon: int = cfg["mppi"]["T"]
        self.action_dim: int = 2
        self.noise_std = np.array(cfg["mppi"]["noise_std"])
        self.dt: float = cfg["mppi"]["dt"]
        self.cutoff_hz: float = cfg["lp_filter"].get("cutoff_hz", 0.5 / self.dt * cfg["lp_filter"].get("cutoff_freq", 0.2))
        self.order: int = cfg["lp_filter"]["order"]
        self.covariance = torch.diag(
            torch.tensor(self.noise_std**2, dtype=torch.float32, device=self.device)
        )

    def sample(
        self,
        noise_std: Optional[np.ndarray] = None,
        covariance_seq: Optional[np.ndarray] = None,
    ) -> torch.Tensor:
        noise = np.random.normal(
            0, 1, size=(self.num_samples, self.horizon, self.action_dim)
        )
        if covariance_seq is not None:
            chol = np.linalg.cholesky(covariance_seq)
            noise = np.einsum("ntd,tdc->ntc", noise, chol)
        else:
            std = self.noise_std if noise_std is None else noise_std
            noise = noise * std
        b, a = scipy.signal.butter(
            self.order,
            self.cutoff_hz,
            btype="low",
            fs=1.0 / self.dt,
        )
        noise = scipy.signal.lfilter(b, a, noise, axis=1)
        return torch.tensor(noise.copy(), dtype=torch.float32, device=self.device)
