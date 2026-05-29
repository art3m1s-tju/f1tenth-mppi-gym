from typing import Any, Dict, Optional, Tuple

import torch


class GPResidualModel:
    """
    Gaussian Process residual model over a fixed sliding window buffer.

    The current scaffold preserves the existing lightweight exact-GP behavior:
    inputs are control commands ``[v_cmd, delta]`` and outputs are residuals
    ``[w_v, w_delta]`` input-channel uncertainty terms used by the rollout
    model as ``u_bar = u - f_mu(u)``. This matches the GP-RA-MPPI paper's
    online compensation step and deliberately does not model state residuals.
    """

    def __init__(self, cfg: Dict[str, Any], device: str = "cpu") -> None:
        self.cfg = cfg["gp"]
        self.device = device
        self.input_dim = 2
        self.output_dim = 2

        self.max_buffer: int = self.cfg["max_buffer"]
        self.sigma_noise: float = self.cfg["sigma_noise"]
        self.length_scale: float = self.cfg["length_scale"]

        self.X: Optional[torch.Tensor] = None
        self.Y: Optional[torch.Tensor] = None
        self.cholesky_factors: Optional[list[torch.Tensor]] = None

    def rbf_kernel(self, X1: torch.Tensor, X2: torch.Tensor) -> torch.Tensor:
        """Compute the RBF kernel matrix."""
        dist = torch.cdist(X1, X2, p=2.0).pow(2)
        return torch.exp(-dist / (2 * self.length_scale**2))

    def add_data(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Add one or more samples to the residual buffer."""
        x = x.to(self.device)
        y = y.to(self.device)
        if self.X is None or self.Y is None:
            self.X = x
            self.Y = y
        else:
            self.X = torch.cat([self.X, x], dim=0)[-self.max_buffer :]
            self.Y = torch.cat([self.Y, y], dim=0)[-self.max_buffer :]
        self._factor_kernels()

    def _factor_kernels(self) -> None:
        """Precompute one Cholesky factor per input channel GP."""
        if self.X is None:
            return

        n = self.X.shape[0]
        eye = torch.eye(n, device=self.device)
        factors = []
        for channel in range(self.output_dim):
            x_channel = self.X[:, channel : channel + 1]
            kernel = self.rbf_kernel(x_channel, x_channel) + (self.sigma_noise**2) * eye
            factors.append(torch.linalg.cholesky(kernel + 1e-6 * eye))
        self.cholesky_factors = factors

    def predict(self, X_test: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict residual mean and variance for ``[v_cmd, delta]`` inputs."""
        X_test = X_test.to(self.device)
        batch_size = X_test.shape[0]

        if self.X is None or self.cholesky_factors is None or self.Y is None:
            mu = torch.zeros(batch_size, self.output_dim, device=self.device)
            var = torch.ones(batch_size, self.output_dim, device=self.device) * (
                self.sigma_noise**2
            )
            return mu, var

        means = []
        variances = []
        for channel, cholesky in enumerate(self.cholesky_factors):
            x_train = self.X[:, channel : channel + 1]
            y_train = self.Y[:, channel : channel + 1]
            x_test = X_test[:, channel : channel + 1]
            K_star = self.rbf_kernel(x_test, x_train)
            alpha = torch.cholesky_solve(y_train, cholesky)
            means.append(K_star @ alpha)

            solved = torch.cholesky_solve(K_star.T, cholesky)
            var_scalar = 1.0 - (K_star * solved.T).sum(dim=-1)
            variances.append(var_scalar.clamp(min=1e-6).unsqueeze(-1))

        return torch.cat(means, dim=1), torch.cat(variances, dim=1)
