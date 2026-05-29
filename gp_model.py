import torch
from typing import Any, Dict, Optional, Tuple

class GPResidualModel:
    """
    Gaussian Process for Residual Prediction in PyTorch.
    Uses an Exact GP formulation over a fixed sliding window buffer.
    Predicts the sim-to-real uncertainty in the input channel based on actions.
    """
    def __init__(self, cfg: Dict[str, Any], device: str = 'cpu') -> None:
        """
        Initialize the Gaussian Process model.

        Args:
            cfg (Dict[str, Any]): Configuration dictionary containing 'gp' settings.
            device (str): Computation device ('cpu' or 'cuda').
        """
        self.cfg = cfg['gp']
        self.device = device
        self.input_dim = 2  # [v_cmd, delta]
        self.output_dim = 2  # [res_v, res_delta]
        
        self.max_buffer: int = self.cfg['max_buffer']
        self.sigma_noise: float = self.cfg['sigma_noise']
        self.length_scale: float = self.cfg['length_scale']
        
        self.X: Optional[torch.Tensor] = None
        self.Y: Optional[torch.Tensor] = None
        self.K_inv: Optional[torch.Tensor] = None
        
    def rbf_kernel(self, X1: torch.Tensor, X2: torch.Tensor) -> torch.Tensor:
        """
        Computes the RBF kernel matrix.

        Args:
            X1 (torch.Tensor): Tensor of shape (N, D).
            X2 (torch.Tensor): Tensor of shape (M, D).

        Returns:
            torch.Tensor: Kernel matrix of shape (N, M).
        """
        dist = torch.cdist(X1, X2, p=2.0).pow(2)
        return torch.exp(-dist / (2 * self.length_scale**2))
        
    def add_data(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """
        Add a new transition to the GP buffer to learn the sim-to-real gap.

        Args:
            x (torch.Tensor): Input tensor of shape (1, 2).
            y (torch.Tensor): Target tensor of shape (1, 2).
        """
        x = x.to(self.device)
        y = y.to(self.device)
        if self.X is None or self.Y is None:
            self.X = x
            self.Y = y
        else:
            # Maintain a sliding window buffer for computational efficiency
            self.X = torch.cat([self.X, x], dim=0)[-self.max_buffer:]
            self.Y = torch.cat([self.Y, y], dim=0)[-self.max_buffer:]
        self._compute_kinv()
        
    def _compute_kinv(self) -> None:
        """
        Precomputes the inverse kernel matrix for the current buffer.
        """
        if self.X is not None:
            N = self.X.shape[0]
            K = self.rbf_kernel(self.X, self.X) + (self.sigma_noise**2) * torch.eye(N, device=self.device)
            # Add jitter for numerical stability
            K += 1e-6 * torch.eye(N, device=self.device)
            self.K_inv = torch.linalg.inv(K)
            
    def predict(self, X_test: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict residual mean and variance.

        Args:
            X_test (torch.Tensor): Input tensor of shape (B, 2) representing [v_cmd, delta].

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 
                mu (B, 2) - Mean correction for the control input.
                var (B, 2) - Uncertainty scaling for MPPI sampling.
        """
        X_test = X_test.to(self.device)
        B = X_test.shape[0]
        
        if self.X is None or self.K_inv is None or self.Y is None:
            mu = torch.zeros(B, self.output_dim, device=self.device)
            var = torch.ones(B, self.output_dim, device=self.device) * (self.sigma_noise**2)
            return mu, var
            
        K_star = self.rbf_kernel(X_test, self.X)
        mu = K_star @ self.K_inv @ self.Y
        
        # Variance computation: K** - K* K^-1 K*^T
        # Since K_star_star is 1.0 for RBF kernel on the diagonal, we compute it efficiently:
        var_scalar = 1.0 - (K_star @ self.K_inv * K_star).sum(dim=-1)
        
        # Clamp variance to prevent negative values due to numerical precision, and broadcast to output dim
        var = var_scalar.clamp(min=1e-6).unsqueeze(-1).repeat(1, self.output_dim)
        
        return mu, var
