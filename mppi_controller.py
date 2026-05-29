import torch
import numpy as np
import scipy.signal
from typing import Any, Dict, Optional
from gp_model import GPResidualModel

class MPPIController:
    """
    Enhanced Risk-Aware SVG-LP-MPPI Controller for F1TENTH.
    Features:
    - GP Residual Mean Correction and Variance Scaling
    - SVG-MPPI (Stein Variational Gradient Descent for topological mode-seeking)
    - LP-MPPI (Low-Pass filtered noise sequences)
    - Risk-Aware CVaR Cost Formulation
    """
    def __init__(self, cfg: Dict[str, Any], device: str = 'cpu') -> None:
        """
        Initialize the MPPI Controller.

        Args:
            cfg (Dict[str, Any]): Configuration dictionary.
            device (str): Computation device ('cpu' or 'cuda').
        """
        self.cfg = cfg
        self.device = device
        
        self.T: int = cfg['mppi']['T']
        self.N: int = cfg['mppi']['N']
        self.K: int = cfg['mppi']['K']
        self.lambda_: float = cfg['mppi']['lambda_']
        self.dt: float = cfg['mppi']['dt']
        
        self.gp = GPResidualModel(cfg, device=device)
        self.nominal_seq: torch.Tensor = torch.zeros(self.T, 2, device=self.device)  # [v_cmd, delta]
        
    def get_lp_noise(self) -> torch.Tensor:
        """
        Generates Low-Pass filtered white noise for MPPI exploration.
        Ensures smooth, physically realizable steering and velocity commands.

        Returns:
            torch.Tensor: Low-pass filtered noise of shape (N, T, 2).
        """
        std = self.cfg['mppi']['noise_std']
        cutoff = self.cfg['lp_filter']['cutoff_freq']
        order = self.cfg['lp_filter']['order']
        
        noise = np.random.normal(0, 1, size=(self.N, self.T, 2)) * np.array(std)
        b, a = scipy.signal.butter(order, cutoff, btype='low')
        
        # Apply filter along the time dimension (causal lfilter, as phase shift is accepted by the paper)
        noise = scipy.signal.lfilter(b, a, noise, axis=1)
        
        return torch.tensor(noise.copy(), dtype=torch.float32, device=self.device)
        
    def rollout(self, state: torch.Tensor, action_seqs: torch.Tensor, use_noise: bool = True) -> torch.Tensor:
        """
        Forward simulation of trajectory samples using the kinematic bicycle model,
        enhanced with GP residual correction.

        Args:
            state (torch.Tensor): Current state tensor of shape (4,).
            action_seqs (torch.Tensor): Action sequences of shape (B, T, 2).
            use_noise (bool): Whether to inject GP uncertainty noise.

        Returns:
            torch.Tensor: Predicted state trajectories of shape (B, T, 4).
        """
        B, T, _ = action_seqs.shape
        states = torch.zeros(B, T, 4, device=self.device)
        curr_state = state.unsqueeze(0).repeat(B, 1)
        
        wb = self.cfg['env']['wheelbase']
        
        for t in range(T):
            x, y, theta, v = curr_state[:, 0], curr_state[:, 1], curr_state[:, 2], curr_state[:, 3]
            v_cmd = action_seqs[:, t, 0]
            delta = action_seqs[:, t, 1]
            
            # GP Residuals (Mean correction and uncertainty scaling in the input channel)
            gp_input = torch.stack([v_cmd, delta], dim=1)
            mu_u, var_u = self.gp.predict(gp_input)
            
            # Uncertainty canceling
            u_bar_v = v_cmd - mu_u[:, 0]
            u_bar_delta = delta - mu_u[:, 1]
            
            if use_noise:
                # Add sampled disturbance from GP variance to adjust covariance
                noise_u_v = torch.randn_like(u_bar_v) * torch.sqrt(var_u[:, 0])
                noise_u_delta = torch.randn_like(u_bar_delta) * torch.sqrt(var_u[:, 1])
                u_act_v = u_bar_v + noise_u_v
                u_act_delta = u_bar_delta + noise_u_delta
            else:
                u_act_v = u_bar_v
                u_act_delta = u_bar_delta
                
            # Kinematic bicycle model update
            dx = v * torch.cos(theta)
            dy = v * torch.sin(theta)
            dtheta = v * torch.tan(u_act_delta) / wb
            dv = (u_act_v - v) * 5.0  # Simple P-controller mock for velocity tracking
            
            next_state = curr_state + self.dt * torch.stack([dx, dy, dtheta, dv], dim=1)
            curr_state = next_state
            states[:, t, :] = curr_state
            
        return states
        
    def compute_cost(self, states: torch.Tensor, raceline: torch.Tensor, obstacles: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Evaluates the State and Obstacle costs for all parallel trajectories.

        Args:
            states (torch.Tensor): Trajectories of shape (B, T, 4).
            raceline (torch.Tensor): Optimal raceline of shape (P, 4).
            obstacles (Optional[torch.Tensor]): Static/dynamic obstacles.

        Returns:
            torch.Tensor: Total cost for each trajectory, shape (B,).
        """
        xy = states[..., :2]
        
        # 1. State Cost: Euclidean distance to the optimal raceline
        dists = torch.cdist(xy, raceline[:, :2])
        min_dists, _ = dists.min(dim=-1)
        state_cost = min_dists.sum(dim=-1) * self.cfg['cost']['w_raceline']
        
        # 2. Velocity Cost: Track the target speed
        v = states[..., 3]
        target_v = self.cfg['cost']['target_v']
        v_cost = ((v - target_v)**2).sum(dim=-1) * self.cfg['cost']['w_v']
        
        # 3. Obstacle Cost: Penalize intersection with static bounds / dynamic obstacles
        obs_cost = 0.0
        if obstacles is not None and len(obstacles) > 0:
            obs_dists = torch.cdist(xy, obstacles)
            min_obs_dists, _ = obs_dists.min(dim=-1)
            margin = max(self.cfg['cost']['car_width'], self.cfg['cost']['car_length'])
            # High penalty for approaching the expanded car dimensions
            collision_penalty = torch.relu(margin - min_obs_dists)
            obs_cost = collision_penalty.sum(dim=-1) * self.cfg['cost']['w_obs']
            
        return state_cost + v_cost + obs_cost
        
    def run_svgd(self, state: torch.Tensor, raceline: torch.Tensor, obstacles: Optional[torch.Tensor]) -> None:
        """
        Stein Variational Gradient Descent (SVGD) Mode-seeking.
        Collapses a few guide particles into topologically safe nominal modes.

        Args:
            state (torch.Tensor): Current state of shape (4,).
            raceline (torch.Tensor): Optimal raceline of shape (P, 4).
            obstacles (Optional[torch.Tensor]): Obstacles.
        """
        M = self.cfg['svgd']['num_particles']
        
        # Initialize guide particles around the previous nominal sequence
        guide_particles = self.nominal_seq.unsqueeze(0).repeat(M, 1, 1)
        std_tensor = torch.tensor(self.cfg['mppi']['noise_std'], device=self.device)
        guide_particles = guide_particles + torch.randn_like(guide_particles) * std_tensor * 0.5
        guide_particles.requires_grad_(True)
        
        optimizer = torch.optim.Adam([guide_particles], lr=self.cfg['svgd']['lr'])
        
        for _ in range(self.cfg['svgd']['num_iter']):
            optimizer.zero_grad()
            # Forward rollout (differentiable)
            states = self.rollout(state, guide_particles, use_noise=False)
            costs = self.compute_cost(states, raceline, obstacles)
            costs.sum().backward()
            
            with torch.no_grad():
                grad = guide_particles.grad.view(M, self.T, 2)
                
                # SVG-MPPI removes the kernel function and log-prior terms
                # So phi is essentially the negative surrogate gradient
                phi = -grad
                guide_particles.data += self.cfg['svgd']['lr'] * phi
                
            guide_particles.grad.zero_()
            
        # Select the topologically safest nominal mode
        with torch.no_grad():
            states = self.rollout(state, guide_particles, use_noise=False)
            final_costs = self.compute_cost(states, raceline, obstacles)
            best_idx = final_costs.argmin()
            self.nominal_seq = guide_particles[best_idx].clone()
            
    def get_action(self, state: np.ndarray, raceline: np.ndarray, obstacles: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Main control loop iteration.

        Args:
            state (np.ndarray): Current state [x, y, theta, v].
            raceline (np.ndarray): Target raceline points.
            obstacles (Optional[np.ndarray]): Array of obstacles.

        Returns:
            np.ndarray: Optimal control action [v_cmd, delta].
        """
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device)
        raceline_tensor = torch.tensor(raceline, dtype=torch.float32, device=self.device)
        obs_tensor = torch.tensor(obstacles, dtype=torch.float32, device=self.device) if obstacles is not None else None
        
        # 1. SVGD to find the best nominal trajectory (mode-seeking)
        self.run_svgd(state_tensor, raceline_tensor, obs_tensor)
        
        # 2. Sample N LP-filtered noise sequences around the chosen safe mode
        noise = self.get_lp_noise()
        actions = self.nominal_seq.unsqueeze(0) + noise
        
        # Clamp actions to physical limits
        actions[:, :, 0] = torch.clamp(actions[:, :, 0], self.cfg['env']['min_speed'], self.cfg['env']['max_speed'])
        actions[:, :, 1] = torch.clamp(actions[:, :, 1], -self.cfg['env']['max_steering'], self.cfg['env']['max_steering'])
        
        # 3. CVaR Evaluation (Risk-Awareness)
        # First, evaluate the nominal cost S(tau_m) without GP variance noise
        states_nom = self.rollout(state_tensor, actions, use_noise=False)
        S_tau = self.compute_cost(states_nom, raceline_tensor, obs_tensor)
        
        # Then, evaluate the risk cost with GP variance noise
        actions_rep = actions.repeat_interleave(self.K, dim=0)  # (N*K, T, 2)
        states_rep = self.rollout(state_tensor, actions_rep, use_noise=True)
        L_tau = self.compute_cost(states_rep, raceline_tensor, obs_tensor)
        
        L_tau = L_tau.view(self.N, self.K)
        alpha = self.cfg['mppi'].get('cvar_alpha', 0.95)
        k_idx = int((1.0 - alpha) * self.K)
        
        if k_idx == 0:
            cvar_costs = L_tau.max(dim=1)[0]  # Highly conservative: take worst case
        else:
            sorted_costs, _ = torch.sort(L_tau, dim=1, descending=True)
            cvar_costs = sorted_costs[:, :k_idx].mean(dim=1)
            
        A = self.cfg['mppi'].get('A', 0.1)
        B = self.cfg['mppi'].get('B', 0.9)
        total_costs = A * S_tau + B * cvar_costs
            
        # 4. Information-Theoretic Weighting
        beta = total_costs.min()
        weights = torch.exp(-1.0 / self.lambda_ * (total_costs - beta))
        weights = weights / (weights.sum() + 1e-8)
        
        optimal_seq = (weights.view(-1, 1, 1) * actions).sum(dim=0)
        
        # 5. Extract optimal immediate action and shift nominal sequence
        action = optimal_seq[0].cpu().numpy()
        self.nominal_seq = torch.cat([optimal_seq[1:], optimal_seq[-1:]], dim=0)
        
        return action
