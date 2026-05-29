import time
from typing import Any, Dict, Optional

import gym
import numpy as np
import torch
import yaml

from mppi_controller import MPPIController


def generate_dummy_raceline(radius: float = 10.0, num_points: int = 100) -> np.ndarray:
    """
    Generates a dummy circular track for raceline tracking.

    Args:
        radius (float): The radius of the circular track.
        num_points (int): The number of points to generate.

    Returns:
        np.ndarray: A numpy array of shape (num_points, 4) containing x, y, theta, and v.
    """
    angles = np.linspace(0, 2 * np.pi, num_points)
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)
    theta = angles + np.pi / 2
    v = np.ones_like(angles) * 4.0
    return np.stack([x, y, theta, v], axis=1)


def main() -> None:
    """Main simulation loop for the F1TENTH MPPI controller."""
    print("Loading config...")
    with open('config.yaml', 'r') as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)
        
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    controller = MPPIController(cfg, device=device)
    
    # Initialize f110-gym
    try:
        env: Optional[gym.Env] = gym.make('f110_gym:f110-v0', map="Spielberg", map_ext=".png", num_agents=1)
        obs, step_reward, done, info = env.reset(np.array([[0.0, -10.0, 0.0]]))
        print("f110_gym successfully initialized.")
    except Exception as e:
        print(f"Failed to load f110_gym, falling back to dummy loop: {e}")
        env = None
        done = False
        
    raceline = generate_dummy_raceline()
    
    # Static and Dynamic obstacles setup (dummy positions)
    obstacles = np.array([
        [0.0, -5.0],
        [5.0, 5.0],
        [10.0, 0.0]
    ])
    
    # Initial State: x, y, theta, v
    state = np.array([0.0, -10.0, 0.0, 0.0]) 
    
    dt = cfg['mppi']['dt']
    wb = cfg['env']['wheelbase']

    print("Starting simulation loop...")
    for step in range(200):
        start_time = time.time()
        
        # 1. MPPI Get Optimal Action
        # Includes SVGD mode-seeking, LP-MPPI sampling, CVaR evaluation
        action = controller.get_action(state, raceline, obstacles)
        v_cmd, delta = action
        
        # Precompute nominal kinematic changes to reduce redundancy
        nominal_dx = state[3] * np.cos(state[2]) * dt
        nominal_dy = state[3] * np.sin(state[2]) * dt
        nominal_dtheta = state[3] * np.tan(delta) / wb * dt
        nominal_dv = (v_cmd - state[3]) * 5.0 * dt

        # 2. Step the Environment
        if env is not None:
            # f110-gym specific action formatting: [[steer, speed]]
            env_action = np.array([[delta, v_cmd]])
            obs, reward, done, info = env.step(env_action)
            
            # State extraction from observations
            state[0] = obs['poses_x'][0]
            state[1] = obs['poses_y'][0]
            state[2] = obs['poses_theta'][0]
            state[3] = obs['linear_vels_x'][0] 
        else:
            # Fallback Dummy Kinematic Update
            state[0] += nominal_dx
            state[1] += nominal_dy
            state[2] += nominal_dtheta
            state[3] += nominal_dv
            
        # 3. Simulate and Collect Data for GP (Learning Sim-to-Real Gap)
        # Inject simulated slip (mocking the real-world dynamics gap)
        actual_dx = nominal_dx * 0.85
        actual_dy = nominal_dy * 0.85 + 0.05
        actual_dtheta = nominal_dtheta * 0.90
        actual_dv = nominal_dv * 0.95
        
        # Calculate residuals
        res_v = actual_dv - nominal_dv
        res_theta = actual_dtheta - nominal_dtheta
        
        # Add transition to GP model to improve future residual prediction
        # The input channel to GP is [v_cmd, delta] as expected by gp_model
        gp_x = torch.tensor([[v_cmd, delta]], dtype=torch.float32)
        gp_y = torch.tensor([[res_v, res_theta]], dtype=torch.float32)
        controller.gp.add_data(gp_x, gp_y)
        
        elapsed = time.time() - start_time
        print(f"Step {step:03d} | Action: v_cmd={v_cmd:.2f}, delta={delta:.2f} | Time: {elapsed:.3f}s")
        
        # Simple dynamic obstacle movement mock
        obstacles[1] += np.array([-0.1, 0.05])
        
        if done:
            print("Environment reached a terminal state.")
            break

    print("Simulation finished.")

if __name__ == '__main__':
    main()
