import time
from typing import Any, Dict, Optional

import numpy as np
import torch

from f1tenth_mppi import KinematicBicycleDynamics, MPPIController, load_config

try:
    import gym
except ImportError:
    gym = None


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
    cfg: Dict[str, Any] = load_config("config.yaml")
    seed = cfg.get("seed", 12345)
    np.random.seed(seed)
    torch.manual_seed(seed)
        
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    controller = MPPIController(cfg, device=device)
    fallback_dynamics = KinematicBicycleDynamics(cfg, device=device)
    env_cfg = cfg['env']
    
    # Initialize f110-gym when the optional simulator dependency is available.
    try:
        if gym is None:
            raise ImportError("gym is not installed")
        gym_kwargs = {
            'map_ext': env_cfg.get('map_ext', '.png'),
            'num_agents': env_cfg.get('num_agents', 1),
        }
        map_name = env_cfg.get('map', 'vegas')
        if map_name != 'vegas':
            gym_kwargs['map'] = map_name
        env: Optional[Any] = gym.make(
            'f110_gym:f110-v0',
            **gym_kwargs,
        )
        initial_pose = np.array([env_cfg.get('initial_pose', [0.0, -10.0, 0.0])])
        obs, step_reward, done, info = env.reset(initial_pose)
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

    print("Starting simulation loop...")
    for step in range(env_cfg.get('max_steps', 200)):
        start_time = time.time()
        
        # 1. MPPI Get Optimal Action
        # Includes SVGD mode-seeking, LP-MPPI sampling, CVaR evaluation
        action = controller.get_action(state, raceline, obstacles)
        v_cmd, delta = action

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
            state = fallback_dynamics.step_numpy(state, action)
            
        if cfg["gp"].get("mock_online_updates", False):
            # Demo-only input-channel uncertainty mock. Paper reproduction should
            # train GP offline with Gauss-Newton estimates from logged transitions.
            w_v = 0.05 * v_cmd
            w_delta = 0.10 * delta
            gp_x = torch.tensor([[v_cmd, delta]], dtype=torch.float32)
            gp_y = torch.tensor([[w_v, w_delta]], dtype=torch.float32)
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
