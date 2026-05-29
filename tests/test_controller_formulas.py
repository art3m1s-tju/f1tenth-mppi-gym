import copy
import unittest

import numpy as np
import torch

from f1tenth_mppi.controller import MPPIController
from f1tenth_mppi.dynamics import KinematicBicycleDynamics
from f1tenth_mppi.gp import GPResidualModel
from f1tenth_mppi.noise import LowPassNoiseSampler
from f1tenth_mppi.residuals import estimate_input_channel_uncertainty


BASE_CFG = {
    "seed": 1,
    "mppi": {
        "T": 4,
        "N": 6,
        "K": 3,
        "lambda_": 1.0,
        "noise_std": [0.5, 0.2],
        "sampling_variance_scale": 2.0,
        "A": 0.1,
        "B": 0.9,
        "cvar_alpha": 0.5,
        "dt": 0.05,
    },
    "svgd": {
        "num_particles": 2,
        "num_iter": 1,
        "lr": 0.01,
        "local_samples": 4,
        "local_noise_std": [0.5, 0.2],
    },
    "lp_filter": {"cutoff_hz": 2.0, "order": 2},
    "gp": {"sigma_noise": 0.1, "length_scale": 1.0, "max_buffer": 20},
    "env": {
        "wheelbase": 0.33,
        "velocity_gain": 5.0,
        "max_speed": 10.0,
        "min_speed": -2.0,
        "max_steering": 0.4189,
    },
    "cost": {
        "w_raceline": 1.0,
        "w_heading": 0.5,
        "w_v": 0.1,
        "w_obs": 10.0,
        "w_control": [2.0, 3.0],
        "car_width": 0.3,
        "car_length": 0.6,
        "target_v": 1.0,
    },
}


class ControllerFormulaTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1)
        np.random.seed(1)
        self.cfg = copy.deepcopy(BASE_CFG)
        self.controller = MPPIController(self.cfg)

    def test_cvar_uses_tail_mean_and_alpha_zero_mean(self) -> None:
        costs = torch.tensor([[1.0, 2.0, 10.0, 20.0], [4.0, 5.0, 6.0, 7.0]])
        torch.testing.assert_close(
            self.controller.compute_cvar(costs, 0.0),
            torch.tensor([8.25, 5.5]),
        )
        torch.testing.assert_close(
            self.controller.compute_cvar(costs, 0.5),
            torch.tensor([15.0, 6.5]),
        )
        torch.testing.assert_close(
            self.controller.compute_cvar(costs, 0.95),
            torch.tensor([20.0, 7.0]),
        )

    def test_importance_correction_matches_williams_special_case(self) -> None:
        nominal = torch.ones(4, 2)
        noise = torch.full((2, 4, 2), 0.1)
        correction = self.controller.compute_importance_cost(nominal, noise)

        weights = torch.tensor([2.0, 3.0])
        eps_quad = ((noise[0] ** 2) * weights).sum()
        cross = (nominal * noise[0] * weights).sum()
        control_quad = ((nominal**2) * weights).sum()
        expected = 0.5 * (1.0 - 0.5) * eps_quad + cross + 0.5 * control_quad
        torch.testing.assert_close(correction, torch.tensor([expected, expected]))

    def test_gp_predicts_input_channel_uncertainty(self) -> None:
        gp = GPResidualModel(self.cfg)
        x = torch.tensor([[1.0, 0.1], [2.0, -0.2]])
        y = torch.tensor([[0.05, 0.01], [0.10, -0.02]])
        gp.add_data(x, y)
        mu, var = gp.predict(x)
        self.assertEqual(mu.shape, (2, 2))
        self.assertEqual(var.shape, (2, 2))
        self.assertTrue(torch.all(var > 0))
        self.assertLess(torch.max(torch.abs(mu - y)).item(), 0.02)

    def test_gp_channel_variances_are_independent(self) -> None:
        gp = GPResidualModel(self.cfg)
        x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
        y = torch.zeros(3, 2)
        gp.add_data(x, y)
        _, var = gp.predict(torch.tensor([[0.0, 20.0]]))
        self.assertLess(var[0, 0].item(), 0.05)
        self.assertGreater(var[0, 1].item(), 0.5)

    def test_lowpass_sampler_uses_hz_cutoff_shape(self) -> None:
        sampler = LowPassNoiseSampler(self.cfg)
        noise = sampler.sample()
        self.assertEqual(tuple(noise.shape), (6, 4, 2))

    def test_lowpass_sampler_accepts_covariance_sequence(self) -> None:
        sampler = LowPassNoiseSampler(self.cfg)
        cov = np.tile(np.eye(2)[None, :, :], (self.cfg["mppi"]["T"], 1, 1))
        cov[:, 0, 1] = 0.05
        cov[:, 1, 0] = 0.05
        noise = sampler.sample(covariance_seq=cov)
        self.assertEqual(tuple(noise.shape), (6, 4, 2))

    def test_small_control_step_runs(self) -> None:
        raceline = np.array(
            [[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [2.0, 0.0, 0.0, 1.0]]
        )
        action = self.controller.get_action(np.array([0.0, 0.0, 0.0, 0.0]), raceline)
        self.assertEqual(action.shape, (2,))
        self.assertLessEqual(action[0], self.cfg["env"]["max_speed"])
        self.assertGreaterEqual(action[0], self.cfg["env"]["min_speed"])
        self.assertEqual(tuple(self.controller.mode_cov_seq.shape), (4, 2, 2))

    def test_risk_rollout_uses_explicit_disturbance_path(self) -> None:
        state = torch.tensor([0.0, 0.0, 0.0, 0.0])
        actions = torch.zeros(2, self.cfg["mppi"]["T"], 2)
        states = self.controller.risk_rollout(state, actions)
        self.assertEqual(tuple(states.shape), (2, self.cfg["mppi"]["T"], 4))

    def test_numpy_step_matches_nominal_delta(self) -> None:
        dynamics = KinematicBicycleDynamics(self.cfg)
        state = np.array([1.0, 2.0, 0.2, 0.5])
        action = np.array([1.5, 0.1])
        delta = np.array(dynamics.nominal_delta_numpy(state, action))
        np.testing.assert_allclose(dynamics.step_numpy(state, action), state + delta)

    def test_gauss_newton_recovers_input_channel_uncertainty(self) -> None:
        dynamics = KinematicBicycleDynamics(self.cfg)
        state = np.array([0.0, 0.0, 0.0, 1.0])
        action = np.array([1.2, 0.05])
        true_w = np.array([0.15, -0.01])
        next_state = dynamics.step_numpy(state, action + true_w)

        estimate = estimate_input_channel_uncertainty(
            dynamics.step_numpy,
            state,
            action,
            next_state,
            num_iter=4,
        )
        np.testing.assert_allclose(estimate, true_w, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
