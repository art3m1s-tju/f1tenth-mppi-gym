from pathlib import Path
from typing import Any, Dict, Union

import yaml


ConfigDict = Dict[str, Any]
PathLike = Union[str, Path]


def load_config(path: PathLike = "config.yaml") -> ConfigDict:
    """Load and minimally validate the MPPI YAML configuration."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Config file must contain a mapping: {config_path}")

    required_sections = ("mppi", "svgd", "lp_filter", "gp", "env", "cost")
    missing = [section for section in required_sections if section not in cfg]
    if missing:
        raise ValueError(f"Missing config section(s): {', '.join(missing)}")

    _validate_config(cfg)
    return cfg


def _validate_config(cfg: ConfigDict) -> None:
    mppi = cfg["mppi"]
    env = cfg["env"]
    cost = cfg["cost"]

    if mppi["dt"] <= 0:
        raise ValueError("mppi.dt must be positive")
    if mppi["lambda_"] <= 0:
        raise ValueError("mppi.lambda_ must be positive")
    if mppi["T"] <= 0 or mppi["N"] <= 0 or mppi["K"] <= 0:
        raise ValueError("mppi.T, mppi.N, and mppi.K must be positive")
    if not 0 <= mppi.get("cvar_alpha", 0.0) < 1:
        raise ValueError("mppi.cvar_alpha must be in [0, 1)")
    if len(mppi["noise_std"]) != 2:
        raise ValueError("mppi.noise_std must contain [speed, steering] std")
    if any(std <= 0 for std in mppi["noise_std"]):
        raise ValueError("mppi.noise_std entries must be positive")
    if cfg["svgd"]["num_particles"] <= 0 or cfg["svgd"]["num_iter"] < 0:
        raise ValueError("svgd.num_particles must be positive and num_iter non-negative")
    if cfg["svgd"].get("local_samples", 1) <= 0:
        raise ValueError("svgd.local_samples must be positive")
    cutoff_hz = cfg["lp_filter"].get("cutoff_hz")
    if cutoff_hz is not None and not 0 < cutoff_hz < 0.5 / mppi["dt"]:
        raise ValueError("lp_filter.cutoff_hz must be between 0 and Nyquist")
    if cfg["gp"]["max_buffer"] <= 0:
        raise ValueError("gp.max_buffer must be positive")
    if env["max_speed"] <= env["min_speed"]:
        raise ValueError("env.max_speed must be greater than env.min_speed")
    if env["max_steering"] <= 0:
        raise ValueError("env.max_steering must be positive")
    if len(cost.get("w_control", [])) != 2:
        raise ValueError("cost.w_control must contain two action weights")
    for section_name, section in (("cost", cost),):
        for key, value in section.items():
            if key.startswith("w_") and isinstance(value, (int, float)) and value < 0:
                raise ValueError(f"{section_name}.{key} must be non-negative")
