# F1TENTH MPPI Gym Framework

This repository contains an advanced Model Predictive Path Integral (MPPI) control framework designed for the F1TENTH autonomous racing platform, utilizing the official `f110-gym`. The framework explicitly supports highly dynamic, at-the-limit trajectory tracking alongside robust static and dynamic obstacle avoidance.

## Algorithm Overview

The algorithm implemented here represents a state-of-the-art fusion of data-driven uncertainty modeling and sampling-based model predictive control. It strictly adheres to recent literature on enhanced MPPI formulations.

### 1. Kinematic Bicycle Model with GP Residuals
The core predictive model used in the forward rollouts is a **Kinematic Bicycle Model**. While computationally efficient, it inherently suffers from sim-to-real gaps (e.g., tire slip at high speeds). 
To combat this, we integrate a **Gaussian Process (GP)** trained on state-transition errors. 
- **Mean Correction:** The GP's predictive mean $\mu$ corrects systematic biases in the bicycle model.
- **Adaptive Exploration:** The GP's predictive variance $\Sigma$ dynamically scales the MPPI sampling covariance matrix, ensuring the vehicle explores more aggressively when uncertainty is high.

### 2. Enhanced SVG-LP-MPPI
Standard MPPI relies on injecting white Gaussian noise, which can lead to high-frequency actuator chattering and catastrophic "averaging" when avoiding obstacles (e.g., trying to pass both left and right simultaneously). We solve this via:
- **Low-Pass Filtered Sampling (LP-MPPI):** Instead of pure white noise, we apply a digital Butterworth low-pass filter to the sampled perturbation sequences, ensuring smooth, physically realizable steering and velocity commands.
- **Stein Variational Gradient Descent (SVG-MPPI):** When approaching a topological split (e.g., an obstacle in the middle of the track), SVGD is used to collapse a few "guide particles" into a single safe mode (e.g., strictly passing on the left). The MPPI sampling is then centered around this topologically safe nominal mode.

### 3. Risk-Aware Cost Formulation (CVaR)
The cost function evaluates each of the $N$ parallel trajectories:
1.  **State Cost:** Euclidean and heading distance to the optimal raceline.
2.  **Obstacle Cost:** High penalties for intersecting the static track bounds (expanded by car dimensions) or colliding with the predicted future states of dynamic obstacles.
3.  **Risk-Awareness (CVaR):** Following Risk-Aware MPPI (RA-MPPI), instead of taking the standard expected cost over the distribution, we explicitly compute the **Conditional Value-at-Risk (CVaR)**. This evaluates the expected cost of the worst $(1-\alpha)\%$ trajectories, making the controller highly conservative towards low-probability collision events.

## Execution Flow
1. Receive `f110-gym` pose and lidar data.
2. Query GP for model uncertainty.
3. Apply SVGD to guide particles for mode-seeking.
4. Sample $N$ control sequences (Low-pass filtered).
5. Forward rollout $N$ trajectories in parallel using PyTorch.
6. Evaluate Costs (CVaR + Raceline + Obstacles).
7. Apply information-theoretic weighting to get optimal control sequence.
8. Execute $u_0^*$ in `env.step()`.

## 环境配置与运行指南 (Quick Start)

我们强烈建议使用 **Python 3.10**（无论是 Conda 还是系统环境），以获得与 PyTorch 和 Gym 的最佳兼容性。

### 1. 环境依赖安装
首先安装核心的深度学习与科学计算库：
```bash
pip install torch numpy scipy pyyaml
```

对于底层仿真环境的依赖，由于现代 pip (>=24.1) 的构建隔离机制，直接安装较旧版本的 `gym` 可能会报错。因此，请严格按照以下顺序安装：
```bash
# 1. 短暂降级 pip 以绕过现代元数据审查规则
pip install "pip<24.1"

# 2. 禁用构建隔离安装 gym==0.19.0
pip install gym==0.19.0 --no-build-isolation

# 3. 官方 F1TENTH Gym 目前未发布至 PyPI，请从源码安装
git clone https://github.com/f1tenth/f1tenth_gym.git
cd f1tenth_gym
pip install -e .
```

### 2. 运行测试
进入本项目目录并直接执行入口文件即可：
```bash
python main_gym.py
```
> **提示 (Fallback 机制)**：如果您遇到了难以解决的 `f110-gym` 安装问题，可以直接跳过环境依赖安装中关于 gym 的部分。直接运行 `python main_gym.py`，代码会自动降级使用内部纯数学编写的 **2D 运动学仿真引擎**，终端中依然会输出每一步 MPPI 的控制指令以及耗时！
