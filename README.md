# F1TENTH MPPI Gym

这是一个面向 F1TENTH 的 Model Predictive Path Integral Control (MPPI) 论文复现工程。当前目标不是宣称已经完整复现实验结果，而是提供一个结构清晰、可运行、可测试的代码骨架，用于逐步复现和对比以下方向：

- Williams et al. 2015 经典 MPPI 与 covariance-variable importance sampling
- LP-MPPI: rollout 前对控制扰动进行低通滤波
- GP-RA-MPPI: 输入通道不确定性建模、GP mean compensation、GP variance risk rollout
- SVG-MPPI: guide particles、mode seeking、transport history adaptive covariance

当前代码可以在 `f110-gym` 中运行；如果 simulator 依赖不可用，会自动降级到内部 kinematic bicycle fallback。

## 当前状态

已实现：

- 模块化包结构 `f1tenth_mppi/`
- 经典 MPPI 信息论权重、receding horizon warm start
- Williams 2015 special-case importance correction
- LP-MPPI 采样前低通滤波，`cutoff_hz` 按物理 Hz 解释
- kinematic bicycle batched rollout
- GP input-channel residual model: `[v, delta] -> [w_v, w_delta]`
- GP-RA-MPPI 风险子轨迹，显式使用 `Sigma_w = diag(f_sigma2(u))`
- empirical CVaR tail mean，以及 `A*S + B*CVaR` weighted objective variant
- SVG-MPPI guide particle transport、target mode selection、逐时间步 `2x2` adaptive covariance fitting
- Gauss-Newton input-channel uncertainty estimator，用于离线从 transition logs 生成 GP 训练标签
- unit tests 覆盖 MPPI 公式、CVaR、GP 通道独立性、LP sampler、SVG covariance、risk rollout、GN residual、fallback dynamics

仍需补齐：

- 真实 raceline/map boundary/LiDAR obstacle pipeline
- 论文实验所需日志、指标、lap completion、collision rate、tracking error 等记录
- RA-MPPI 原始约束形式 `CVaR <= Cu`
- LP filtered correlated noise 下完整 likelihood-ratio correction
- 真实 F1TENTH transition logs 的离线 GP 训练流程

## 架构

```text
.
├── main_gym.py                 # demo/simulator entrypoint
├── config.yaml                 # default experiment/config parameters
├── f1tenth_mppi/
│   ├── __init__.py
│   ├── config.py               # config loading and validation
│   ├── controller.py           # MPPI / LP / RA / SVG orchestration
│   ├── costs.py                # racing cost terms
│   ├── dynamics.py             # kinematic bicycle rollout and fallback step
│   ├── gp.py                   # independent-channel GP residual model
│   ├── noise.py                # LP-MPPI noise sampler
│   └── residuals.py            # Gauss-Newton input-channel residual estimator
├── tests/
│   └── test_controller_formulas.py
├── mppi_controller.py          # backward-compatible import wrapper
├── gp_model.py                 # backward-compatible import wrapper
├── requirements.txt
├── requirements-f110.txt
└── references/                 # local paper PDFs
```

`MPPIController` 负责组织一次控制迭代：

1. 使用 SVG-MPPI guide particles 更新 nominal sequence 和 adaptive covariance。
2. 采样控制扰动，并在 rollout 前做低通滤波。
3. clamp 控制输入到车辆约束。
4. nominal rollout 计算任务代价 `S`。
5. risk rollout 使用 GP variance 构造 `Sigma_w` 并估计 CVaR。
6. 使用 `A*S + B*CVaR` 得到 trajectory cost。
7. 用 MPPI softmax 权重更新控制序列。
8. 输出第一步控制，并平移 horizon。

## 算法说明

### 经典 MPPI

控制序列更新采用：

```text
w_m = exp(-(S_tilde_m - beta) / lambda) / sum_j exp(...)
U <- U + sum_m w_m * epsilon_m
```

其中 `S_tilde` 包含任务代价和 Williams 2015 special-case importance correction：

```text
0.5 * (1 - nu^-1) * eps^T R eps
+ u^T R eps
+ 0.5 * u^T R u
```

注意：当前该 correction 对 LP-filtered correlated noise 和 action clamp 后的截断分布仍是近似实现。

### LP-MPPI

`LowPassNoiseSampler` 先采样高斯控制扰动，再用 Butterworth filter 沿 horizon/time 维过滤。配置项：

```yaml
lp_filter:
  cutoff_hz: 2.0
  order: 2
```

`cutoff_hz` 使用 `fs = 1 / dt`，因此是物理频率，不是 Nyquist 归一化频率。

### GP-RA-MPPI

当前采用 GP-RA-MPPI 论文中的 input-channel uncertainty 形式：

```text
x_{k+1} = f(x_k, u_k + w_k)
```

`GPResidualModel` 学习：

```text
[v, delta] -> [w_v, w_delta]
```

在线 rollout 分两层：

- nominal rollout: `u_bar = u - f_mu(u)`
- risk rollout: `u_bar + delta_w`, `delta_w ~ N(0, diag(f_sigma2(u)))`

真实复现时，应使用 `f1tenth_mppi.residuals.estimate_input_channel_uncertainty()` 从 `(x_k, u_k, x_{k+1})` 日志离线估计 `w_hat`，再训练 GP。`main_gym.py` 中的 mock GP 更新默认关闭。

### SVG-MPPI

当前实现的是 SVG-MPPI 风格的 modified guide-particle transport，不是标准 SVGD/SV-MPC。标准 SVGD 需要 kernel 和 repulsive term；本项目的 SVG-MPPI 路径使用局部采样和指数权重 surrogate update，使 guide particles 聚合到某个 mode peak。

随后从 best guide particle 的 transport history 估计逐时间步 `2x2` covariance matrix sequence，并用于下一轮 LP sampling。

## 配置

主要配置位于 [config.yaml](config.yaml)。

关键字段：

- `seed`: numpy/torch random seed
- `mppi.T`: horizon length
- `mppi.N`: nominal rollout samples
- `mppi.K`: risk sub-rollouts per nominal trajectory
- `mppi.lambda_`: MPPI temperature
- `mppi.noise_std`: base control noise std `[speed, steering]`
- `mppi.A`, `mppi.B`: nominal cost and risk cost weights
- `mppi.cvar_alpha`: empirical CVaR confidence level
- `svgd.*`: guide particle transport settings
- `lp_filter.cutoff_hz`: LP-MPPI cutoff frequency in Hz
- `gp.mock_online_updates`: demo-only mock GP online update switch, default `false`
- `env.*`: vehicle and f110-gym settings
- `cost.*`: tracking, heading, velocity, obstacle, and control weights

## 安装

建议使用 Python 3.10。

核心依赖：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

可选安装 `f110-gym`：

```bash
source .venv/bin/activate
pip install -r requirements-f110.txt

mkdir -p .venv/src
git clone https://github.com/f1tenth/f1tenth_gym.git .venv/src/f1tenth_gym
pip install -e .venv/src/f1tenth_gym
```

如果旧版 `gym==0.19.0` 构建失败，可重试：

```bash
pip install gym==0.19.0 --no-build-isolation
```

## 运行

运行 demo：

```bash
source .venv/bin/activate
python main_gym.py
```

如果 `f110-gym` 初始化成功，会使用 simulator。否则会 fallback 到内部 kinematic bicycle loop。

默认 simulator 地图是 `config.yaml` 中的 `env.map: vegas`。`f110-gym` 还内置 `berlin`、`skirk`、`levine`。

## 测试

```bash
source .venv/bin/activate
python -m unittest discover -s tests
```

当前测试覆盖：

- MPPI importance correction
- CVaR tail mean
- independent-channel GP mean/variance
- LP sampler shape and covariance sequence input
- SVG adaptive covariance sequence
- explicit GP variance risk rollout
- kinematic fallback consistency
- Gauss-Newton input-channel uncertainty recovery

## 开发说明

`mppi_controller.py` 和 `gp_model.py` 只是兼容旧导入路径。新代码应优先从 `f1tenth_mppi` 导入：

```python
from f1tenth_mppi import MPPIController, KinematicBicycleDynamics, load_config
```

当前 `main_gym.py` 是 demo runner，不是最终论文实验 runner。后续建议新增 `experiments/` 或 `scripts/` 来管理：

- raceline/map loading
- logged transition dataset processing
- GP offline training
- ablation experiments: MPPI, LP-MPPI, RA-MPPI, GP-RA-MPPI, SVG-MPPI
- metrics and result serialization

## References

本仓库的 `references/` 目录包含当前实现所参考的论文 PDF。主要参考：

- Model Predictive Path Integral Control using Covariance Variable Importance Sampling
- Low-pass sampling in Model Predictive Path Integral Control
- Performance Enhanced Risk-Aware MPPI Using Gaussian Process for Robust Mobile Robot Control
- Stein Variational Guided Model Predictive Path Integral Control
