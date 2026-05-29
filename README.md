# F1TENTH MPPI Gym 算法框架

本项目包含一个专为 F1TENTH 自动驾驶赛车平台设计的高级模型预测路径积分 (MPPI) 控制框架。该框架基于官方的 `f110-gym` 环境开发，能够完美支持在极限动态行驶下的高精度轨迹跟踪，以及鲁棒的静态与动态避障。

## 算法概览 (Algorithm Overview)

本项目实现的算法代表了“数据驱动不确定性建模”与“基于采样的模型预测控制”的最前沿融合。它严格遵循了近期关于 MPPI 改进的最新学术文献。

### 1. 结合高斯过程残差的运动学自行车模型 (Kinematic Bicycle Model with GP Residuals)
前向仿真 (Forward Rollout) 中使用的核心预测模型是**运动学自行车模型**。尽管计算效率极高，但它天生存在仿真与现实之间的差距（Sim-to-real gap），例如在高速行驶时的轮胎侧滑。
为了克服这个问题，我们引入了一个基于状态转移误差训练的**高斯过程 (Gaussian Process, GP)**。
- **均值补偿 (Mean Correction):** GP 的预测均值 $\mu$ 会实时抵消自行车模型中的系统性偏差。
- **自适应探索 (Adaptive Exploration):** GP 的预测方差 $\Sigma$ 会动态缩放 MPPI 采样的协方差矩阵，确保当模型不确定性较高时，车辆会更加主动地去扩大采样探索范围。

### 2. 增强型 SVG-LP-MPPI (Enhanced SVG-LP-MPPI)
传统的 MPPI 依赖于注入纯高斯白噪声，这会导致物理执行器（舵机/电机）的高频抖动，并在面对障碍物时发生灾难性的“平均化”行为（例如计算出了既想从左边绕又想从右边绕的动作，取平均后直接撞上障碍物）。我们通过以下方式解决了这些问题：
- **低通滤波采样 (LP-MPPI):** 我们不再使用纯白噪声，而是将采样得到的扰动序列通过一个数字巴特沃斯低通滤波器。这确保了生成的转向和速度指令平滑且物理上可执行。
- **Stein 变分梯度下降 (SVG-MPPI):** 当接近拓扑结构上的分叉点（如赛道中央的障碍物）时，SVGD 会被用于将少量“引导粒子 (Guide particles)”坍缩为一个绝对安全的单一模式（例如强制“从左侧绕过”）。然后，MPPI 的全局采样便会围绕这个拓扑安全的标称模式展开。

### 3. 风险感知代价函数 (Risk-Aware Cost Formulation - CVaR)
代价函数负责对 $N$ 条并行采样的轨迹进行评估：
1.  **状态代价 (State Cost):** 计算与最优极速赛车线 (Raceline) 的欧氏距离和航向偏差。
2.  **避障代价 (Obstacle Cost):** 对撞上静态赛道边界（考虑车身尺寸膨胀）或动态障碍物未来预测轨迹的路线施加极高的惩罚。
3.  **风险感知 (CVaR):** 遵循 Risk-Aware MPPI (RA-MPPI) 论文的设定，我们不再使用标准的“期望代价”来评估分布，而是显式地计算**条件风险价值 (Conditional Value-at-Risk, CVaR)**。这意味着控制器会着重评估表现最差的那 $(1-\alpha)\%$ 的轨迹的期望代价，从而在面对低概率碰撞事件时表现得极其保守和安全。

## 核心执行流程 (Execution Flow)
1. 接收 `f110-gym` 的位姿和激光雷达 (LiDAR) 数据。
2. 访问 GP 模型获取模型不确定性。
3. 利用 SVGD 驱动引导粒子进行多峰值寻优 (Mode-seeking)。
4. 采样 $N$ 个控制序列（经过低通滤波）。
5. 使用 PyTorch 并行地对 $N$ 条轨迹进行前向仿真 (Forward Rollout)。
6. 评估代价 (CVaR + Raceline 跟踪 + 避障)。
7. 应用信息论权重，计算出最优控制序列。
8. 提取 $u_0^*$ 并送入 `env.step()` 执行。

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
