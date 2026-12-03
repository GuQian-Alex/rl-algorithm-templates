REINFORCE 改进方法对比
Does Variance Reduction Always Improve Learning? An Empirical Study of REINFORCE

# Problem Defination
在相同的环境、策略网络和训练预算下，REINFORCE的不同方差降低方法，以及不同训练规模的调整，分别如何影响策略梯度的估计质量、训练效率、收敛表现和长期稳定性？

特别研究一个问题：训练初期效果不错，但是继续训练之后，性能反而下降。这个问题不但对普通的rl训练有价值，对于BC+RLFT的性能灾难性遗忘也有参考价值。

整个Research分为4个部分：
1. 改进方法有效性：Reward to go 和 Learned Baseline等方法是否有效？
2. 训练规模有效性：增加 bactch trajectories的总训练步数是否能改善训练？
3. 训练稳定性： 不同的方法是否存在性能退化、振荡或灾难性遗忘？
4. 机制解释：性能差异究竟来自哪里？梯度方差、梯度偏差、更新幅度，还是样本效率？

# Questions & Hypothesis

1. Reward to Go 能否改善 Vanilla REINFORCE？为什么？
   可以降低梯度估计的方差，改善学习的效率。

2. Learned Baseline 能否改善训练？为什么？
   可以降低梯度估计的方差，改善学习的效率。
   但是基于Learning的状态函数存在偏差，所以过程会比较不稳定，容易出现后期退化的问题。（但是这里只是作为baseline的话，是不是不会造成偏差。是那种TD估计的Q会造成偏差？）

3. 两种方法的结合是否更好？为什么？
   两种方法可能具有想北互补效果

4. 增大Batch能否改善训练？为什么？
   梯度估计更加稳定，但采样成本增加

5. 增加总训练步数是否有帮助？为什么？
   可能改善最终的性能，但也可能出现后期的退化。因为如果梯度方差较大的话，即使到了后期，也可能采样到随机的样本，造成随机的梯度方向，导致原本训练好的网络退化。

6. 不同方法的长期稳定性如何？
   不同方法可能具有不同的性能波动和退化特征。

# Experiment Plan

## 1. 方法型改进
   1.1 Vanilla REINFORCE 基线算法
   1.2 Reward to GO
   1.3 Learned Baseline
   1.4 RTG + Learned Baseline

## 2. 规模型改进  
   2.1 Batch Size 
   2.2 Training Budget
   2.3 Batch + Training Budget

## 3. 长期训练与性能退化分析
   3.1 训练曲线是否先上升后下降？
   3.2 不同方法的退化程度是否不同？
   3.3 梯度方差、KL、熵等指标能否解释退化？
   3.4 是否存在合理的最佳停止时机？

# Experiment Configuration

## Environment
  Env：Gymnasium Pendulum v1
  Observation dimension : 3 
  Action dimension : 1
  Action range [-2,2]
  Episode horizon : 200 steps
  Discount factory(gamma) : 0.99
  Reward ： r = -(theta^2 + 0.1 * theta_dt^2 + 0.001 * torque^2)

## Policy Network
  Actor：
  Input : 3 
  Output : mu,log_std
  Hidden Size : [64,64]
  Activation Function ： Tanh
  Optimizer :  Adam
  Policy : Squashed Gaussian
  Learning Rate ： 0.001


  Critic：
  Input : 3
  Output : 1
  Hidden Size [64,64]
  Learning Rate ： 0.001

# Experiment Details

3.1




  
   

