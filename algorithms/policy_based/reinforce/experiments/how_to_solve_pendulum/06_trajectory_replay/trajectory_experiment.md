# Pendulum：从分数回到实际轨迹

## 分数看不出什么？

上一轮加了价值基线，但分数只能告诉我们谁更高，不能告诉我们摆杆到底是摆不上去，还是摆到顶部后稳不住。这一轮不改算法，只复现两个训练种子，再回放最终策略。

## 怎么回放来区分摆不起和稳不住？

- 复用[价值基线实验](../05_value_baseline/value_baseline_experiment.md)：batch 10、reward-to-go 和价值基线都保持不变。各训练 200,000 个环境步（100 次策略更新）。只旁路保存最终策略。
- 从原有的 10 个固定初始状态分别回放两个策略，动作使用策略输出的均值，不采样。每局 200 步、10 秒，CSV 保留起点和第 200 步后的终点，共 201 个状态。
- 图画第一个不在顶部 15° 范围内的固定起点（评估种子 10001，初始角度 77.33°）。上图是离竖直向上还有多少度：0° 朝上，180° 朝下。下图是角速度的绝对值，不分摆动方向。
- 用 **离顶部不超过 15°** 检查是否摆上去，再用 **角速度不超过 1 rad/s** 检查有没有在顶部慢下来。这两个阈值用于读图，不是 Gym 的成功定义。

## 怎样复现？（从仓库根目录）

```bash
python algorithms/policy_based/reinforce/experiments/how_to_solve_pendulum/06_trajectory_replay/trajectory_experiment.py --seed 0 --output runs/pendulum-trajectory-01
python algorithms/policy_based/reinforce/experiments/how_to_solve_pendulum/06_trajectory_replay/trajectory_experiment.py --seed 1 --output runs/pendulum-trajectory-01
python algorithms/policy_based/reinforce/experiments/how_to_solve_pendulum/06_trajectory_replay/trajectory_experiment.py --plot --output runs/pendulum-trajectory-01
```

两份训练 CSV 和旧实验逐字节校验。回放的 10 局平均分也与第 100 次更新的评估值一致。训练后期均分和最终检查点的分数是不同口径，本轮的轨迹只代表最终检查点。

## 两个策略的实际轨迹有什么区别？

![同一起始状态的摆角和角速度回放](pendulum_trajectory_replay.png)

| 最终策略 | 固定 10 局均分 | 从顶部以外起步的 8 局，摆进 15° 的局数 | 摆进 15° 且角速度降到 1 rad/s 以内 |
|---|---:|---:|---:|
| seed 0 | −1576.70 | 0/8 | 0/8 |
| seed 1 | −1060.52 | 6/8 | 1/8 |

图上两条线从同一角度 77.33° 出发。蓝线 seed 0 整局都没摆到起始角度以上（最靠近竖直向上仍是 77.33°）；橙线 seed 1 在第 4.70 秒第一次进入顶部 15°，第 7.60 秒最接近顶部，仅差 0.14°，但当时还有 2.69 rad/s，直接摆过去了。这一局在进入顶部范围时从未降到 1 rad/s 以内。

10 局中有两局一开始已经在顶部范围内，这两局两个策略都掉下来；不把它们计入从顶部以外摆上去的统计。seed 1 唯一一次从外面摆进并降速发生在第 9.45 秒，随后保持到 10 秒结束，只观察到 0.55 秒，不能据此说能长期平衡。

## 这些轨迹能说明什么？

 seed 0 目前主要卡在摆起；seed 1 已经常能摆到顶部，但多数时候没能在顶部减速。这是对这两个最终策略的描述，不是价值基线造成这些差异的因果证据。如果下一轮要再定位原因，先对照接近顶部时的力矩方向和大小，再决定要不要改训练参数。
