# InvertedPendulum：用 MC 训练价值基线，会比一步 TD 更好吗？

## 问：这轮只改了什么？

每对训练的 actor、网络、优化器、初始化种子和训练预算不变。环境为 InvertedPendulum-v5，折扣系数为 1，每局训练 critic 一次，每个种子训练 5,000 局。仅替换 critic 的回归目标：

- 一步 TD：当前奖励加下一状态的价值估计。真正失败终止时不补估；1,000 步时间上限截断时仍补估。
- MC：从当前步到这局结束实际收到的奖励总和。在第 1,000 步也不补估。

主对比固定 actor 的权重为未来回报减 V(s)，辅助对比固定为整局回报减 V(s)。这里的 MC 不改变 actor 选择哪一种回报。原 TD 结果作为配对对照，新跑 2 组 × 5 种子；最终策略使用相同的 100 个独立测试起点。随机策略和均值动作分别评估，不用最优 checkpoint 替换最终 checkpoint。

## 问：最终策略哪种更好？

![TD 与 MC 配对对比图。左列按环境步数，右列为最终测试。](td_vs_mc.png)

| actor 使用的回报 | TD 随机评估 | MC 随机评估 | TD 达 950 | MC 达 950 | TD 均值动作 | MC 均值动作 |
|---|---:|---:|---:|---:|---:|---:|
| 未来回报 | 988.66 | 962.41 | 5/5 | 4/5 | 936.24 | 1000.00 |
| 整局回报 | 300.66 | 282.03 | 1/5 | 1/5 | 258.37 | 281.74 |

| 种子 | 未来回报 TD | 未来回报 MC | 整局回报 TD | 整局回报 MC |
|---:|---:|---:|---:|---:|
| 101 | 990.04 | 822.22 | 105.62 | 37.16 |
| 202 | 1000.00 | 1000.00 | 185.38 | 68.87 |
| 303 | 953.24 | 989.82 | 49.69 | 202.21 |
| 404 | 1000.00 | 1000.00 | 1000.00 | 978.80 |
| 505 | 1000.00 | 1000.00 | 162.63 | 123.09 |

未来回报组 MC 的均值动作在所有种子上都是满分，但随机动作下种子 101 从 990.04 降到 822.22；其余有 1 胜、3 平。TD 的随机策略最后更稳，但 5 个种子不足以推断通用优劣。整局回报组两种方法最后都只有一个种子达标。

## 问：按环境步数对齐，结论一样吗？

不完全一样。只在每对配置各有数据的公共区间比较，使用上一次验证值对齐到同一环境步数，未向后外推。下面的数是曲线面积除以公共步数（越大表示该段平均验证分越高）。

| actor 使用的回报 | 共同环境步数 | TD | MC |
|---|---:|---:|---:|
| 未来回报 | 2,988,196 | 851.06 | 858.96 |
| 整局回报 | 395,110 | 308.37 | 295.17 |

未来回报组每个种子都曾连续两次验证均分达 950。该指标的中位环境步数从 TD 的 764,801 提前到 MC 的 527,999，MC 有 3 个种子更早、2 个更晚。「较早达到」和「最终仍保持」是不同指标。未来回报组末次训练环境步数均值分别是 362.0 万与 364.2 万；整局回报组是 153.9 万与 156.9 万。

## 问：MC 的回归目标更抖，策略梯度方差也更大吗？

没有在这次测量中看到。冻结每个最终策略，用相同 64 条轨迹分别计算带和不带基线的逐轨迹策略梯度；将梯度协方差矩阵对角线之和相除。数值是加基线之后还保留多少方差，越低表示相对降幅越大。

- 未来回报组：TD 平均保留 70.9%，MC 保留 61.9%；五对种子的比例都更低。
- 整局回报组：TD 保留 70.2%，MC 保留 48.6%。历史 TD 探针的起点是 70000–70063，MC 是 90000–90063，且两个方法的最终策略各自训练，只作描述，不按同一批轨迹下的直接对照解读。

每种方法都以自己的无基线版本作为分母，不能据此断言两个方法的绝对策略梯度方差谁更大，也没有直接测 critic 目标的偏差或方差。时间上限截断在主对照的训练中共出现 16,251/25,000 局（TD）和 16,195/25,000 局（MC）；截断处理本身是本实验差异的一部分，不能把观测到的变化只归于一般性的偏差／方差权衡。

## 问：代码、图和原始数据在哪里？

补跑脚本：compare_mc_baseline.py。对比图见上。逐种子结果见 [comparison.json](comparison.json)。原始运行：runs/learned_baseline_comparison/mc-20261205（含 comparison.json）；原 TD 运行保留在 runs/learned_baseline_comparison/rebuild-20261205/rtg。


## 问：怎样复现？

在仓库根目录使用已安装 PyTorch、NumPy、Matplotlib 和 Gymnasium MuJoCo 环境的 Python 运行。先生成原 TD 对照，最后一条命令生成 MC 结果和配对图。运行目录必须尚未存在；只跑短测时可对最后一条命令加 --smoke，并另用一个输出目录。

```sh
python algorithms/policy_based/reinforce/experiments/learned_baseline_comparison/run.py run --output runs/mc-td-repro/control --seeds 101 202 303 404 505 --episodes 5000 --workers 4
python algorithms/policy_based/reinforce/experiments/learned_baseline_comparison/run_rtg.py run --control-run runs/mc-td-repro/control --output runs/mc-td-repro/rtg --workers 4
python algorithms/policy_based/reinforce/experiments/learned_baseline_comparison/17_inverted_pendulum_baselines/compare_mc_baseline.py runs/mc-td-repro/rtg runs/mc-td-repro/mc --workers 4
```
