# Pendulum BC→RLFT：原环境三组对照

## 三组怎么比？

冻结 BC（两版）、从零 PPO、BC→PPO（两版）。在线训练均为 5 个配对种子、每种子 102,400 步；原环境 g=10，统一 50 个正式评估起点。冻结 BC 不做在线更新，基线在整个步数区间保持常数。

## 哪组更早学会、最后哪组更好？

| 组别 | 第 0 步均分 | 末次均分 | 末三次均分 | 全程平均回报（曲线面积/步数） | 末次达到 −200 的种子 |
|---|---:|---:|---:|---:|---:|
| 从零 PPO | -1341.08 | -1144.48 | -1109.04 | -1187.56 | 0/5 |
| 冻结 bc189 | -216.89 | -216.89 | -216.89 | -216.89 | 0/5 |
| 第 189 轮 BC→PPO | -216.89 | -504.89 | -545.60 | -516.04 | 1/5 |
| 冻结 bc6 | -303.71 | -303.71 | -303.71 | -303.71 | 0/5 |
| 第 6 轮 BC→PPO | -303.71 | -648.36 | -570.34 | -514.12 | 0/5 |

## 是开探索就掉分，还是更新后才变差？

零步噪声差是同权重下采样减确定性；前段低点是在前 20,480 步评估中最低的确定性均分减零步确定性均分。恢复定义为低点之后首次评估回到原均分减 10 分以内；未跌超过 10 分不判作需要恢复。

| BC 版 | 种子 | 零步噪声差 | 前段低点相对零步 | 低点步数 | 恢复步数 | 末次确定性回报 | 第一次均分到 −200（步） | 末次丢失/新增达标起点 |
|---|---:|---:|---:|---:|---|---:|---|---:|
| bc189 | 101 | +1.67 | -0.95 | 10240 | 不适用 | -269.49 | 未达到 | 13/0 |
| bc189 | 202 | +1.46 | -68.58 | 20480 | 未恢复 | -1020.86 | 未达到 | 27/0 |
| bc189 | 303 | +1.55 | -122.01 | 16384 | 81920 | -195.06 | 92160 | 0/0 |
| bc189 | 404 | +9.06 | -811.62 | 16384 | 未恢复 | -636.79 | 未达到 | 14/0 |
| bc189 | 505 | -3.28 | -281.86 | 8192 | 20480 | -402.25 | 未达到 | 14/2 |
| bc6 | 101 | -45.49 | -131.84 | 2048 | 4096 | -1222.45 | 未达到 | 23/0 |
| bc6 | 202 | -49.33 | -114.26 | 10240 | 20480 | -414.77 | 未达到 | 3/1 |
| bc6 | 303 | -47.60 | -106.96 | 16384 | 30720 | -453.50 | 未达到 | 8/0 |
| bc6 | 404 | -54.93 | -148.95 | 16384 | 51200 | -284.10 | 未达到 | 6/3 |
| bc6 | 505 | -8.42 | -91.21 | 10240 | 16384 | -866.99 | 未达到 | 17/0 |

## 相同预算下，微调相对冻结和从零分别怎样？

- 第 189 轮 BC→PPO：末次相对冻结平均 -288.01 分，1/5 个种子更高；全程相对从零平均 +671.52 分。
- 第 6 轮 BC→PPO：末次相对冻结平均 -344.65 分，1/5 个种子更高；全程相对从零平均 +673.44 分。

这里只检验原环境及这套 PPO 配置。相同权重的采样差不是策略遗忘；确定性回报在更新后下降才是退化的证据，但不单独证明原因。这一轮不推断其他任务或更长预算。

## 这轮最重要的发现是什么？
两种 BC 初始化的全程分数都明显高于从零 PPO，但终点却都低于各自的冻结基线。第 189 轮在正式起点上的零步噪声差约 +2 分，第 6 轮约 −41 分；这与训练后确定性回报降低是两件事。第 189 轮前段最差种子掉约 812 分，5 个种子里有 2 个曾明显掉分后回到原分数 10 分以内，1 个无明显跌落；第 6 轮前段五个种子都掉分，最差约 149 分，后来 5 个都曾回到原分附近，但末次 4 个仍低于冻结分数。

15 份终点 actor/critic 均已重载，末次 1,500 局确定性及采样回报全部逐局复现。图中实线是训练轨迹（五个训练种子的平均），虚线是冻结 BC；下图不混入采样分数。

![原环境 PPO 对照曲线](pendulum_stage2_curves.png)

## How can I reproduce this round?

From the repository root, use Python with Gymnasium 1.1.1, PyTorch 2.5.1 (CPU) and NumPy 2.1.3. Generate the teacher manifest and the two BC/PPO handoff checkpoints from [the previous round](../20_bc_ppo_handoff/ppo_handoff.md) and [the teacher data round](../19_teacher_dataset/teacher_dataset.md). Pass the directory containing those run folders as `runs`. Choose an output directory that does not yet exist. Add `--smoke` to the training command for a quick wiring check only (not for scoring).

```sh
python algorithms/policy_based/reinforce/experiments/pendulum_bc_rlft/21_bc_ppo_stage2/run_ppo_stage2.py runs runs/stage2-reproduction
python algorithms/policy_based/reinforce/experiments/pendulum_bc_rlft/21_bc_ppo_stage2/summarize_ppo_stage2.py runs/stage2-reproduction
```
