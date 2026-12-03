# BipedalWalker 原版 REINFORCE 调参

本实验在相邻 `BipedalWalker-v3.py` 的实现基础上调参，保留教学脚本。算法仍是完整轨迹 reward-to-go 的 REINFORCE：`gamma=1`、每批一次 Adam 更新、损失按轨迹数平均；只调整学习率、每批轨迹数、初始动作标准差和网络宽度。

目标是在最多 6 小时的训练与评估预算内，得到一个**均值动作在 100 局独立测试中平均回报 ≥300** 的冻结模型。随机采样策略另作补充评估。预算结束不代表达标，未完成、失败和未达标结果都会保留。

## 运行

从仓库根目录执行，使用已经安装 PyTorch、Gymnasium/Box2D、Matplotlib、Pillow 的 `gym_env`：

```bash
/home/qian/miniconda3/envs/gym_env/bin/python \
  algorithms/policy_based/reinforce/experiments/game_practice/gym/bipedalwalker_tuning/run.py \
  run --output runs/bipedalwalker_tuning/my_experiment --hours 6
```

其他入口：

```bash
# 对已冻结的模型重做独立评估，不根据测试成绩重新选模型
/home/qian/miniconda3/envs/gym_env/bin/python \
  algorithms/policy_based/reinforce/experiments/game_practice/gym/bipedalwalker_tuning/run.py \
  evaluate runs/bipedalwalker_tuning/my_experiment

# 从已有日志重新生成报告和图表，不训练
/home/qian/miniconda3/envs/gym_env/bin/python \
  algorithms/policy_based/reinforce/experiments/game_practice/gym/bipedalwalker_tuning/run.py \
  report runs/bipedalwalker_tuning/my_experiment

# 使用固定独立种子生成演示，避免挑选最高分的一局
/home/qian/miniconda3/envs/gym_env/bin/python \
  algorithms/policy_based/reinforce/experiments/game_practice/gym/bipedalwalker_tuning/run.py \
  replay runs/bipedalwalker_tuning/my_experiment --seed 70000
```

`report.py OUTPUT` 也可以独立重绘报告。报告可以在训练期间生成；它只读取已完成的日志行，不修改训练记录或模型。

## 调参路线

初始配置为 `lr=0.001`、`batch_num=20`、`hidden_size=[64,64]`、`init_std=1.0`。

| 顺序 | 候选值 | 运行前假设 |
|---|---|---|
| 学习率 | `1e-3、3e-4、1e-4` | 检查较小更新幅度能否减轻回报震荡与策略退化 |
| 每批轨迹数 | `20、80` | 检查更多轨迹降低估计噪声的收益及更新次数减少的代价 |
| 初始标准差 | `1.0、0.5` | 检查较低初始探索是否减少动作饱和、帮助形成步态 |
| 隐藏层 | `[64,64]、[128,128]` | 最后检查容量，避免同时改变优化难度和多个参数 |

筛选用训练种子 `101`，每个候选配置从头训练到相同的 100 万环境步目标。每轮只修改一项，其余继承上轮胜出配置；相同配置复用已有结果，不做完整网格搜索。完整批次结束后才更新和检查步数预算，因此实际步数可能略超目标，日志会保留实际值。

每约 10 万环境步在固定 20 个验证种子上执行均值动作评估；按最近三个不同 checkpoint 的验证均值平均比较完成预算的候选。两个最佳配置再分别用 `101、202、303` 训练种子复核，已有运行从 `last.pt` 续训，新种子从头开始，并按共同目标步数逐轮延长。

最多 6 个 CPU 进程并行，每进程单线程。实现检查最多占用 15 分钟，筛选最多 2 小时，最后预留 45 分钟做独立测试、演示和报告，其余时间用于复核与延长；提前节省的时间可用于延长训练。连续两次验证均值 ≥300 可提前进入独立验收，但验证达标本身不算最终成功。

## 记录和结果

每轮调整先记录完整配置、参考配置和理由，完成后补充实测结果与下一步决定。初始化及环境种子、评估随机数隔离、模型状态和源码指纹用于复现。训练与验证的回报分开记录；模型续训从最新完整更新恢复，验证最佳模型仅用于选择与最终测试。

输出目录包含：

- `protocol.json`、源码快照：固定协议、种子、环境和依赖版本。
- `campaign.json`：阶段、截止时间和总体状态。
- `route.jsonl`：按时间顺序记录“改什么—为什么—结果—下一步”。
- `trials/<实验>/config.json`、`trial.json`：配置、状态和实际计算消耗。
- `training.csv`、`validation.jsonl`：每次更新指标与逐次验证结果。
- `best.pt`、`last.pt`：验证最佳模型和可续训的最新模型。
- `final/evaluation.json`：冻结模型在独立测试集上的均值动作与随机动作成绩。
- `REPORT.md`、`summary.json`、`curves.png`、`hyperparameters.png`：中文调参报告、机器可读汇总及图表。

最终测试种子不参与调参或 checkpoint 选择。报告保留所有失败和未完成实验，不用单局高分代替 100 局均值，不把不同环境步预算的分数当作公平超参数比较。均值动作通过验收也不等于随机采样策略通过验收。
