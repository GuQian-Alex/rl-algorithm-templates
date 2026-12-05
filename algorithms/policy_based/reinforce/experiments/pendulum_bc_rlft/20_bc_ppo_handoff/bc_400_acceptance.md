# Pendulum BC→RLFT：达到 −400 即停的学生

## 这次改了什么？
从随机权重重新训练，沿用第一版的训练种子、网络、96 局教师示范和优化设置。唯一变化是停止规则：每轮做 30 局闭环；均分超过 −400，且至少 27/30 局单局超过 −400，再用另外 30 个起点按同一规则复核。同一份权重两批都通过就立即停止。不按验证 MSE 寻找更好的后续权重，也不动第一版学生。

## 什么时候达标？
第 6 轮均分已到 −284.83，但单局达标只有 25/30；第 7 轮又掉回 −427.75。第 9 轮第一次通过，随即停止。

| 同一第 9 轮权重 | 平均回报 | 单局超过 −400 | 最差一局 |
|---|---:|---:|---:|
| 开发起点 | −183.84 | 29/30 | −451.35 |
| 另 30 个复核起点 | −207.11 | 27/30 | −435.37 |

−400 是停止门槛，不是均分目标。第 9 轮跨过门槛时实际均分已是 −200 左右，同批开发起点只比第一版 BC（−170.55）低 13.30 分。它是达标即停的版本，不宜称为“平均只有 −400”或与第一版能力相差很大的模型。

## 产物和复现方式是什么？
本地 `runs/pendulum-bc-rlft-student-400-v1` 保存 `bc_mean.pt` 和 `result.json`。重载权重后复跑两组 60 局，回报逐局一致。正式评估起点未动用，未启动 PPO。以下命令在仓库根目录运行，输出目录须为新目录：

```powershell
python algorithms/policy_based/reinforce/experiments/pendulum_bc_rlft/20_bc_ppo_handoff/train_bc_to_400.py runs/pendulum-bc-rlft-teacher-v1 runs/pendulum-bc-rlft-student-400-v1
```


## 最终选哪份网络作为第二个学生？
按用户指定，**第二个学生使用第 6 轮**，不是上面达标即停的第 9 轮。按同一训练种子和设置重跑到第 6 轮，第 0 至第 6 轮每个开发起点的回报与原运行完全一致。第 6 轮开发均分为 −284.83，25/30 局超过 −400；复核均分为 −298.28，22/30 局超过 −400。两组均分均高于 −400，但不满足先前“每批至少 27/30 局”的严格稳定标准；这次按指定轮次选，不再按该标准筛权重。

选定权重为 runs/pendulum-bc-rlft-student-epoch6-v1/bc_mean.pt。用同一采样数据运行 train_bc_to_400.py，并指定 --fixed-epochs 6 可复现；第 9 轮目录仍保留为对照。第一位学生权重未修改，正式评估种子未使用，未启动 PPO。

~~~powershell
python algorithms/policy_based/reinforce/experiments/pendulum_bc_rlft/20_bc_ppo_handoff/train_bc_to_400.py runs/pendulum-bc-rlft-teacher-v1 runs/pendulum-bc-rlft-student-epoch6-v1 --fixed-epochs 6
~~~
