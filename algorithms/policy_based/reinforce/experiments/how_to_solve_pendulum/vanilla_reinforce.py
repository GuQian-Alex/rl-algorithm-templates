'''
This is continuous version of REINFORCE for playing Pendulum-v1
Pure vanilla REINFORCE 
'''
from pathlib import Path
import torch
from torch.distributions import Normal
import torch.nn as nn
from torch.optim import Adam
import gymnasium as gym
from torch.nn import Parameter
import numpy as np

import csv
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ACTION_METRIC_TITLES = {
    "action_std": "Action standard deviation",
    "mu_abs_mean": "Mean absolute policy mean",
    "mu_clip_rate": "Policy mean clipping rate",
    "action_clip_rate": "Action clipping rate",
}


def plot_training_log(csv_path):
    csv_path = Path(csv_path)

    # 读取 CSV，每一行转换为一个字典
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        return

    env_steps = np.array([
        int(row["env_steps"]) for row in rows
    ])

    metrics = {
        "episode_return_mean": "Training return",
        "eval_return_mean": "Evaluation return",
        "grad_norm": "Gradient norm",
        "approx_kl": "Approximate KL",
        **ACTION_METRIC_TITLES,
    }

    for metric, title in metrics.items():
        if metric in ACTION_METRIC_TITLES and metric not in fields:
            print(f"跳过 {metric}：{csv_path} 缺少该列")
            continue
        values = np.array([
            float(row[metric]) for row in rows
        ])

        x = env_steps
        y = values

        # 未评估的回合记录为 nan，只连接实际评估点
        if metric == "eval_return_mean":
            valid = ~np.isnan(y)
            x = x[valid]
            y = y[valid]

        # 每次循环创建一张独立的图
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(
            x, y, alpha=0.4, linewidth=1, label="Raw",
            marker="o" if len(y) == 1 else None,
        )

        # 回报曲线额外叠加滑动平均
        if metric in ("episode_return_mean", "eval_return_mean"):
            window = 100 if metric == "episode_return_mean" else 10

            if len(y) >= window:
                smooth = np.convolve(
                    y,
                    np.ones(window) / window,
                    mode="valid",
                )

                ax.plot(
                    x[window - 1:],
                    smooth,
                    linewidth=2,
                    label=f"Moving average ({window})",
                )

        # 梯度全为正时使用对数纵轴
        ylabel = metric
        if metric in ("mu_clip_rate", "action_clip_rate"):
            ylabel = f"{metric} (fraction)"
        if metric == "grad_norm" and np.all(y > 0):
            ax.set_yscale("log")
            ylabel = "grad_norm (log scale)"

        # 近似 KL 保留负值，增加零参考线
        if metric == "approx_kl":
            ax.axhline(0, color="gray", linestyle="--", linewidth=1)

        ax.set_title(title)
        ax.set_xlabel("env_steps")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()

        fig.tight_layout()

        # csv_path.parent 就是 CSV 所在目录
        image_path = csv_path.parent / f"{metric}.png"
        fig.savefig(image_path, dpi=200)
        plt.close(fig)

        print("图片已保存：", image_path)



def network(sizes,activation = nn.Tanh,output_activation = nn.Identity):
    layers = []
    for i in range(len(sizes)-1):
        act = activation if i < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[i],sizes[i+1]),act()]
    return nn.Sequential(*layers)


def get_distribution(policy,obs,std):
    mu = policy(obs)
    return Normal(mu,std)


@torch.no_grad()
def compute_action_metrics(dist, actions, action_low, action_high):
    """统计更新前策略与本回合原始动作；边界值不算超界。"""
    mu = dist.loc
    mu_outside = (mu < action_low) | (mu > action_high)
    action_outside = (actions < action_low) | (actions > action_high)
    return {
        # scale 是广播到各观测的 exp(log_std)，不是采样动作的经验标准差。
        "action_std": dist.scale.mean().item(),
        "mu_abs_mean": mu.abs().mean().item(),
        # 任一动作分量超界，就将该时间步计入裁剪比例。
        "mu_clip_rate": mu_outside.any(dim=-1).float().mean().item(),
        "action_clip_rate": action_outside.any(dim=-1).float().mean().item(),
    }


@torch.no_grad()
def get_action(policy, obs, std):
    dist = get_distribution(policy, obs, std)
    action = dist.sample()
    return action


@torch.no_grad()
def evaluate(policy,eval_env):
    returns = []
    for seed in range(10000,10010):
        obs,_ = eval_env.reset(seed = seed)
        ret = 0
        while True:
            obs = torch.as_tensor(obs,dtype=torch.float32)
            action_mu = policy(obs).cpu().numpy()
            obs,reward,terminated,truncated,_=eval_env.step(action_mu)
            ret += reward
            done = terminated or truncated
            if done:
                returns.append(ret)
                break
    return float(np.mean(returns))


def train(
        env_name = "Pendulum-v1",
        lr=0.001,
        epochs=10000,
        hidden_size = [32,32],
        seed = 0
        ):
    env= gym.make(env_name)
    eval_env = gym.make(env_name)
    torch.manual_seed(seed)
    act_dim = env.action_space.shape[0]
    obs_dim = env.observation_space.shape[0]
    action_low = torch.as_tensor(env.action_space.low, dtype=torch.float32)
    action_high = torch.as_tensor(env.action_space.high, dtype=torch.float32)
    policy = network([obs_dim]+hidden_size+[act_dim])

    #易错点，这里一般是用Parameter来输出log_std，真正使用的时候还需要exp处理
    log_std = Parameter(torch.zeros(act_dim))

    #注意这里的Adam参数输入的方法
    optimizer = Adam(list(policy.parameters())+[log_std],lr)
    
    env_steps = 0
    file_path = Path(__file__).resolve().parent
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = file_path/"runs"/f"{timestamp}_seed_{seed}"
    run_dir.mkdir(parents=True,exist_ok=True)
    file_path = run_dir/"training_log.csv"

    with open(file_path, "w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["env_steps",
                         "episode_return_mean",
                         "eval_return_mean",
                         "grad_norm",
                         "approx_kl",
                         *ACTION_METRIC_TITLES,
                         ])  # 表头只写一次

        for i in range(epochs):
            ep_obs = []
            ep_act = []
            ep_rew = []
            obs,_ = env.reset(seed = seed if i == 0 else None)

            while True:
                #易错点，对于cotinuous action来说，采样获取action之后是tensor，需要用.cpu().numpy()来转换成环节可接收的数组
                act = get_action(policy,torch.as_tensor(obs,dtype=torch.float32),log_std.exp()).cpu().numpy()
                
                next_obs,reward,terminated,truncated,_=env.step(act)
                env_steps += 1
                done = terminated or truncated
                ep_obs.append(obs)
                ep_act.append(act)
                ep_rew.append(reward)
                obs = next_obs

                if done:
                    ret = sum(ep_rew)
                    ep_ret = [ret]*len(ep_obs)
                    break

            #易错点，在交互采样的得到的数据必须转换成tensor之后才能用网络进行训练
            ep_ret = torch.as_tensor(ep_ret,dtype=torch.float32)
            ep_obs = torch.as_tensor(np.asarray(ep_obs),dtype=torch.float32)
            ep_act = torch.as_tensor(np.asarray(ep_act),dtype=torch.float32)
            optimizer.zero_grad()

            #有易错点，对于连续动作空间，需要去掉一个维度，用sum（dim=-1）
            old_dist = get_distribution(policy, ep_obs, log_std.exp())
            # 本回合的动作由更新前策略采样，因此这些指标也在更新前统计。
            action_metrics = compute_action_metrics(
                old_dist, ep_act, action_low, action_high
            )
            logprob = old_dist.log_prob(ep_act).sum(dim=-1)
            loss= - (logprob*ep_ret).sum()

            params = dict(policy.named_parameters())
            params["log_std"] = log_std

            before = {
            name: p.detach().clone()
            for name, p in params.items()
        }

            loss.backward()
            grad_vector = torch.cat([p.grad.detach().flatten() for p in params.values() if p.grad is not None])
            grad_norm = grad_vector.norm(2).item()

            old_logprob = logprob.detach().clone()
            optimizer.step()

            with torch.no_grad():
                new_logprob = (
                    get_distribution(policy,ep_obs,log_std.exp())
                    .log_prob(ep_act)
                    .sum(dim=-1)
                )
            approx_kl = (old_logprob - new_logprob).mean().item()
            eval_return_mean = float("nan")
            if (i+1)%10 == 0 or i == epochs - 1:
                eval_return_mean = evaluate(policy,eval_env)

            
            for name, p in params.items():
                old = before[name]
                new = p.detach()
                delta = new - old

                print(f"\n{name}, shape={tuple(p.shape)}")
                print("更新前：", old.flatten()[:5].cpu().tolist())
                print("更新后：", new.flatten()[:5].cpu().tolist())
                print(f"最大绝对变化：{delta.abs().max().item():.8e}")

            print("epoch",i,"finished, return is :",ret)
            writer.writerow([
                env_steps, ret, eval_return_mean, grad_norm, approx_kl,
                *(action_metrics[name] for name in ACTION_METRIC_TITLES),
            ])
            log_file.flush()

        env.close()
        eval_env.close()

        plot_training_log(file_path)


if __name__ == "__main__":

    for seed in [0,1,2,3,4]:
        print(f"\n开始训练:seed = {seed}")
        train(seed = seed)
