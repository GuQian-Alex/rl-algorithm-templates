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


def train(env_name = "Pendulum-v1",lr=0.001,epochs=5000,hidden_size = [32,32]):
    env= gym.make(env_name)
    eval_env = gym.make(env_name)
    act_dim = env.action_space.shape[0]
    obs_dim = env.observation_space.shape[0]
    policy = network([obs_dim]+hidden_size+[act_dim])

    #易错点，这里一般是用Parameter来输出log_std，真正使用的时候还需要exp处理
    log_std = Parameter(torch.zeros(act_dim))

    #注意这里的Adam参数输入的方法
    optimizer = Adam(list(policy.parameters())+[log_std],lr)
    
    env_steps = 0
    file_path = Path(__file__).resolve().parent
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = file_path/timestamp
    run_dir.mkdir(parents=True,exist_ok=True)
    file_path = run_dir/"training_log.csv"

    with open(file_path, "w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["env_steps",
                         "episode_return_mean",
                         "eval_return_mean",
                         "grad_norm",
                         "approx_kl",
                         ])  # 表头只写一次

        for i in range(epochs):
            ep_obs = []
            ep_act = []
            ep_rew = []
            obs,_ = env.reset()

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
            logprob = get_distribution(policy,ep_obs,log_std.exp()).log_prob(ep_act).sum(dim=-1)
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
            writer.writerow([env_steps,ret,eval_return_mean,grad_norm,approx_kl])
            log_file.flush()

        env.close()
        eval_env.close()


if __name__ == "__main__":
    train()
