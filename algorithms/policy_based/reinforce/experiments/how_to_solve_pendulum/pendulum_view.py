
import gymnasium as gym
import numpy as np

env = gym.make("Pendulum-v1",render_mode = "human")

returns = []

for episode in range(30):
    obs, info = env.reset(seed=1000 + episode)
    episode_return = 0.0

    for t in range(200):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        episode_return += reward

        if terminated or truncated:
            break

    returns.append(episode_return)

print("Mean return:", np.mean(returns))
print("Std return:", np.std(returns, ddof=1))

env.close()
