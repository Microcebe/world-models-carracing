import numpy as np
import gymnasium as gym
import os
from PIL import Image

env = gym.make("CarRacing-v3")
os.makedirs("data", exist_ok=True)

ITERATIONS = 1000
STEPS = 1000

for i in range(ITERATIONS):
    obs, info = env.reset(seed=i)
    frames, actions = [], []
    for t in range(STEPS):
        if t%20 == 0:
            a = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(a)
        frames.append(np.array(Image.fromarray(obs).resize((64, 64))))
        actions.append(a)
        if terminated or truncated:
            break
    np.savez_compressed(f"data/rollout_{i}.npz",
                        obs = np.array(frames, dtype=np.uint8),
                        actions = np.array(actions))
    if i%50 == 0:
        print(f"Iterations done : {i}/{ITERATIONS}\n")
env.close()