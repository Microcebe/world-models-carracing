import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader 



class FramesDataset(Dataset):
    def __init__(self, data_paths):
        frames = []
        for path in data_paths:
            rollout = np.load(path)
            obs = rollout["obs"]
            obs = obs[50:]
            frames.append(obs)

        self.frames = np.concatenate(frames)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame = self.frames[index]
        frame = torch.from_numpy(frame).float()/255
        return frame.permute(2,0,1)

if __name__ == "__main__":
    d = FramesDataset(["data/rollout_0.npz", "data/rollout_1.npz", "data/rollout_2.npz"])
    print(len(d))
    print(d[0].shape)
    print(d[0].min(), d[0].max())

    