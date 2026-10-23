import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pathlib 
import random


class FramesDataset(Dataset):
    def __init__(self, frames, offsets, rollouts):
        self.frames = frames
        self.rollouts = rollouts
        positions = []
        for rollout in self.rollouts:
            positions.append(np.arange(offsets[rollout], offsets[rollout + 1]))

        self.positions = np.concatenate(positions)
        self.length = len(self.positions)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        pos = self.positions[index]
        frame = torch.from_numpy(np.array(self.frames[pos])).float()/255
        return frame.permute(2,0,1)


def make_loaders(data_path = "data", train_frac = 0.95, batch_size = 100, seed = 42, max_rollouts=None):
    data_dir = pathlib.Path(data_path)
    frames = np.load(data_dir / "frames.npy", mmap_mode="r")
    offsets = np.load(data_dir / "offsets.npy")
    rng = random.Random(seed) # random seeded generator

    n_rollouts = len(offsets) - 1
    # Shuffle rollouts and split training and validation dataset
    rollouts = list(range(n_rollouts))
    rng.shuffle(rollouts)

    if max_rollouts is not None :
        rollouts = rollouts[:max_rollouts]
    
    split = int(len(rollouts)*train_frac)
    train_rollouts = rollouts[:split]
    val_rollouts = rollouts[split:] 

    train_loader = DataLoader(FramesDataset(frames, offsets, train_rollouts), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(FramesDataset(frames, offsets, val_rollouts), batch_size=batch_size, shuffle=False)

    return train_loader, val_loader
    

if __name__ == "__main__":
    train, val = make_loaders()
    print(len(train.dataset))
    print(next(iter(train)).shape)
    print(train.dataset[0].shape)

    