import pathlib
import numpy as np
from tqdm import tqdm
SKIP_FRAMES = 50

def preprocess(data_path = "data"):
    data_dir = pathlib.Path(data_path)
    paths = sorted(data_dir.glob("rollout_*.npz"))
    total_frames = 0
    lengths = []
    # first pass for shape
    for path in tqdm(paths, desc="Fetching rollout lengths"):
        rollout = np.load(path)
        obs = rollout["obs"]
        length = len(obs[SKIP_FRAMES:]) #skip the first 50 initialization frames
        lengths.append(length)
        total_frames += length 
    
    out = np.lib.format.open_memmap(filename=data_dir / "frames.npy", mode="w+", dtype=np.uint8, shape=(total_frames, 64, 64, 3))
    pos = 0
    offsets = []
    # second pass to load
    for path, length in tqdm(zip(paths, lengths), total=len(paths), desc="Writing preprocessed data"):
        obs = np.load(path)["obs"]
        obs = obs[SKIP_FRAMES:]
        out[pos : pos + length] = obs
        offsets.append(pos)
        pos += length
    offsets.append(pos)
    out.flush()
    np.save(data_dir / "offsets.npy", np.array(offsets))

if __name__ == "__main__":
    preprocess()
