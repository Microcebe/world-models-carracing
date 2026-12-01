
import torch
import numpy as np
import pathlib
from Models.VAE import VAE
from tqdm import tqdm

def encode_datasets(data_path, model):
    data_dir = pathlib.Path(data_path)
    frames = np.load(data_dir / "frames.npy", mmap_mode="r")

    total_frames = frames.shape[0]

    mu = np.empty((total_frames, model.latent_dim), dtype=np.float32)
    logvar = np.empty_like(mu)

    chunk_size = 1000

    model.eval()
    
    with torch.no_grad():
        for start in tqdm(range(0, total_frames, chunk_size)):
            chunk = frames[start : start + chunk_size]
            chunk = torch.from_numpy(np.array(chunk)).float()/255
            chunk = chunk.permute(0, 3, 1, 2)
            
            mu_chunk, logvar_chunk = model.encode(chunk)

            mu[start : start + len(chunk)] = mu_chunk.numpy()
            logvar[start : start + len(chunk)] = logvar_chunk.numpy()

    np.save(data_dir / "mu.npy", mu)
    np.save(data_dir / "logvar.npy", logvar)

if __name__ == "__main__":
    final_run_path = pathlib.Path("runs/VAE/vae_2026-11-14_11_41/")
    model = VAE()
    model.load_state_dict(torch.load(final_run_path / "best.pt", weights_only=True))
    data_path = "data"
    encode_datasets(data_path, model)


            
        

            


    

