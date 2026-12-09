# World Models on CarRacing

World Models (Ha and Schmidhuber, 2018) on the Gymnasium CarRacing-v3 environment. Work in progress, so far the data pipeline and the VAE.

1. `collect_data.py`: 1000 random rollouts, frames resized to 64x64
2. `preprocess_data.py`: drops the first 50 frames of each rollout and packs all frames into one array
3. `train_VAE.py`: trains the convolutional VAE (32 dim latent space)
4. `encode_data.py`: encodes every frame to its latent mu and logvar

`worksheet.ipynb` has the plots: reconstructions, training curves and interpolation in the latent space.

## VAE results

15 epochs, Adam (lr 1e-4), batch size 100, 95/5 train/validation split by rollout (seed 42), about 31 min on one GPU. Best validation loss at epoch 14:

| Loss (per frame) | Train | Validation |
|---|---|---|
| Reconstruction | 8.17 | 9.94 |
| KL | 16.2 | 16.3 |
| Total | 24.4 | 26.2 |

- Reconstruction loss is the summed squared error over the 64x64x3 pixels, scaled to [0, 1]. On validation that is a mean squared error of about 8.1e-4 per pixel value.
- The KL term is clamped below at 16 (KL tolerance of 0.5 per latent dimension × 32 dimensions, as in the paper), so a KL near 16 is expected.

## Run

```
pip install -r requirements.txt
python collect_data.py
python preprocess_data.py
python train_VAE.py      # writes runs/VAE/<run>/log.csv, config.json and best.pt
python encode_data.py    # set final_run_path to your run folder first
```

Trained checkpoints are not in the repository (`checkpoints/` and `runs/` are ignored); `train_VAE.py` recreates them.
