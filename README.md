# World Models on CarRacing

World Models (Ha and Schmidhuber, 2018) on the Gymnasium CarRacing-v3 environment. Work in progress, so far the data pipeline and the VAE.

1. `collect_data.py`: 1000 random rollouts, frames resized to 64x64
2. `preprocess_data.py`: drops the first 50 frames of each rollout and packs all frames into one array
3. `train_VAE.py`: trains the convolutional VAE (32 dim latent space)
4. `encode_data.py`: encodes every frame to its latent mu and logvar

`worksheet.ipynb` has the plots: reconstructions, training curves and interpolation in the latent space. `checkpoints/VAE/best.pt` is a trained VAE.

Needs PyTorch and `pip install -r requirements.txt`.
