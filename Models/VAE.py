import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, latent_dim=32, in_channels=3, channels=(32, 64, 128, 256), image_size=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.in_channels = in_channels
        self.channels = channels
        self.image_size = image_size

        STRIDE = 2
        KERNEL_SIZE = 4
        
        encoder_channels_list = [in_channels] + list(channels)
        encoder_layers = []
        for input_dim, output_dim in zip(encoder_channels_list[:-1], encoder_channels_list[1:]):
            encoder_layers.append(nn.Conv2d(input_dim, output_dim, KERNEL_SIZE, STRIDE))
            encoder_layers.append(nn.ReLU())

        self.encoder = nn.Sequential(*encoder_layers)

        with torch.no_grad() : 
            dummy_tensor = torch.zeros(1, in_channels, image_size, image_size)
            self.flat_size = self.encoder(dummy_tensor).numel()

        self.linear_mu = nn.Linear(self.flat_size, latent_dim)
        self.linear_logvar = nn.Linear(self.flat_size, latent_dim)


        decoder_channels_list = [self.flat_size] + encoder_channels_list[-2::-1]
        decoder_kernel_sizes = [5, 5, 6, 6]
        decoder_layers = [nn.Linear(latent_dim, self.flat_size), nn.Unflatten(1, (self.flat_size, 1, 1))] # create 2 layers to shape inputs from latent dim to decoder

        for i, (input_dim, output_dim, k_size) in enumerate(zip(decoder_channels_list[:-1], decoder_channels_list[1:], decoder_kernel_sizes)):
            decoder_layers.append(nn.ConvTranspose2d(input_dim, output_dim, k_size, STRIDE))
            if i < len(decoder_kernel_sizes) - 1:
                decoder_layers.append(nn.ReLU())
        decoder_layers.append(nn.Sigmoid())
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        out = self.encoder(x).flatten(1)
        return self.linear_mu(out), self.linear_logvar(out)

    def reparametrize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparametrize(mu, logvar)
        out = self.decode(z)
        return out, mu, logvar

    def loss(self, recon, x, mu, logvar, kl_tolerance=0.5):
        recon_loss = F.mse_loss(recon, x, reduction = "sum") / x.shape[0]
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        kl = torch.clamp(kl, kl_tolerance*self.latent_dim).mean()

        return recon_loss + kl, recon_loss, kl

