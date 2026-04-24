"""
Video VAE — 3D畳み込みによる動画の潜在空間学習

アーキテクチャ概要 (入力: B, 1, T=8, H=32, W=32):

  Encoder:
    Conv3d (空間のみ縮小)     → B, 32,  8, 16, 16
    Conv3d (時間+空間を縮小)  → B, 64,  4,  8,  8
    Conv3d (時間+空間を縮小)  → B, 128, 2,  4,  4
    Flatten → FC → mu, logvar (各 latent_dim)

  Decoder (Encoderの逆):
    FC → Reshape            → B, 128, 2,  4,  4
    ConvTranspose3d         → B, 64,  4,  8,  8
    ConvTranspose3d         → B, 32,  8, 16, 16
    ConvTranspose3d         → B, 1,   8, 32, 32
    Sigmoid → 元の動画と同じ形

核心: Reparameterization trick
  z = mu + eps * std  (eps ~ N(0,1))
  これにより誤差逆伝播が潜在変数を通り抜けられる
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            # (B, 1, 8, 32, 32) → (B, 32, 8, 16, 16)  空間だけ1/2
            nn.Conv3d(1, 32, kernel_size=(1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.LeakyReLU(0.2),

            # (B, 32, 8, 16, 16) → (B, 64, 4, 8, 8)  時間+空間を1/2
            nn.Conv3d(32, 64, kernel_size=(2, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1)),
            nn.BatchNorm3d(64),
            nn.LeakyReLU(0.2),

            # (B, 64, 4, 8, 8) → (B, 128, 2, 4, 4)  時間+空間を1/2
            nn.Conv3d(64, 128, kernel_size=(2, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1)),
            nn.BatchNorm3d(128),
            nn.LeakyReLU(0.2),
        )
        flat = 128 * 2 * 4 * 4  # = 4096
        self.fc_mu = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        flat = 128 * 2 * 4 * 4
        self.fc = nn.Linear(latent_dim, flat)
        self.deconv = nn.Sequential(
            # (B, 128, 2, 4, 4) → (B, 64, 4, 8, 8)
            nn.ConvTranspose3d(128, 64, kernel_size=(2, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1)),
            nn.BatchNorm3d(64),
            nn.ReLU(),

            # (B, 64, 4, 8, 8) → (B, 32, 8, 16, 16)
            nn.ConvTranspose3d(64, 32, kernel_size=(2, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1)),
            nn.BatchNorm3d(32),
            nn.ReLU(),

            # (B, 32, 8, 16, 16) → (B, 1, 8, 32, 32)
            nn.ConvTranspose3d(32, 1, kernel_size=(1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.Sigmoid(),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 128, 2, 4, 4)
        return self.deconv(h)


class VideoVAE(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)
        self.latent_dim = latent_dim

    def reparameterize(self, mu, logvar):
        """訓練時: z = mu + epsilon * std (epsilon ~ N(0,I))
           推論時: z = mu (決定論的)"""
        if self.training:
            std = (0.5 * logvar).exp()
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

    @torch.no_grad()
    def sample(self, n=1, device="cpu"):
        """潜在空間から新しい動画をサンプリング"""
        z = torch.randn(n, self.latent_dim, device=device)
        return self.decoder(z)


def vae_loss(recon, x, mu, logvar, beta=1.0):
    """
    VAE損失 = 再構成誤差 + beta * KLダイバージェンス

    再構成誤差: 入力と出力のピクセルごとのBCE (なるべく元に近い動画を再現)
    KL損失:     潜在分布 N(mu, sigma) を N(0,I) に近づける (潜在空間を整理)
    beta:       KLの重み (beta-VAE; 大きいほど潜在空間が構造化される)
    """
    bce = F.binary_cross_entropy(recon.float(), x.float(), reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (bce + beta * kl) / x.size(0), bce / x.size(0), kl / x.size(0)
