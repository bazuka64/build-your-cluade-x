import numpy as np
import torch
import matplotlib.pyplot as plt

from model import VoxelVAE


def _draw(ax, voxels, title, threshold=0.4):
    binary = voxels > threshold
    colors = np.where(binary, "#4a9eda", "#ffffff00")
    ax.voxels(binary, facecolors=colors, edgecolor="none", alpha=0.85)
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()


def load_model(path="voxel_vae.pth", latent_dim=128, device="cpu"):
    model = VoxelVAE(latent_dim=latent_dim).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def show_samples(path="voxel_vae.pth", n=8):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(path, device=device)

    samples = model.sample(n=n, device=device).squeeze(1).cpu().numpy()

    cols = 4
    rows = (n + cols - 1) // cols
    fig = plt.figure(figsize=(4 * cols, 4 * rows))
    fig.suptitle("Generated 3D Shapes (VAE samples)", fontsize=13)

    for i, voxel in enumerate(samples):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        _draw(ax, voxel, f"sample {i+1}")

    plt.tight_layout()
    plt.savefig("generated.png", dpi=120, bbox_inches="tight")
    plt.show()
    print("Saved → generated.png")


def show_interpolation(path="voxel_vae.pth", steps=8):
    """2つのランダムな潜在ベクトル間を補間して形状の変化を見る"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(path, device=device)

    z1 = torch.randn(1, model.latent_dim, device=device)
    z2 = torch.randn(1, model.latent_dim, device=device)

    fig = plt.figure(figsize=(3 * steps, 3))
    fig.suptitle("Latent Space Interpolation  (z1 → z2)", fontsize=13)

    with torch.no_grad():
        for i, t in enumerate(np.linspace(0, 1, steps)):
            z = (1 - t) * z1 + t * z2
            voxel = model.decoder(z).squeeze().cpu().numpy()
            ax = fig.add_subplot(1, steps, i + 1, projection="3d")
            _draw(ax, voxel, f"t={t:.2f}")

    plt.tight_layout()
    plt.savefig("interpolation.png", dpi=120, bbox_inches="tight")
    plt.show()
    print("Saved → interpolation.png")


if __name__ == "__main__":
    show_samples()
    show_interpolation()
