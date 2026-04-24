import torch
from torch.utils.data import DataLoader

from dataset import VoxelDataset
from model import VoxelVAE, vae_loss


def train(epochs=60, batch_size=32, latent_dim=128, lr=1e-3, beta=1.0):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}\n")

    print("Building dataset...")
    dataset = VoxelDataset(n_samples=2000, size=32)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    print(f"  {len(dataset)} samples, {len(loader)} batches/epoch\n")

    model = VoxelVAE(latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    for epoch in range(1, epochs + 1):
        model.train()
        total, total_bce, total_kl = 0.0, 0.0, 0.0

        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss, bce, kl = vae_loss(recon, batch, mu, logvar, beta)
            loss.backward()
            optimizer.step()
            total += loss.item()
            total_bce += bce.item()
            total_kl += kl.item()

        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            n = len(dataset)
            print(
                f"epoch {epoch:3d}/{epochs}"
                f"  loss={total/n:.2f}"
                f"  bce={total_bce/n:.2f}"
                f"  kl={total_kl/n:.2f}"
            )

    torch.save(model.state_dict(), "voxel_vae.pth")
    print("\nSaved → voxel_vae.pth")
    return model


if __name__ == "__main__":
    train()
