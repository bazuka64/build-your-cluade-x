"""
Video VAE 訓練スクリプト (GPU + 混合精度)

実行: python train.py
"""

import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from dataset import BouncingBallDataset
from model import VideoVAE, vae_loss


def train(
    epochs=50,
    batch_size=128,
    latent_dim=64,
    lr=1e-3,
    beta=0.5,
    save_path="video_vae.pth",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True  # 最初のforward後に最速カーネルを選択

    dataset = BouncingBallDataset(size=8000)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda"),  # CPU→GPU転送を高速化
    )

    model = VideoVAE(latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 混合精度: FP16で計算してVRAMと速度を節約、勾配はFP32でスケール
    use_amp = device == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    def current_beta(epoch):
        return beta * min(1.0, epoch / 10)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = total_bce = total_kl = 0.0

        for videos in loader:
            videos = videos.to(device, non_blocking=True)  # pin_memoryと組み合わせて非同期転送

            with autocast("cuda", enabled=use_amp):  # FP16で前向き計算
                recon, mu, logvar = model(videos)

            # BCEはFP16非対応なので autocast の外でFP32計算
            loss, bce, kl = vae_loss(
                recon.float(), videos.float(), mu.float(), logvar.float(),
                beta=current_beta(epoch),
            )

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            total_bce += bce.item()
            total_kl += kl.item()

        n = len(loader)
        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"loss={total_loss/n:.1f}  bce={total_bce/n:.1f}  kl={total_kl/n:.1f}  "
            f"beta={current_beta(epoch):.2f}"
        )

    torch.save(model.state_dict(), save_path)
    print(f"\nSaved → {save_path}")


if __name__ == "__main__":
    train()
