"""
学習済み Video VAE からサンプリングして結果を確認する

生成物:
  samples.gif     — 潜在空間からランダムサンプリングした動画
  recon.gif       — テストデータの入力 vs 再構成の比較
  interpolation.gif — 2つの潜在ベクトル間を補間した動画

実行: python generate.py
"""

import numpy as np
import torch
from PIL import Image

from dataset import BouncingBallDataset, _make_video
from model import VideoVAE


def _to_uint8(tensor):
    """(1, T, H, W) float → list of (H, W) uint8 numpy"""
    frames = tensor.squeeze(0).cpu().numpy()  # (T, H, W)
    return [(f * 255).clip(0, 255).astype(np.uint8) for f in frames]


def _save_gif(frames_list, path, fps=8):
    """frames_list: list of (T, H, W) uint8 arrays → 横並びにしてGIF保存"""
    T = len(frames_list[0])
    imgs = []
    for t in range(T):
        row = np.concatenate([f[t] for f in frames_list], axis=1)  # 横に並べる
        imgs.append(Image.fromarray(row).convert("L"))
    imgs[0].save(
        path,
        save_all=True,
        append_images=imgs[1:],
        loop=0,
        duration=int(1000 / fps),
    )
    print(f"Saved → {path}")


def load_model(path="video_vae.pth", latent_dim=64, device="cpu"):
    model = VideoVAE(latent_dim=latent_dim).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def show_samples(model, device, n=6):
    """潜在空間 N(0,I) からランダムにサンプリング"""
    videos = model.sample(n=n, device=device)  # (n, 1, T, H, W)
    frames_list = [_to_uint8(videos[i]) for i in range(n)]
    _save_gif(frames_list, "samples.gif")


def show_reconstruction(model, device, n=4):
    """入力動画 vs 再構成を並べて比較"""
    raw = [torch.from_numpy(_make_video()) for _ in range(n)]
    x = torch.stack(raw).to(device)  # (n, 1, T, H, W)
    with torch.no_grad():
        recon, _, _ = model(x)

    frames_list = []
    for i in range(n):
        orig = _to_uint8(x[i])
        rec = _to_uint8(recon[i])
        # 元 / 再構成 を上下に結合
        combined = [np.concatenate([o, r], axis=0) for o, r in zip(orig, rec)]
        frames_list.append(combined)

    _save_gif(frames_list, "recon.gif")


def show_interpolation(model, device, steps=8):
    """2つのランダムな潜在ベクトル間を線形補間"""
    z1 = torch.randn(1, model.latent_dim, device=device)
    z2 = torch.randn(1, model.latent_dim, device=device)

    frames_list = []
    with torch.no_grad():
        for t in np.linspace(0, 1, steps):
            z = (1 - t) * z1 + t * z2
            video = model.decoder(z)  # (1, 1, T, H, W)
            frames_list.append(_to_uint8(video[0]))

    _save_gif(frames_list, "interpolation.gif")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device=device)

    print("サンプリング中...")
    show_samples(model, device)

    print("再構成中...")
    show_reconstruction(model, device)

    print("補間中...")
    show_interpolation(model, device)

    print("\n完了! GIFファイルを確認してください。")
