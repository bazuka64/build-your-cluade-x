"""
合成動画データセット: バウンシングボール

1つのボールがランダムな初速で動き、壁で跳ね返る短い動画を生成する。
VAEの入出力として使う (B, 1, T, H, W) の float32 テンソル。
"""

import numpy as np
import torch
from torch.utils.data import Dataset


def _make_video(T=8, H=32, W=32, ball_r=3.0):
    """1サンプル: shape (1, T, H, W), float32 in [0, 1]"""
    # ランダムな初期位置・速度
    px = np.random.uniform(ball_r, W - ball_r)
    py = np.random.uniform(ball_r, H - ball_r)
    vx = np.random.uniform(-3.0, 3.0)
    vy = np.random.uniform(-3.0, 3.0)

    # ゼロ速度を避ける
    if abs(vx) < 0.5:
        vx = 0.5 * np.sign(vx + 1e-6)
    if abs(vy) < 0.5:
        vy = 0.5 * np.sign(vy + 1e-6)

    xs = np.arange(W, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)  # (H, W)

    frames = []
    for _ in range(T):
        # ガウシアンブロブでボールを描画
        frame = np.exp(-((grid_x - px) ** 2 + (grid_y - py) ** 2) / (2 * ball_r ** 2))
        frames.append(frame)

        # 位置を更新
        px += vx
        py += vy

        # 壁で反射
        if px < ball_r or px > W - ball_r:
            vx = -vx
            px = np.clip(px, ball_r, W - ball_r)
        if py < ball_r or py > H - ball_r:
            vy = -vy
            py = np.clip(py, ball_r, H - ball_r)

    video = np.stack(frames, axis=0)[np.newaxis]  # (1, T, H, W)
    return video.astype(np.float32)


class BouncingBallDataset(Dataset):
    def __init__(self, size=4000, T=8, H=32, W=32):
        self.size = size
        self.T = T
        self.H = H
        self.W = W

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        video = _make_video(self.T, self.H, self.W)
        return torch.from_numpy(video)
