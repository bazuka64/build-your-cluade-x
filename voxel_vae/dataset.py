import numpy as np
import torch
from torch.utils.data import Dataset
import random


def make_sphere(size=32):
    r = np.random.uniform(0.28, 0.44) * size
    center = np.array([size / 2] * 3) + np.random.uniform(-1.5, 1.5, 3)
    x, y, z = np.mgrid[0:size, 0:size, 0:size]
    dist = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2)
    return (dist <= r).astype(np.float32)


def make_cube(size=32):
    half = np.random.uniform(0.2, 0.38) * size
    center = np.array([size / 2] * 3) + np.random.uniform(-1.5, 1.5, 3)
    x, y, z = np.mgrid[0:size, 0:size, 0:size]
    return (
        (np.abs(x - center[0]) <= half) &
        (np.abs(y - center[1]) <= half) &
        (np.abs(z - center[2]) <= half)
    ).astype(np.float32)


def make_cylinder(size=32):
    r = np.random.uniform(0.18, 0.32) * size
    h = np.random.uniform(0.3, 0.55) * size
    center = np.array([size / 2] * 3) + np.random.uniform(-1.5, 1.5, 3)
    x, y, z = np.mgrid[0:size, 0:size, 0:size]
    dist_xy = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    return (
        (dist_xy <= r) &
        (np.abs(z - center[2]) <= h)
    ).astype(np.float32)


def make_cone(size=32):
    r_base = np.random.uniform(0.22, 0.38) * size
    h = np.random.uniform(0.4, 0.65) * size
    center = np.array([size / 2] * 3) + np.random.uniform(-1.5, 1.5, 3)
    x, y, z = np.mgrid[0:size, 0:size, 0:size]
    z_rel = z - (center[2] - h / 2)
    r_at_z = r_base * np.clip(1.0 - z_rel / h, 0, 1)
    dist_xy = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    return (
        (dist_xy <= r_at_z) &
        (z_rel >= 0) &
        (z_rel <= h)
    ).astype(np.float32)


def make_torus(size=32):
    R = np.random.uniform(0.22, 0.32) * size
    r = np.random.uniform(0.07, 0.11) * size
    center = np.array([size / 2] * 3)
    x, y, z = np.mgrid[0:size, 0:size, 0:size]
    dist_xy = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    dist_torus = np.sqrt((dist_xy - R) ** 2 + (z - center[2]) ** 2)
    return (dist_torus <= r).astype(np.float32)


GENERATORS = [make_sphere, make_cube, make_cylinder, make_cone, make_torus]
SHAPE_NAMES = ["sphere", "cube", "cylinder", "cone", "torus"]


class VoxelDataset(Dataset):
    def __init__(self, n_samples=2000, size=32):
        self.size = size
        samples = []
        per_shape = n_samples // len(GENERATORS)
        for gen in GENERATORS:
            for _ in range(per_shape):
                voxel = gen(size=size)
                samples.append(torch.FloatTensor(voxel).unsqueeze(0))
        random.shuffle(samples)
        self.data = samples

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
