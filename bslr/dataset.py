from pathlib import Path

import numpy as np

import config
from bslr import features


def list_clips(sessions, labels=config.LABELS, data_dir=config.DATA_DIR):
    clips = []
    for session in sessions:
        for label in labels:
            folder = Path(data_dir) / session / label
            for path in sorted(folder.glob("*.npz")):
                clips.append((path, label, session))
    return clips


def hand_tracking_rate(path):
    d = np.load(path)
    left = ~np.isnan(d["left_hand"]).all(axis=(1, 2))
    right = ~np.isnan(d["right_hand"]).all(axis=(1, 2))
    return float(np.mean(left | right))


def build(clips, copies=0, rng=None, labels=config.LABELS):
    X, y, paths = [], [], []
    for path, label, _ in clips:
        raw = features.load_clip(path)
        X.append(features.clip_to_sequence(raw))
        y.append(labels.index(label))
        paths.append(path)
        for _ in range(copies):
            X.append(features.clip_to_sequence(features.augment(raw, rng), rng=rng))
            y.append(labels.index(label))
            paths.append(path)
    return np.array(X, dtype=np.float32), np.array(y), paths


def split_validation(clips, rng, fraction=config.VAL_FRACTION):
    # split by clip so augmented copies never leak into validation
    order = rng.permutation(len(clips))
    n_val = max(1, int(fraction * len(clips)))
    return [clips[i] for i in order[n_val:]], [clips[i] for i in order[:n_val]]


class Standardiser:
    def __init__(self, mean=None, std=None, min_std=0.05):
        self.mean, self.std, self.min_std = mean, std, min_std

    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.mean = flat.mean(axis=0)
        self.std = np.maximum(flat.std(axis=0), self.min_std)  # floor stops near-constant features blowing up
        return self

    def __call__(self, X):
        return (X - self.mean) / self.std
