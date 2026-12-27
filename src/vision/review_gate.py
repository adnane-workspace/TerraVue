"""Image-level F4 gate calibrated against normal EuroSAT image statistics."""
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
from src.vision.config import IMAGENET_MEAN, IMAGENET_STD


def image_features(batch):
    """Describe RGB colour, contrast and texture at multiple pixel spacings."""
    rgb = batch.detach().cpu().permute(0, 2, 3, 1).numpy()
    rgb = np.rint(255 * np.clip(rgb * IMAGENET_STD + IMAGENET_MEAN, 0, 1))
    features = [rgb.mean((1, 2)), rgb.std((1, 2))]
    for q in (0.05, 0.5, 0.95):
        features.append(np.quantile(rgb, q, axis=(1, 2)))
    features.append((rgb.max(-1) - rgb.min(-1)).mean((1, 2))[:, None])
    gray = rgb.mean(-1)
    texture = []
    for axis in (1, 2):
        g = np.swapaxes(gray, axis, 2)
        for lag in (1, 2, 4, 8):
            diff = g[:, :, lag:] - g[:, :, :-lag]
            grad = np.abs(diff).mean((1, 2))
            rough = np.abs(np.diff(diff, axis=2)).mean((1, 2))
            texture.extend([np.log1p(grad), np.log((rough + .05) / (grad + .05))])
        delta = np.diff(g, axis=2)
        texture.append((delta[:, :, 1:] * delta[:, :, :-1] < 0).mean((1, 2)))
    return np.column_stack(features + texture).astype('float32')


class ImageReviewGate:
    """Distance to ten nearby training images after robust feature scaling."""
    def __init__(self, reference, threshold):
        self.center = np.median(reference, axis=0)
        self.scale = np.maximum(np.subtract(*np.percentile(reference, [75, 25], axis=0)), .001)
        self.index = NearestNeighbors(n_neighbors=10).fit((reference-self.center)/self.scale)
        self.threshold = float(threshold)

    def distances(self, features):
        return self.index.kneighbors((features-self.center)/self.scale)[0][:, -1]

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as archive:
            return cls(archive["reference"], archive["threshold"])
