"""Load two Sentinel-2 RGB tiles on one verified 10 m spatial grid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT


BAD_SCL = (0, 1, 3, 7, 8, 9, 10, 11)


@dataclass(frozen=True)
class AlignedPair:
    t1_rgb: np.ndarray
    t2_rgb: np.ndarray
    crs: str
    transform: tuple[float, ...]
    bounds_m: tuple[float, float, float, float]
    gsd_m: float


def _reference_grid(dataset: rasterio.io.DatasetReader) -> None:
    if dataset.crs is None or not dataset.crs.is_projected:
        raise ValueError("T1 doit avoir un CRS projeté en mètres.")
    if dataset.crs.linear_units not in {"metre", "meter", "metres", "meters"}:
        raise ValueError("Les unités du CRS T1 doivent être des mètres.")
    if dataset.width != 64 or dataset.height != 64:
        raise ValueError("T1 doit être une tuile géoréférencée de 64 × 64 pixels.")
    if dataset.count < 3 or any(dtype != "uint8" for dtype in dataset.dtypes[:3]):
        raise ValueError("T1 doit contenir au moins trois bandes RGB uint8.")
    affine = dataset.transform
    if not (abs(affine.a - 10) < 0.01 and abs(affine.e + 10) < 0.01
            and abs(affine.b) < 1e-8 and abs(affine.d) < 1e-8):
        raise ValueError("T1 doit utiliser une grille nord en haut à 10 m/pixel.")


def _rgb(dataset: rasterio.io.DatasetReader) -> np.ndarray:
    if dataset.count < 3 or any(dtype != "uint8" for dtype in dataset.dtypes[:3]):
        raise ValueError("Chaque acquisition doit contenir trois bandes RGB uint8.")
    bands = dataset.read((1, 2, 3), masked=True)
    if np.ma.getmaskarray(bands).any():
        raise ValueError("Pixels RGB absents dans la fenêtre T1/T2 : acquisition à revoir.")
    return np.moveaxis(np.asarray(bands), 0, -1).copy()


def _check_scl(path: Path, reference: rasterio.io.DatasetReader) -> None:
    with rasterio.open(path) as scl:
        if scl.crs is None or scl.count < 1:
            raise ValueError(f"Masque SCL sans CRS ou sans bande : {path}")
        with WarpedVRT(
            scl,
            crs=reference.crs,
            transform=reference.transform,
            width=reference.width,
            height=reference.height,
            resampling=Resampling.nearest,
        ) as aligned:
            values = aligned.read(1, masked=True)
        if np.ma.getmaskarray(values).any() or np.isin(np.asarray(values), BAD_SCL).any():
            raise ValueError(f"Nuages, ombres, neige ou pixels SCL invalides : {path}")


def load_aligned_pair(
    t1_path: Path | str,
    t2_path: Path | str,
    *,
    t1_scl: Path | str | None = None,
    t2_scl: Path | str | None = None,
) -> AlignedPair:
    """Reproject T2 onto the exact T1 grid; reject gaps and suspect SCL pixels.

    Inputs are georeferenced Sentinel-2 TCI RGB tiles. T1 fixes a 64 × 64,
    10 m/pixel projected grid. T2 may have a different CRS or pixel alignment.
    An SCL mask is optional but should be supplied for both dates in analysis.
    """
    with rasterio.open(t1_path) as t1, rasterio.open(t2_path) as t2:
        _reference_grid(t1)
        if t2.crs is None:
            raise ValueError("T2 doit avoir un CRS géoréférencé.")
        first = _rgb(t1)
        with WarpedVRT(
            t2,
            crs=t1.crs,
            transform=t1.transform,
            width=t1.width,
            height=t1.height,
            resampling=Resampling.bilinear,
            add_alpha=True,
        ) as aligned:
            second = _rgb(aligned)
        if t1_scl is not None:
            _check_scl(Path(t1_scl), t1)
        if t2_scl is not None:
            _check_scl(Path(t2_scl), t1)
        return AlignedPair(
            t1_rgb=first,
            t2_rgb=second,
            crs=t1.crs.to_string(),
            transform=tuple(t1.transform)[:6],
            bounds_m=(t1.bounds.left, t1.bounds.bottom, t1.bounds.right, t1.bounds.top),
            gsd_m=10.0,
        )
