"""Check real spatial alignment and data-quality gates with tiny synthetic GeoTIFFs."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from scripts.bitemporal import analyze_pair
from src.geospatial.bitemporal import load_aligned_pair


def _write_rgb(path: Path, value: int, *, origin_x: int = 500000,
               origin_y: int = 3700640, size: int = 64) -> None:
    with rasterio.open(path, "w", driver="GTiff", width=size, height=size, count=3,
                       dtype="uint8", crs="EPSG:32629",
                       transform=from_origin(origin_x, origin_y, 10, 10)) as dataset:
        dataset.write(np.full((3, size, size), value, dtype=np.uint8))


def _write_scl(path: Path, value: int) -> None:
    with rasterio.open(path, "w", driver="GTiff", width=32, height=32, count=1,
                       dtype="uint8", crs="EPSG:32629",
                       transform=from_origin(500000, 3700640, 20, 20)) as dataset:
        dataset.write(np.full((1, 32, 32), value, dtype=np.uint8))


def test_aligns_t2_to_t1_and_checks_scl(tmp_path: Path) -> None:
    t1, t2 = tmp_path / "t1.tif", tmp_path / "t2.tif"
    s1, s2 = tmp_path / "s1.tif", tmp_path / "s2.tif"
    _write_rgb(t1, 100)
    _write_rgb(t2, 150, origin_x=499990, origin_y=3700650, size=66)
    _write_scl(s1, 4)
    _write_scl(s2, 4)

    pair = load_aligned_pair(t1, t2, t1_scl=s1, t2_scl=s2)
    assert pair.t1_rgb.shape == pair.t2_rgb.shape == (64, 64, 3)
    assert np.all(pair.t1_rgb == 100)
    assert np.all(pair.t2_rgb == 150)
    assert pair.crs == "EPSG:32629"
    assert pair.gsd_m == 10

    _write_scl(s2, 9)
    with pytest.raises(ValueError, match="Nuages"):
        load_aligned_pair(t1, t2, t1_scl=s1, t2_scl=s2)


def test_rejects_t2_without_spatial_overlap(tmp_path: Path) -> None:
    t1, t2 = tmp_path / "t1.tif", tmp_path / "t2.tif"
    _write_rgb(t1, 100)
    _write_rgb(t2, 150, origin_x=600000)
    with pytest.raises(ValueError, match="Pixels RGB absents"):
        load_aligned_pair(t1, t2)


def test_requires_chronological_distinct_dates(tmp_path: Path) -> None:
    path = tmp_path / "same.tif"
    with pytest.raises(ValueError, match="postérieure"):
        analyze_pair(path, path, "2025-01-01", path, path, "2024-01-01", tmp_path / "out")
    with pytest.raises(ValueError, match="distinctes"):
        analyze_pair(path, path, "2024-01-01", path, path, "2025-01-01", tmp_path / "out")


def test_rejects_dates_inconsistent_with_scene_manifest(tmp_path: Path) -> None:
    (tmp_path / "sources.json").write_text(json.dumps({
        "t1": {"date": "2024-05-05T11:00:00Z"},
        "t2": {"date": "2025-05-25T11:00:00Z"},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="ne correspondent pas"):
        analyze_pair(tmp_path / "t1.tif", tmp_path / "s1.tif", "2024-05-05",
                     tmp_path / "t2.tif", tmp_path / "s2.tif", "2025-05-26",
                     tmp_path / "out")
