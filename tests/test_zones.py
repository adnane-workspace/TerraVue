"""Verify zone aggregation using only synthetic local GeoTIFFs and model outputs."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.geospatial.zones import _digest, summarize_zone


def _tile(root: Path, site: str, row: int, col: int, *, uncertain: bool,
          t1_class: str = "AnnualCrop", t2_class: str = "Forest") -> Path:
    folder = root / site
    folder.mkdir(parents=True)
    left, top = 500000 + 640 * col, 3701280 - 640 * row
    sources = {}
    for label in ("t1_rgb", "t2_rgb", "t1_scl", "t2_scl"):
        rgb = label.endswith("rgb")
        path = folder / f"{label}.tif"
        with rasterio.open(path, "w", driver="GTiff", width=64 if rgb else 32,
                           height=64 if rgb else 32, count=3 if rgb else 1,
                           dtype="uint8", crs="EPSG:32629",
                           transform=from_origin(left, top, 10 if rgb else 20,
                                                 10 if rgb else 20)) as dataset:
            dataset.write(np.full((3 if rgb else 1, 64 if rgb else 32,
                                   64 if rgb else 32), 100 if rgb else 4,
                                  dtype=np.uint8))
        sources[label] = {"path": str(path), "sha256": _digest(path)}
    report = {"date_t1": "2024-05-05", "date_t2": "2025-05-25",
              "sources": sources,
              "grid": {"crs": "EPSG:32629", "gsd_m": 10.0,
                       "tile_size_px": [64, 64],
                       "bounds_m": [left, top - 640, left + 640, top]},
              "t1": {"classe": t1_class, "a_verifier": uncertain},
              "t2": {"classe": t2_class, "a_verifier": uncertain}}
    analysis = folder / "analysis.json"
    analysis.write_text(json.dumps(report), encoding="utf-8")
    return analysis


def _square(root: Path) -> list[Path]:
    return [_tile(root, f"MA{index + 1:03}", index // 2, index % 2,
                  uncertain=index == 0,
                  t2_class="AnnualCrop" if index == 3 else "Forest")
            for index in range(4)]


def test_summarizes_four_adjacent_tiles_with_honest_f4_bounds(tmp_path):
    paths = _square(tmp_path)
    result = summarize_zone(paths, "zone_1")
    assert result["grille_tuiles"] == [2, 2]
    assert result["surface_emprise_km2"] == 1.6384
    assert result["transitions_de_classe_candidates"] == 3
    t1 = result["surfaces_par_date"]["t1"]
    assert t1["tuiles_a_verifier"] == 1
    assert t1["classes"]["AnnualCrop"] == {
        "surface_predite_km2": 1.6384,
        "borne_basse_f4_km2": 1.2288,
        "borne_haute_f4_km2": 1.6384,
    }
    assert result["surfaces_par_date"]["t2"]["classes"]["Forest"] == {
        "surface_predite_km2": 1.2288,
        "borne_basse_f4_km2": 0.8192,
        "borne_haute_f4_km2": 1.2288,
    }
    assert "pas des intervalles statistiques" in result["limite"]


def test_rejects_missing_cell_and_duplicate_tile(tmp_path):
    paths = _square(tmp_path)
    with pytest.raises(ValueError, match="incomplète"):
        summarize_zone(paths[:3], "zone_1")
    with pytest.raises(ValueError, match="plusieurs fois"):
        summarize_zone([paths[0], paths[0]], "zone_1")


def test_rejects_different_dates_and_tampered_source(tmp_path):
    paths = _square(tmp_path)
    report = json.loads(paths[1].read_text(encoding="utf-8"))
    report["date_t2"] = "2025-06-01"
    paths[1].write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="dates ou le CRS"):
        summarize_zone(paths, "zone_1")
    report["date_t2"] = "2025-05-25"
    paths[1].write_text(json.dumps(report), encoding="utf-8")
    source = Path(report["sources"]["t2_rgb"]["path"])
    source.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="absente ou modifiée"):
        summarize_zone(paths, "zone_1")


def test_existing_distant_sites_cannot_be_presented_as_one_zone():
    root = Path(__file__).resolve().parents[1]
    paths = [root / "results" / "bitemporal" / site / "analysis.json"
             for site in ("MA001", "MA003", "MA004", "MA006")]
    if not all(path.is_file() for path in paths):
        pytest.skip("Pilote local absent")
    with pytest.raises(ValueError, match="dates ou le CRS|non alignées|incomplète"):
        summarize_zone(paths, "zone_invalide")
