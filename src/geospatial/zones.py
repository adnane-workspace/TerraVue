"""Aggregate adjacent, verified bitemporal tiles without claiming pixel-level change."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from src.config import EUROSAT_CLASSES, PROJECT_ROOT
from src.geospatial.bitemporal import load_aligned_pair


SOURCES = ("t1_rgb", "t1_scl", "t2_rgb", "t2_scl")


def _digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _source_paths(report: dict, root: Path) -> dict[str, Path]:
    paths = {}
    for name in SOURCES:
        record = report.get("sources", {}).get(name)
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError(f"Source {name} absente du rapport.")
        path = Path(record["path"])
        if not path.is_absolute():
            path = root / path
        if not path.is_file() or _digest(path).lower() != record.get("sha256", "").lower():
            raise ValueError(f"Source {name} absente ou modifiée : {path}")
        paths[name] = path
    return paths


def _tile(path: Path, root: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(report, dict):
        raise ValueError(f"Rapport invalide : {path}")
    first, second = date.fromisoformat(report["date_t1"]), date.fromisoformat(report["date_t2"])
    if second <= first:
        raise ValueError("Dates T1/T2 invalides.")
    manifest = path.parent / "sources.json"
    if manifest.is_file():
        recorded = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if (recorded["t1"]["date"][:10] != first.isoformat() or
                recorded["t2"]["date"][:10] != second.isoformat()):
            raise ValueError(f"Dates incompatibles avec le manifeste : {path}")
    for label in ("t1", "t2"):
        prediction = report[label]
        if (prediction.get("classe") not in EUROSAT_CLASSES or
                type(prediction.get("a_verifier")) is not bool):
            raise ValueError(f"Prédiction {label} invalide : {path}")
    sources = _source_paths(report, root)
    pair = load_aligned_pair(sources["t1_rgb"], sources["t2_rgb"],
                             t1_scl=sources["t1_scl"], t2_scl=sources["t2_scl"])
    grid = report["grid"]
    if (grid.get("crs") != pair.crs or grid.get("gsd_m") != pair.gsd_m or
            grid.get("tile_size_px") != [64, 64] or
            any(abs(float(a) - float(b)) > 0.01 for a, b in
                zip(grid.get("bounds_m", []), pair.bounds_m)) or
            len(grid.get("bounds_m", [])) != 4):
        raise ValueError(f"Grille du rapport incompatible avec les GeoTIFF : {path}")
    return {"path": str(path), "sha256": _digest(path), "site_id": path.parent.name,
            "date_t1": first.isoformat(), "date_t2": second.isoformat(),
            "crs": pair.crs, "bounds": pair.bounds_m,
            "t1": report["t1"], "t2": report["t2"]}


def summarize_zone(analysis_paths: list[Path], zone_id: str, *,
                   project_root: Path = PROJECT_ROOT) -> dict:
    """Require a full rectangular 10 m grid and report model-based tile areas.

    F4 bounds count flagged tiles as unknown for every class. They are not
    confidence intervals and cannot establish the area of actual change.
    """
    if len(analysis_paths) < 2:
        raise ValueError("Une zone exige au moins deux tuiles contiguës.")
    if not zone_id or not all(char.isalnum() or char in "_-" for char in zone_id):
        raise ValueError("Identifiant de zone invalide.")
    tiles = [_tile(Path(path), project_root) for path in analysis_paths]
    first = tiles[0]
    if len({tile["site_id"] for tile in tiles}) != len(tiles):
        raise ValueError("Une même tuile est présente plusieurs fois.")
    if any((tile["date_t1"], tile["date_t2"], tile["crs"]) !=
           (first["date_t1"], first["date_t2"], first["crs"]) for tile in tiles):
        raise ValueError("Les dates ou le CRS diffèrent entre les tuiles.")
    width = height = 640.0
    left = min(tile["bounds"][0] for tile in tiles)
    top = max(tile["bounds"][3] for tile in tiles)
    cells = set()
    for tile in tiles:
        x0, y0, x1, y1 = tile["bounds"]
        col = round((x0 - left) / width)
        row = round((top - y1) / height)
        expected = (left + col * width, top - (row + 1) * height,
                    left + (col + 1) * width, top - row * height)
        if any(abs(actual - target) > 0.01 for actual, target in zip(tile["bounds"], expected)):
            raise ValueError("Tuiles non alignées sur une grille contiguë de 640 m.")
        if (row, col) in cells:
            raise ValueError("Chevauchement de tuiles dans la zone.")
        cells.add((row, col))
        tile["row"], tile["col"] = row, col
    rows = max(row for row, _ in cells) + 1
    cols = max(col for _, col in cells) + 1
    if len(cells) != rows * cols:
        raise ValueError("Zone non contiguë ou incomplète : cellules manquantes.")
    area = width * height / 1_000_000
    summaries = {}
    for label in ("t1", "t2"):
        uncertain = sum(tile[label]["a_verifier"] for tile in tiles)
        classes = {}
        for name in EUROSAT_CLASSES:
            predicted = sum(tile[label]["classe"] == name for tile in tiles)
            reliable = sum(tile[label]["classe"] == name and not tile[label]["a_verifier"]
                           for tile in tiles)
            classes[name] = {"surface_predite_km2": round(predicted * area, 4),
                             "borne_basse_f4_km2": round(reliable * area, 4),
                             "borne_haute_f4_km2": round((reliable + uncertain) * area, 4)}
        summaries[label] = {"date": first[f"date_{label}"], "tuiles_a_verifier": uncertain,
                            "classes": classes}
    candidates = sum(tile["t1"]["classe"] != tile["t2"]["classe"] for tile in tiles)
    return {"zone_id": zone_id, "crs": first["crs"], "grille_tuiles": [rows, cols],
            "emprise_m": [left, top - rows * height, left + cols * width, top],
            "surface_emprise_km2": round(len(tiles) * area, 4),
            "dates": [first["date_t1"], first["date_t2"]],
            "surfaces_par_date": summaries,
            "transitions_de_classe_candidates": candidates,
            "surface_tuiles_avec_transition_candidate_km2": round(candidates * area, 4),
            "tuiles": sorted(tiles, key=lambda tile: (tile["row"], tile["col"])),
            "limite": ("Surfaces des classes prédites par tuile entière, pas une carte pixel par pixel. "
                       "Les bornes F4 traitent les tuiles signalées comme inconnues ; elles ne sont "
                       "pas des intervalles statistiques. Une transition de classe ne prouve pas "
                       "un changement réel. Relecture humaine et validation terrain nécessaires.")}
