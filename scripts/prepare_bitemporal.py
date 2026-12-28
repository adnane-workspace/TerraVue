"""Build one cloud-free, same-footprint Sentinel-2 T1/T2 GeoTIFF pair.

Uses a fixed Morocco50 site and its 2024 scene for T1. Searches Earth Search
for a 2025 T2 scene, then exports both dates on the same 640 m footprint.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

from src.geospatial.bitemporal import BAD_SCL


MANIFEST = Path("data/external/maroc50/manifest.csv")
SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"


def _read_on_grid(href: str, crs: str, transform, size: int,
                  resampling: Resampling, indexes: tuple[int, ...]) -> np.ndarray:
    with rasterio.open(href) as source:
        if source.crs is None:
            raise ValueError(f"Source sans géoréférencement : {href}")
        with WarpedVRT(source, crs=crs, transform=transform, width=size,
                       height=size, resampling=resampling, add_alpha=True) as aligned:
            values = aligned.read(indexes, masked=True)
    if np.ma.getmaskarray(values).any():
        raise ValueError("Source ne couvrant pas toute la tuile cible")
    return np.asarray(values)


def _scene_arrays(rgb_url: str, scl_url: str, crs: str, left: float, top: float):
    rgb_transform = from_origin(left, top, 10, 10)
    scl_transform = from_origin(left, top, 20, 20)
    scl = _read_on_grid(scl_url, crs, scl_transform, 32, Resampling.nearest, (1,))
    if np.isin(scl, BAD_SCL).any():
        raise ValueError("Scène contenant nuage, ombre, neige ou pixel SCL invalide")
    rgb = _read_on_grid(rgb_url, crs, rgb_transform, 64, Resampling.bilinear,
                        (1, 2, 3))
    if rgb.dtype != np.uint8:
        raise ValueError("Le composite TCI doit être RGB uint8")
    return rgb, scl, rgb_transform, scl_transform


def _write_tif(path: Path, array: np.ndarray, crs: str, transform) -> None:
    with rasterio.open(path, "w", driver="GTiff", width=array.shape[2],
                       height=array.shape[1], count=array.shape[0],
                       dtype=array.dtype, crs=crs, transform=transform) as output:
        output.write(array)


def prepare(site_id: str, start: str, end: str, output: Path) -> Path:
    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        matches = [row for row in csv.DictReader(stream) if row["id"] == site_id]
    if len(matches) != 1:
        raise ValueError(f"Identifiant Maroc50 inconnu : {site_id}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Dossier déjà rempli : {output}")
    site = matches[0]
    if date.fromisoformat(end) < date.fromisoformat(start):
        raise ValueError("La fin de la fenêtre T2 doit suivre son début.")
    if date.fromisoformat(start) <= date.fromisoformat(site["date"][:10]):
        raise ValueError("La fenêtre T2 doit commencer après la date T1.")
    left, bottom, right, top = (float(v) for v in site["bounds_m"].split())
    if abs(right - left - 640) > 0.01 or abs(top - bottom - 640) > 0.01:
        raise ValueError("Le site Maroc50 doit couvrir 640 × 640 m")
    t1 = _scene_arrays(site["source"], site["mask"], site["crs"], left, top)
    with Image.open(Path("data/external/maroc50/tiles") / f"{site_id}.png") as original:
        if not np.array_equal(np.moveaxis(t1[0], 0, -1), np.asarray(original.convert("RGB"))):
            raise ValueError("T1 ne correspond pas exactement à la tuile Maroc50 fixée.")

    lat, lon = float(site["latitude"]), float(site["longitude"])
    query = urlencode({"collections": "sentinel-2-l2a",
                       "bbox": f"{lon-.001},{lat-.001},{lon+.001},{lat+.001}",
                       "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z", "limit": 100})
    with urlopen(f"{SEARCH_URL}?{query}", timeout=60) as reply:
        candidates = json.load(reply)["features"]
    candidates.sort(key=lambda item: (float(item["properties"].get("eo:cloud_cover")
                                           if item["properties"].get("eo:cloud_cover") is not None
                                           else 100),
                                      item["id"]))
    chosen = None
    for scene in candidates:
        try:
            assets = scene["assets"]
            t2 = _scene_arrays(assets["visual"]["href"], assets["scl"]["href"],
                               site["crs"], left, top)
        except (KeyError, ValueError, rasterio.errors.RasterioError, OSError):
            continue
        chosen = scene
        break
    if chosen is None:
        raise RuntimeError(f"Aucune scène T2 utilisable pour {site_id} dans {start}/{end}")

    output.mkdir(parents=True, exist_ok=True)
    for label, arrays in (("t1", t1), ("t2", t2)):
        rgb, scl, rgb_transform, scl_transform = arrays
        _write_tif(output / f"{label}_rgb.tif", rgb, site["crs"], rgb_transform)
        _write_tif(output / f"{label}_scl.tif", scl, site["crs"], scl_transform)
    record = {
        "site_id": site_id, "sector": site["sector"],
        "t1": {"scene": site["scene"], "date": site["date"],
               "rgb_source": site["source"], "scl_source": site["mask"]},
        "t2": {"scene": chosen["id"], "date": chosen["properties"]["datetime"],
               "rgb_source": chosen["assets"]["visual"]["href"],
               "scl_source": chosen["assets"]["scl"]["href"]},
        "grid": {"crs": site["crs"], "bounds_m": [left, bottom, right, top],
                 "gsd_m": 10, "size_px": [64, 64]},
    }
    (output / "sources.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return output / "sources.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-id", default="MA001")
    parser.add_argument("--start", default="2025-05-01")
    parser.add_argument("--end", default="2025-06-30")
    parser.add_argument("--out", type=Path, default=Path("data/external/bitemporal/MA001"))
    args = parser.parse_args()
    print(prepare(args.site_id, args.start, args.end, args.out))


if __name__ == "__main__":
    main()
