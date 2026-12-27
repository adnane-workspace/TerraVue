"""Assemble the fixed F4 challenge from the local source inventory and Sentinel COGs."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

root = Path("data/external/f4")
tiles = root / "tiles"
tiles.mkdir(exist_ok=True)
rows = []


def save(image, group, source, description):
    filename = f"{len(rows) + 1:02d}_{group}.png"
    image.convert("RGB").save(tiles / filename)
    digest = hashlib.sha256((tiles / filename).read_bytes()).hexdigest()
    rows.append(dict(file=filename, category=group, source=source, detail=description,
                     expected_review=True, sha256=digest))


scenes = json.loads((root / "scenes.json").read_text(encoding="utf-8-sig"))
used = set()
for scene in scenes:
    grid = scene["id"].split("_")[1]
    if grid in used:
        continue
    with rasterio.open(scene["scl"]) as scl:
        for fraction in (0.5, 0.25, 0.75):
            x, y = int(scl.width * fraction), int(scl.height * fraction)
            mask = scl.read(1, window=Window(x, y, 32, 32))
            fraction_cloud = np.isin(mask, [8, 9, 10]).mean()
            if fraction_cloud < 0.8:
                continue
            with rasterio.open(scene["rgb"]) as rgb:
                assert rgb.crs == scl.crs and rgb.res == (10, 10) and scl.res == (20, 20)
                assert rgb.transform.c == scl.transform.c and rgb.transform.f == scl.transform.f
                tile = rgb.read([1, 2, 3], window=Window(2*x, 2*y, 64, 64)).transpose(1, 2, 0)
            save(Image.fromarray(tile), "nuage", scene["rgb"],
                 f"Copernicus Sentinel-2 L2A, pixel ({2*x},{2*y}), 10 m, SCL 8/9/10 = {fraction_cloud:.1%}.")
            used.add(grid)
            break
    if len(used) == 7:
        break
assert len(used) == 7
with Path("data/processed/eurosat_split.csv").open() as stream:
    cases = list(csv.DictReader(stream))
for i, label in enumerate(sorted({r["class"] for r in cases})[:7]):
    row = next(r for r in cases if r["split"] == "test" and r["class"] == label)
    side = (16, 24, 32)[i % 3]
    offset = (64-side)//2
    with Image.open(Path("data/raw/eurosat") / row["path"]) as img:
        crop = img.crop((offset, offset, offset+side, offset+side)).resize((64,64), Image.Resampling.BICUBIC)
    save(crop, "echelle", row["path"], f"EuroSAT RGB, crop central {side}x{side} rééchantillonné à 64x64.")
for name in ("astronaut.png","coffee.png","chelsea.png","camera.png","coins.png","rocket.jpg"):
    with Image.open(root / name) as img:
        save(img, "hors_sujet", "https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/" + name, name)
assert len(set(r["sha256"] for r in rows)) == len(rows) == 20
with (root / "manifest.csv").open("w",newline="",encoding="utf8") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
