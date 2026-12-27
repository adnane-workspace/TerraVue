"""Acquire 50 fixed Moroccan sites from Sentinel-2 L2A via Earth Search (requires rasterio)."""
import csv
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import transform
from rasterio.windows import Window

ROOT = Path("data/external/maroc50")
# Five distinct sites per sector. Coordinates are sampling locations, not labels.
SITES = {
    "Gharb": [(34.52,-6.18),(34.48,-6.12),(34.57,-6.24),(34.47,-6.29),(34.55,-6.09)],
    "Saiss": [(33.85,-5.24),(33.90,-5.33),(33.81,-5.19),(33.84,-5.39),(33.92,-5.12)],
    "Azrou": [(33.42,-5.16),(33.40,-5.12),(33.39,-5.17),(33.36,-5.16),(33.38,-5.09)],
    "Doukkala": [(32.85,-8.40),(32.82,-8.35),(32.76,-8.44),(32.92,-8.43),(32.88,-8.30)],
    "El Jadida et Jorf Lasfar": [(33.24,-8.50),(33.245,-8.523),(33.12,-8.61),(33.11,-8.63),(33.15,-8.61)],
    "Casablanca": [(33.58,-7.59),(33.60,-7.55),(33.61,-7.51),(33.55,-7.64),(33.59,-7.61)],
    "Loukkos": [(35.18,-6.11),(35.15,-6.08),(35.12,-6.04),(35.10,-6.01),(35.17,-6.02)],
    "Al Massira": [(32.48,-7.59),(32.46,-7.54),(32.45,-7.50),(32.44,-7.45),(32.48,-7.53)],
    "Haouz": [(31.54,-7.98),(31.53,-8.09),(31.64,-8.14),(31.58,-8.19),(31.69,-7.91)],
    "Sous-Massa": [(30.30,-9.39),(30.29,-9.34),(30.23,-9.38),(30.19,-9.42),(30.15,-9.39)],
}


def acquire(item):
    tile_id, sector, lat, lon = item
    base = "https://earth-search.aws.element84.com/v1"
    query = urlencode(dict(collections="sentinel-2-l2a", bbox=f"{lon-.001},{lat-.001},{lon+.001},{lat+.001}",
                           datetime="2024-05-01T00:00:00Z/2024-06-30T23:59:59Z", limit=100))
    with urlopen(base+"/search?"+query, timeout=60) as reply:
        scenes = json.load(reply)["features"]
    for s in sorted(scenes,key=lambda s:(s["properties"]["eo:cloud_cover"],s["id"])):
        assets = s["assets"]
        with rasterio.open(assets["scl"]["href"]) as mask:
            xs,ys = transform("EPSG:4326",mask.crs,[lon],[lat])
            i,j = mask.index(xs[0],ys[0])
            w = Window(j-16,i-16,32,32)
            m = mask.read(1,window=w)
            if m.shape!=(32,32) or np.isin(m,[0,1,3,7,8,9,10,11]).any():
                continue
            spatial_ref = mask.crs
            origin = mask.transform * (0,0)
            assert mask.res==(20,20)
        with rasterio.open(assets["visual"]["href"]) as rgb:
            assert rgb.res==(10,10) and rgb.crs==spatial_ref and rgb.transform*(0,0)==origin
            window=Window(2*w.col_off,2*w.row_off,64,64)
            image=rgb.read([1,2,3],window=window)
            assert image.shape==(3,64,64) and image.dtype==np.uint8
            bounds=rgb.window_bounds(window)
        path=ROOT/"tiles"/f"{tile_id}.png"
        Image.fromarray(image.transpose(1,2,0)).save(path)
        return dict(id=tile_id,sector=sector,latitude=lat,longitude=lon,date=s["properties"]["datetime"],
                    scene=s["id"],crs=str(spatial_ref),bounds_m=" ".join(map(str,bounds)),gsd_m=10,
                    cloud_scl_pct=0,scene_cloud_pct=s["properties"]["eo:cloud_cover"],
                    source=assets["visual"]["href"],mask=assets["scl"]["href"],sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    raise RuntimeError(f"No usable acquisition for {tile_id}")


def retry(item):
    for attempt in range(3):
        try:
            row=acquire(item)
            print(row["id"],row["scene"],flush=True)
            return row
        except Exception:
            if attempt==2:
                raise
            time.sleep(2)


if __name__=="__main__":
    (ROOT/"tiles").mkdir(parents=True,exist_ok=True)
    sites=[(s,lat,lon) for s,coords in SITES.items() for lat,lon in coords]
    random.Random(42).shuffle(sites)
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(retry,[(f"MA{i:03}",*site) for i,site in enumerate(sites,1)]))
    assert len({r["sha256"] for r in rows})==50
    with (ROOT/"manifest.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

