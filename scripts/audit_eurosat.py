"""Check exact RGB duplicates and record the stratified EuroSAT partition."""
import csv
from hashlib import sha256
from collections import Counter
from pathlib import Path
from PIL import Image
from src.vision.config import get_eurosat_config
from src.vision.dataset import create_eurosat_datasets


def audit():
    cfg = get_eurosat_config()
    subsets = create_eurosat_datasets(cfg)
    seen = {}
    rows = []
    root = cfg.dataset_dir
    for split, subset in zip(("train", "val", "test"), subsets):
        for index in subset.indices:
            path, label = subset.dataset.samples[index]
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (64, 64):
                    raise ValueError(f"Unexpected format in {path}")
                digest = sha256(image.tobytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"Duplicate RGB pixels: {seen[digest]} and {path}")
            seen[digest] = path
            rows.append((Path(path).relative_to(root).as_posix(), subset.dataset.classes[label], split, digest))
    destination = Path("data/processed/eurosat_split.csv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path", "class", "split", "rgb_sha256"))
        writer.writerows(rows)
    print(f"{len(seen)} unique RGB tiles.", dict(Counter(row[2] for row in rows)))
    print("No geolocation supplied with the local JPEG folder for spatial grouping.")


if __name__ == "__main__":
    audit()
