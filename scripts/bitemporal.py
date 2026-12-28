"""Analyze one co-registered pair of real Sentinel-2 RGB GeoTIFF tiles.

Example:
    python -m scripts.bitemporal --rgb-t1 t1.tif --scl-t1 t1_scl.tif \\
      --date-t1 2024-05-05 --rgb-t2 t2.tif --scl-t2 t2_scl.tif \\
      --date-t2 2025-05-05 --out results/bitemporal/site_01
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

from src.geospatial.bitemporal import load_aligned_pair
from src.vision.change_detection import compare_bitemporal_predictions
from src.vision.explainability import overlay_heatmap
from src.vision.service import TerraVueVisionService


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prediction_dict(result) -> dict:
    return {
        "classe": result.predicted_class,
        "confiance": result.confidence,
        "a_verifier": result.uncertainty.is_uncertain,
        "motifs": list(result.uncertainty.reasons),
        "top_3": [{"classe": item.class_name, "score": item.confidence}
                  for item in result.top_k],
    }


def analyze_pair(
    rgb_t1: Path,
    scl_t1: Path,
    date_t1: str,
    rgb_t2: Path,
    scl_t2: Path,
    date_t2: str,
    output: Path,
    *,
    device: str | None = None,
) -> Path:
    first_date = date.fromisoformat(date_t1)
    second_date = date.fromisoformat(date_t2)
    if second_date <= first_date:
        raise ValueError("La date T2 doit être postérieure à T1.")
    if rgb_t1.resolve() == rgb_t2.resolve():
        raise ValueError("T1 et T2 doivent être deux acquisitions distinctes.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Dossier de résultats déjà rempli : {output}")

    source_record = None
    manifest = rgb_t1.parent / "sources.json"
    if manifest.is_file() and rgb_t2.parent == rgb_t1.parent:
        source_record = json.loads(manifest.read_text(encoding="utf-8"))
        if (source_record["t1"]["date"][:10] != date_t1 or
                source_record["t2"]["date"][:10] != date_t2):
            raise ValueError("Les dates fournies ne correspondent pas au manifeste des scènes.")

    pair = load_aligned_pair(rgb_t1, rgb_t2, t1_scl=scl_t1, t2_scl=scl_t2)
    service = TerraVueVisionService(device=device)
    images = [Image.fromarray(pair.t1_rgb), Image.fromarray(pair.t2_rgb)]
    predictions = [service.predictor.predict(service.transform(image), include_gradcam=True)[0]
                   for image in images]
    comparison = compare_bitemporal_predictions(predictions[0], predictions[1],
                                                date_t1, date_t2)
    output.mkdir(parents=True, exist_ok=True)
    if source_record is not None:
        shutil.copyfile(manifest, output / "sources.json")
    for label, image, prediction in zip(("t1", "t2"), images, predictions):
        image.save(output / f"{label}.png")
        if prediction.gradcam_heatmap is not None:
            overlay = overlay_heatmap(np.asarray(image), prediction.gradcam_heatmap)
            Image.fromarray(overlay).save(output / f"{label}_gradcam.png")

    report = {
        "date_t1": date_t1,
        "date_t2": date_t2,
        "sources": {
            "t1_rgb": {"path": str(rgb_t1), "sha256": _sha256(rgb_t1)},
            "t1_scl": {"path": str(scl_t1), "sha256": _sha256(scl_t1)},
            "t2_rgb": {"path": str(rgb_t2), "sha256": _sha256(rgb_t2)},
            "t2_scl": {"path": str(scl_t2), "sha256": _sha256(scl_t2)},
        },
        "scene_t1": source_record["t1"]["scene"] if source_record else None,
        "scene_t2": source_record["t2"]["scene"] if source_record else None,
        "grid": {"crs": pair.crs, "transform": pair.transform,
                 "bounds_m": pair.bounds_m, "gsd_m": pair.gsd_m,
                 "tile_size_px": [64, 64], "footprint_km2": 0.4096},
        "t1": _prediction_dict(predictions[0]),
        "t2": _prediction_dict(predictions[1]),
        "class_transition_candidate": comparison.change_detected,
        "transition": (comparison.transition_label if comparison.change_detected
                       else f"Classe prédite identique : {predictions[0].predicted_class}"),
        "human_review_required": comparison.change_detected or comparison.requires_human_review,
        "interpretation_limit": (
            "Une différence de classes prédites est une transition candidate, pas une preuve "
            "de changement réel ni une estimation de surface. Même classe ne prouve pas "
            "l'absence de changement. Comparer les deux images, les dates et les sources."
        ),
    }
    (output / "analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    with (output / "review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("date_t1", "date_t2", "classe_t1",
                                                    "classe_t2", "changement_visuel",
                                                    "relecteur", "observations"))
        writer.writeheader()
        writer.writerow({"date_t1": date_t1, "date_t2": date_t2,
                         "classe_t1": predictions[0].predicted_class,
                         "classe_t2": predictions[1].predicted_class,
                         "changement_visuel": "", "relecteur": "", "observations": ""})
    return output / "analysis.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("t1", "t2"):
        parser.add_argument(f"--rgb-{label}", type=Path, required=True)
        parser.add_argument(f"--scl-{label}", type=Path, required=True)
        parser.add_argument(f"--date-{label}", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    result = analyze_pair(args.rgb_t1, args.scl_t1, args.date_t1,
                          args.rgb_t2, args.scl_t2, args.date_t2, args.out,
                          device=args.device)
    print(result)


if __name__ == "__main__":
    main()
