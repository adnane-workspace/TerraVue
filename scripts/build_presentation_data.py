"""Generate `presentation/donnees.js` from real TerraVue results and datasets.

Collects verified outputs from `results/` and `data/` without inventing metrics
and without leaking blind Morocco test predictions (`predictions_reservees.csv`).

Run from the repository root:
    python scripts/build_presentation_data.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESNET_DIR = PROJECT_ROOT / "results" / "resnet18_20261227_173516"
SCRATCH_DIR = PROJECT_ROOT / "results" / "scratch_final_20261227_172543"
EUROSAT_DIR = PROJECT_ROOT / "data" / "raw" / "eurosat" / "eurosat" / "2750"
OUTPUT_JS = PROJECT_ROOT / "presentation" / "donnees.js"


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_history(path: Path) -> List[Dict[str, float]]:
    rows = _read_csv_rows(path)
    parsed: List[Dict[str, float]] = []
    for row in rows:
        parsed.append(
            {
                "epoch": int(row["epoch"]),
                "train_loss": float(row["train_loss"]),
                "val_loss": float(row["val_loss"]),
                "val_macro_f1": float(row["val_macro_f1"]),
                "seconds": float(row["seconds"]),
            }
        )
    return parsed


def _build_dataset_summary(classes: List[str]) -> Dict[str, Any]:
    class_entries: List[Dict[str, Any]] = []
    total_images = 0

    for cls_name in classes:
        cls_dir = EUROSAT_DIR / cls_name
        files = sorted(p.name for p in cls_dir.glob("*.jpg")) if cls_dir.is_dir() else []
        count = len(files)
        total_images += count
        # Pick 3 deterministic representative samples (start, middle, near-end)
        picks: List[str] = []
        if files:
            for idx in (0, len(files) // 2, max(0, len(files) - 1)):
                rel = f"data/raw/eurosat/eurosat/2750/{cls_name}/{files[idx]}"
                if rel not in picks:
                    picks.append(rel)
        train_n = int(round(count * 0.70))
        val_n = int(round(count * 0.15))
        test_n = count - train_n - val_n
        class_entries.append(
            {
                "name": cls_name,
                "total": count,
                "train": train_n,
                "val": val_n,
                "test": test_n,
                "samples": picks,
            }
        )

    return {
        "total": total_images,
        "image_size": 64,
        "channels": 3,
        "seed": 42,
        "splits": {
            "train": sum(c["train"] for c in class_entries),
            "val": sum(c["val"] for c in class_entries),
            "test": sum(c["test"] for c in class_entries),
        },
        "classes": class_entries,
    }


def _build_f4_items() -> List[Dict[str, Any]]:
    rows = _read_csv_rows(RESNET_DIR / "f4_calibre" / "test.csv")
    items: List[Dict[str, Any]] = []
    for row in rows:
        if row["category"] == "normale":
            continue
        items.append(
            {
                "file": row["file"],
                "img": f"data/external/f4/tiles/{row['file']}",
                "category": row["category"],
                "distance": round(float(row["distance"]), 3),
                "flag": row["flag"].strip().lower() == "true",
                "baseline": row["baseline"].strip().lower() == "true",
                "prediction": row["prediction"],
                "score": float(row["score"]),
                "reasons": row["reasons"],
            }
        )
    return items


def _build_f4_calibration() -> Dict[str, Any]:
    grid_rows = _read_csv_rows(RESNET_DIR / "f4_calibre" / "calibration_grid.csv")
    points = [
        {
            "macro_recall": round(float(r["macro_recall"]), 4),
            "normal_fpr": round(float(r["normal_fpr"]), 4),
            "threshold": round(float(r["threshold"]), 4),
        }
        for r in grid_rows
    ]

    gate_meta: Dict[str, Any] = {}
    gate_path = RESNET_DIR / "f4_calibre" / "review_gate.npz"
    if gate_path.is_file():
        with np.load(gate_path, allow_pickle=False) as npz:
            for key in npz.files:
                val = npz[key]
                if val.ndim == 0:
                    gate_meta[key] = float(val.item()) if np.issubdtype(val.dtype, np.floating) else int(val.item())
                elif val.size == 1:
                    gate_meta[key] = float(val.reshape(-1)[0])

    return {
        "grid": points,
        "gate": gate_meta,
    }


def build_payload() -> Dict[str, Any]:
    scratch_metrics = json.loads((SCRATCH_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    resnet_metrics = json.loads((RESNET_DIR / "test_metrics.json").read_text(encoding="utf-8"))
    comparison = _read_csv_rows(RESNET_DIR / "comparison.csv")
    maroc = _read_csv_rows(RESNET_DIR / "maroc50" / "manifest.csv")
    grad = _read_csv_rows(RESNET_DIR / "gradcam" / "top3.csv")
    f4_bilan = _read_csv_rows(RESNET_DIR / "f4_calibre" / "bilan.csv")
    f4_initial = json.loads((RESNET_DIR / "f4" / "bilan.json").read_text(encoding="utf-8"))
    maroc_eval_path = RESNET_DIR / "maroc50" / "evaluation.json"
    maroc_eval = (
        json.loads(maroc_eval_path.read_text(encoding="utf-8"))
        if maroc_eval_path.is_file()
        else None
    )

    return {
        "models": [scratch_metrics, resnet_metrics],
        "comparison": comparison,
        "histories": {
            "ScratchCNN": _read_history(SCRATCH_DIR / "history.csv"),
            "ResNet18": _read_history(RESNET_DIR / "history.csv"),
        },
        "dataset": _build_dataset_summary(resnet_metrics["classes"]),
        "grad": grad,
        "f4": f4_bilan,
        "f4_initial": f4_initial,
        "f4_items": _build_f4_items(),
        "f4_calibration": _build_f4_calibration(),
        "maroc": maroc,
        "maroc_eval": maroc_eval,
    }


def main() -> int:
    payload = build_payload()
    OUTPUT_JS.parent.mkdir(parents=True, exist_ok=True)
    content = "// Auto-generated by scripts/build_presentation_data.py from real TerraVue results.\n"
    content += "const data = " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n"
    OUTPUT_JS.write_text(content, encoding="utf-8")
    print(f"[OK] Wrote {OUTPUT_JS} ({len(content):,} bytes)")
    print(f"     EuroSAT classes: {len(payload['dataset']['classes'])} ({payload['dataset']['total']:,} images)")
    print(f"     F4 difficult items: {len(payload['f4_items'])}, calibration points: {len(payload['f4_calibration']['grid'])}")
    print(f"     Gate metadata: {payload['f4_calibration']['gate']}")
    print(f"     Maroc50 tiles: {len(payload['maroc'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
