"""End-to-end Pytest suite for Phase 1 Vision requirements (F1 -> F2 -> F3 -> F4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.vision.service import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_REVIEW_GATE_PATH,
    TerraVueVisionService,
)
from src.vision.validation import TileValidationError, validate_tile_file


def _save_dummy_image(path: Path, size: tuple[int, int] = (64, 64), fmt: str = "PNG") -> Path:
    arr = np.full((size[1], size[0], 3), 120, dtype=np.uint8)
    Image.fromarray(arr).save(path, format=fmt)
    return path


def test_f1_accepts_valid_png_and_jpg(tmp_path: Path) -> None:
    png_file = _save_dummy_image(tmp_path / "tile.png", size=(64, 64), fmt="PNG")
    jpg_file = _save_dummy_image(tmp_path / "tile.jpg", size=(128, 128), fmt="JPEG")

    res_png = validate_tile_file(png_file, gsd_m=10.0)
    assert res_png.image_format == "PNG"
    assert (res_png.width, res_png.height) == (64, 64)
    assert res_png.scale_warnings == ()

    res_jpg = validate_tile_file(jpg_file, gsd_m=10.0)
    assert res_jpg.image_format == "JPEG"
    assert len(res_jpg.scale_warnings) == 1  # resized note


def test_f1_rejects_invalid_inputs_with_clear_french_errors(tmp_path: Path) -> None:
    # 1. Missing file
    with pytest.raises(TileValidationError, match="introuvable"):
        validate_tile_file(tmp_path / "does_not_exist.png")

    # 2. Unsupported extension
    bmp_path = _save_dummy_image(tmp_path / "tile.bmp", size=(64, 64), fmt="BMP")
    with pytest.raises(TileValidationError, match="PNG ou JPG"):
        validate_tile_file(bmp_path)

    # 3. Disguised non-image file
    fake_png = tmp_path / "fake.png"
    fake_png.write_text("not an image", encoding="utf-8")
    with pytest.raises(TileValidationError, match="corrompu|valide"):
        validate_tile_file(fake_png)

    # 4. File exceeding 10 Mo limit (test with explicit lower cap to stay fast)
    valid_png = _save_dummy_image(tmp_path / "small.png", size=(64, 64), fmt="PNG")
    with pytest.raises(TileValidationError, match="trop volumineux"):
        validate_tile_file(valid_png, max_size_bytes=10)

    # 5. Out-of-scale aspect ratio and resolution
    wide_png = _save_dummy_image(tmp_path / "wide.png", size=(200, 64), fmt="PNG")
    with pytest.raises(TileValidationError, match="Proportions non conformes"):
        validate_tile_file(wide_png)

    huge_png = _save_dummy_image(tmp_path / "huge.png", size=(600, 600), fmt="PNG")
    with pytest.raises(TileValidationError, match="Échelle non conforme"):
        validate_tile_file(huge_png)

    # 6. Out-of-range spatial resolution (GSD)
    with pytest.raises(TileValidationError, match="Échelle spatiale hors plage"):
        validate_tile_file(valid_png, gsd_m=0.5)


@pytest.mark.skipif(
    not (DEFAULT_CHECKPOINT_PATH.is_file() and DEFAULT_REVIEW_GATE_PATH.is_file()),
    reason="Trained ResNet18 checkpoint or calibrated review_gate.npz not found.",
)
def test_end_to_end_f1_to_f4_service_on_real_tiles(project_root: Path) -> None:
    service = TerraVueVisionService(device="cpu")

    # Normal EuroSAT tile (known confident Forest tile)
    forest_tile = project_root / "data/raw/eurosat/eurosat/2750/Forest/Forest_1.jpg"
    assert forest_tile.is_file()
    normal_res = service.analyze_tile(forest_tile, include_gradcam=True, gsd_m=10.0)
    assert normal_res.prediction.predicted_class == "Forest"
    assert len(normal_res.prediction.top_k) == 3
    assert normal_res.gradcam_overlay is not None
    assert normal_res.gradcam_overlay.shape == (64, 64, 3)
    assert normal_res.gradcam_overlay.dtype == np.uint8
    assert normal_res.a_verifier is False
    assert normal_res.status_label == "fiable"

    # Real F4 cloud tile -> must be flagged "à vérifier" by calibrated ImageReviewGate
    cloud_tile = project_root / "data/external/f4/tiles/01_nuage.png"
    assert cloud_tile.is_file()
    cloud_res = service.analyze_tile(cloud_tile, include_gradcam=True)
    assert cloud_res.a_verifier is True
    assert cloud_res.status_label == "à vérifier"
    assert any("Aspect atypique" in r for r in cloud_res.prediction.uncertainty.reasons)

    # Real F4 out-of-subject tile -> must be flagged "à vérifier"
    ood_tile = project_root / "data/external/f4/tiles/15_hors_sujet.png"
    assert ood_tile.is_file()
    ood_res = service.analyze_tile(ood_tile, include_gradcam=False)
    assert ood_res.a_verifier is True
    assert ood_res.status_label == "à vérifier"
    payload = ood_res.to_dict()
    assert payload["a_verifier"] is True
    assert len(payload["top_3"]) == 3
