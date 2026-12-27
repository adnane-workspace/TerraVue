"""F1 input validation for TerraVue satellite tiles.

Enforces the Project 12 specification for F1:
    - File format must be PNG or JPEG (verified by extension AND real image header).
    - File size must be strictly positive and at most 10 MiB (10 * 1024 * 1024 bytes).
    - Image must be readable RGB and consistent with EuroSAT / Sentinel-2 tile scale
      (square aspect ratio, controlled pixel dimensions, and optional GSD in m/pixel).
    - Raises `TileValidationError` with clear French error messages otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image, UnidentifiedImageError

MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 Mo
ALLOWED_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg")
ALLOWED_PIL_FORMATS: Tuple[str, ...] = ("PNG", "JPEG")

# Sentinel-2 EuroSAT native scale: 64x64 px at 10 m/px (640 x 640 m)
MIN_TILE_PIXELS: int = 32
MAX_TILE_PIXELS: int = 512
MAX_ASPECT_RATIO: float = 1.5
MIN_GSD_METERS: float = 5.0
MAX_GSD_METERS: float = 20.0


class TileValidationError(ValueError):
    """Raised when an uploaded/selected tile violates F1 validation constraints."""


@dataclass(frozen=True)
class ValidatedTile:
    """Metadata and loaded RGB PIL image for a tile that passed F1 checks."""

    path: Path
    file_size_bytes: int
    image_format: str
    width: int
    height: int
    mode: str
    gsd_m: Optional[float]
    scale_warnings: Tuple[str, ...]
    image: Image.Image


def validate_tile_file(
    image_path: Path | str,
    *,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
    gsd_m: Optional[float] = None,
    strict_scale: bool = True,
) -> ValidatedTile:
    """Validate a satellite image file against F1 rules and return a loaded RGB image.

    Args:
        image_path: Path to the PNG or JPG file.
        max_size_bytes: Maximum allowed file size in bytes (default: 10 MiB).
        gsd_m: Optional ground sample distance in meters/pixel (expected ~10 m/px).
        strict_scale: When True, enforces tile pixel bounds (32..512 px) and square
            aspect ratio (<= 1.5) to prevent gross scale mismatches.

    Returns:
        `ValidatedTile` containing metadata and an in-memory RGB `PIL.Image.Image`.

    Raises:
        TileValidationError: If any F1 constraint fails, with a clear French message.
    """
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise TileValidationError(f"Fichier introuvable : '{path}'.")

    file_size = path.stat().st_size
    if file_size <= 0:
        raise TileValidationError("Le fichier image est vide (0 octet).")
    if file_size > max_size_bytes:
        size_mb = file_size / (1024 * 1024)
        max_mb = max_size_bytes / (1024 * 1024)
        raise TileValidationError(
            f"Fichier trop volumineux ({size_mb:.2f} Mo). La taille maximale autorisée est de {max_mb:.0f} Mo."
        )

    suffix = path.suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise TileValidationError(
            f"Format de fichier non supporté ('{suffix or 'sans extension'}'). "
            "Formats acceptés : PNG ou JPG."
        )

    try:
        with Image.open(path) as img:
            real_format = (img.format or "").upper()
            if real_format not in ALLOWED_PIL_FORMATS:
                raise TileValidationError(
                    f"Le contenu du fichier n'est pas une image PNG ou JPG valide "
                    f"(format détecté : '{real_format or 'inconnu'}')."
                )
            img.load()
            width, height = img.size
            orig_mode = img.mode
            rgb_image = img.convert("RGB")
    except TileValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise TileValidationError(
            f"Impossible de lire l'image '{path.name}' (fichier corrompu ou format invalide)."
        ) from exc

    if width <= 0 or height <= 0:
        raise TileValidationError("Dimensions d'image invalides (largeur ou hauteur nulle).")

    if gsd_m is not None and not (MIN_GSD_METERS <= gsd_m <= MAX_GSD_METERS):
        raise TileValidationError(
            f"Échelle spatiale hors plage ({gsd_m:.2f} m/pixel). "
            f"Le modèle EuroSAT attend une résolution proche de 10 m/pixel "
            f"(plage tolérée : {MIN_GSD_METERS:.0f} à {MAX_GSD_METERS:.0f} m/pixel)."
        )

    ratio = max(width, height) / min(width, height)
    if strict_scale:
        if width < MIN_TILE_PIXELS or height < MIN_TILE_PIXELS:
            raise TileValidationError(
                f"Résolution trop faible ({width}×{height} px). "
                f"Minimum requis : {MIN_TILE_PIXELS}×{MIN_TILE_PIXELS} px (EuroSAT natif : 64×64 px)."
            )
        if width > MAX_TILE_PIXELS or height > MAX_TILE_PIXELS:
            raise TileValidationError(
                f"Échelle non conforme ({width}×{height} px, maximum {MAX_TILE_PIXELS}×{MAX_TILE_PIXELS} px). "
                "Découpez la scène en tuiles proches de 64×64 px (640×640 m à 10 m/pixel)."
            )
        if ratio > MAX_ASPECT_RATIO:
            raise TileValidationError(
                f"Proportions non conformes ({width}×{height} px, ratio {ratio:.2f}). "
                "Une tuile satellite doit être approximativement carrée (ratio ≤ 1,5)."
            )

    warnings: list[str] = []
    if (width, height) != (64, 64):
        warnings.append(
            f"Image redimensionnée de {width}×{height} px vers 64×64 px pour l'inférence EuroSAT."
        )
    if orig_mode != "RGB":
        warnings.append(f"Image convertie du mode {orig_mode} vers RGB.")

    return ValidatedTile(
        path=path,
        file_size_bytes=file_size,
        image_format=real_format,
        width=width,
        height=height,
        mode=orig_mode,
        gsd_m=gsd_m,
        scale_warnings=tuple(warnings),
        image=rgb_image,
    )
