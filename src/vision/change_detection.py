"""Bitemporal land-use change detection interfaces for TerraVue.

Defines the structured contract for comparing satellite imagery captured across
two dates (`date_t1` -> `date_t2`) using explainable classification outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.vision.inference import PredictionResult


@dataclass(frozen=True)
class ChangeDetectionResult:
    """Structured comparison of land-use predictions across two dates."""

    date_t1: str
    date_t2: str
    prediction_t1: PredictionResult
    prediction_t2: PredictionResult
    change_detected: bool
    transition_label: str
    requires_human_review: bool
    notes: Optional[str] = None


def compare_bitemporal_predictions(
    prediction_t1: PredictionResult,
    prediction_t2: PredictionResult,
    date_t1: str = "T1",
    date_t2: str = "T2",
) -> ChangeDetectionResult:
    """Compare two `PredictionResult` objects from different acquisition dates."""
    changed = prediction_t1.predicted_class != prediction_t2.predicted_class
    transition = (
        f"{prediction_t1.predicted_class} -> {prediction_t2.predicted_class}"
        if changed
        else f"No change ({prediction_t1.predicted_class})"
    )
    uncertain = (
        prediction_t1.uncertainty.is_uncertain or prediction_t2.uncertainty.is_uncertain
    )
    notes = (
        "One or both dates triggered an uncertainty flag; verify Grad-CAM overlays."
        if uncertain
        else None
    )
    return ChangeDetectionResult(
        date_t1=date_t1,
        date_t2=date_t2,
        prediction_t1=prediction_t1,
        prediction_t2=prediction_t2,
        change_detected=changed,
        transition_label=transition,
        requires_human_review=uncertain,
        notes=notes,
    )
