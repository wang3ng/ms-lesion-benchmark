"""Laboratory-style lesion count and volume (Aim 3 / E6)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from msbench.metrics.components import (
    DEFAULT_CONNECTIVITY,
    component_volumes_mm3,
    label_lesions,
)
from msbench.metrics.geometry import (
    PUNCTATE_ESD_MM,
    is_punctate,
)


def lesion_volumes_mm3(
    mask: np.ndarray,
    spacing_mm: Sequence[float],
    *,
    connectivity: int = DEFAULT_CONNECTIVITY,
    min_lesion_mm3: float = 0.0,
) -> np.ndarray:
    """Volumes (mm³) of each connected lesion component."""
    labels, n = label_lesions(
        mask,
        spacing=spacing_mm,
        connectivity=connectivity,
        min_lesion_mm3=min_lesion_mm3,
    )
    return component_volumes_mm3(labels, n, spacing_mm)


def lesion_count(
    mask: np.ndarray,
    spacing_mm: Sequence[float],
    *,
    connectivity: int = DEFAULT_CONNECTIVITY,
    min_lesion_mm3: float = 0.0,
    punctate_only: bool = False,
    esd_mm: float = PUNCTATE_ESD_MM,
) -> int:
    vols = lesion_volumes_mm3(
        mask,
        spacing_mm,
        connectivity=connectivity,
        min_lesion_mm3=min_lesion_mm3,
    )
    if punctate_only:
        vols = np.array([v for v in vols if is_punctate(v, esd_mm=esd_mm)], dtype=np.float64)
    return int(len(vols))


def total_volume_ml(
    mask: np.ndarray,
    spacing_mm: Sequence[float],
    *,
    punctate_only: bool = False,
    esd_mm: float = PUNCTATE_ESD_MM,
    connectivity: int = DEFAULT_CONNECTIVITY,
    min_lesion_mm3: float = 0.0,
) -> float:
    """Total lesion volume in millilitres (1 mL = 1000 mm³)."""
    vols = lesion_volumes_mm3(
        mask,
        spacing_mm,
        connectivity=connectivity,
        min_lesion_mm3=min_lesion_mm3,
    )
    if punctate_only:
        vols = np.array([v for v in vols if is_punctate(v, esd_mm=esd_mm)], dtype=np.float64)
    return float(vols.sum() / 1000.0)


def summarize_volumes(vols_mm3: np.ndarray, esd_mm: float = PUNCTATE_ESD_MM) -> dict[str, float | int]:
    punctate = np.array([v for v in vols_mm3 if is_punctate(v, esd_mm=esd_mm)], dtype=np.float64)
    return {
        "count": int(len(vols_mm3)),
        "volume_ml": float(vols_mm3.sum() / 1000.0),
        "punctate_count": int(len(punctate)),
        "punctate_volume_ml": float(punctate.sum() / 1000.0),
    }


def case_biomarkers(
    reference: np.ndarray,
    prediction: np.ndarray,
    spacing_mm: Sequence[float],
) -> dict[str, float | int | bool]:
    """Count/volume biomarkers with a single CC pass per mask."""
    ref_empty = not np.asarray(reference).astype(bool).any()
    pred_empty = not np.asarray(prediction).astype(bool).any()
    ref = summarize_volumes(lesion_volumes_mm3(reference, spacing_mm))
    pred = summarize_volumes(lesion_volumes_mm3(prediction, spacing_mm))
    return {
        "ref_count": ref["count"],
        "pred_count": pred["count"],
        "ref_volume_ml": ref["volume_ml"],
        "pred_volume_ml": pred["volume_ml"],
        "ref_punctate_count": ref["punctate_count"],
        "pred_punctate_count": pred["punctate_count"],
        "ref_punctate_volume_ml": ref["punctate_volume_ml"],
        "pred_punctate_volume_ml": pred["punctate_volume_ml"],
        "ref_empty": ref_empty,
        "pred_empty": pred_empty,
        "punctate_esd_mm": PUNCTATE_ESD_MM,
        "punctate_volume_cutoff_mm3": (4.0 / 3.0) * np.pi * (PUNCTATE_ESD_MM / 2.0) ** 3,
    }
