"""Shared metric implementation used for every model and condition."""

from typing import Sequence

import numpy as np

from .components import DEFAULT_CONNECTIVITY, DEFAULT_MIN_LESION_MM3, label_lesions
from .detection import (
    DEFAULT_ALPHA,
    DEFAULT_GAMMA,
    DetectionResult,
    bin_names,
    lesion_detection,
    lesion_detection_by_size,
    lesion_volume_histogram,
)
from .agreement import bland_altman as bland_altman_arrays
from .agreement import summarize_agreement
from .biomarkers import case_biomarkers, lesion_volumes_mm3, total_volume_ml
from .geometry import PUNCTATE_ESD_MM, equivalent_sphere_diameter_mm
from .overlap import dice, lesion_count, lesion_volume_ml

__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_CONNECTIVITY",
    "DEFAULT_GAMMA",
    "DEFAULT_MIN_LESION_MM3",
    "DetectionResult",
    "PUNCTATE_ESD_MM",
    "bin_names",
    "bland_altman_arrays",
    "case_biomarkers",
    "dice",
    "equivalent_sphere_diameter_mm",
    "evaluate_case",
    "label_lesions",
    "lesion_count",
    "lesion_detection",
    "lesion_detection_by_size",
    "lesion_volume_histogram",
    "lesion_volume_ml",
    "lesion_volumes_mm3",
    "summarize_agreement",
    "total_volume_ml",
]


def evaluate_case(
    pred: np.ndarray,
    ref: np.ndarray,
    spacing: Sequence[float],
    bin_edges_mm3: Sequence[float],
    **rule,
) -> dict:
    """All per-case metrics in one flat dict (one row of the results table)."""
    det = lesion_detection(pred, ref, spacing, **rule)
    row = {
        "dice": dice(pred, ref),
        "lesion_precision": det.precision,
        "lesion_recall": det.recall,
        "lesion_f1": det.f1,
        "fp_lesions": det.fp_pred,
        "n_ref_lesions": det.n_ref,
        "n_pred_lesions": det.n_pred,
        "ref_volume_ml": lesion_volume_ml(ref, spacing, **_cc(rule)),
        "pred_volume_ml": lesion_volume_ml(pred, spacing, **_cc(rule)),
    }
    for name, res in lesion_detection_by_size(pred, ref, bin_edges_mm3, spacing, **rule).items():
        row[f"f1_{name}"] = res.f1
        row[f"recall_{name}"] = res.recall
        row[f"n_ref_{name}"] = res.n_ref
    return row


def _cc(rule: dict) -> dict:
    return {k: v for k, v in rule.items() if k in ("connectivity", "min_lesion_mm3")}
