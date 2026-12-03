"""Spacing and size helpers."""

from __future__ import annotations

import numpy as np

# Fixed before scoring (proposal / configs/experiment.yaml).
PUNCTATE_ESD_MM = 3.0


def voxel_volume_mm3(spacing_mm: tuple[float, float, float] | np.ndarray) -> float:
    sp = np.asarray(spacing_mm, dtype=np.float64)
    if sp.shape != (3,):
        raise ValueError(f"spacing_mm must have length 3, got {sp.shape}")
    return float(np.prod(sp))


def equivalent_sphere_diameter_mm(volume_mm3: float) -> float:
    """Diameter of a sphere with the same volume (mm)."""
    if volume_mm3 <= 0:
        return 0.0
    radius = (3.0 * volume_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0)
    return float(2.0 * radius)


def is_punctate(volume_mm3: float, esd_mm: float = PUNCTATE_ESD_MM) -> bool:
    return equivalent_sphere_diameter_mm(volume_mm3) < esd_mm
