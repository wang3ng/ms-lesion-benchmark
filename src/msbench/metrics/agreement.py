"""Agreement statistics for paired manual vs automatic quantities."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class BlandAltman:
    mean_diff: float
    sd_diff: float
    loa_low: float
    loa_high: float
    means: np.ndarray
    diffs: np.ndarray


@dataclass(frozen=True)
class AgreementSummary:
    n: int
    pearson_r: float
    pearson_p: float
    spearman_rho: float
    spearman_p: float
    mae: float
    bias: float
    loa_low: float
    loa_high: float
    icc: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def bland_altman(reference: np.ndarray, prediction: np.ndarray) -> BlandAltman:
    ref = np.asarray(reference, dtype=np.float64)
    pred = np.asarray(prediction, dtype=np.float64)
    if ref.shape != pred.shape:
        raise ValueError("reference and prediction must match shape")
    means = 0.5 * (ref + pred)
    diffs = pred - ref
    mean_diff = float(np.mean(diffs)) if len(diffs) else float("nan")
    sd_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else float("nan")
    return BlandAltman(
        mean_diff=mean_diff,
        sd_diff=sd_diff,
        loa_low=mean_diff - 1.96 * sd_diff if len(diffs) > 1 else float("nan"),
        loa_high=mean_diff + 1.96 * sd_diff if len(diffs) > 1 else float("nan"),
        means=means,
        diffs=diffs,
    )


def icc_two_way_absolute(reference: np.ndarray, prediction: np.ndarray) -> float:
    """ICC(A,1): two-way random, absolute agreement, single measure.

    Shrout & Fleiss (1979) / McGraw & Wong style for two raters.
    """
    ref = np.asarray(reference, dtype=np.float64)
    pred = np.asarray(prediction, dtype=np.float64)
    n = len(ref)
    if n < 2:
        return float("nan")
    data = np.column_stack([ref, pred])
    grand = data.mean()
    subject_means = data.mean(axis=1)
    rater_means = data.mean(axis=0)
    msr = 2.0 * np.sum((subject_means - grand) ** 2) / (n - 1)
    msc = n * np.sum((rater_means - grand) ** 2)  # df = 1 for 2 raters -> MSC
    residual = data - subject_means[:, None] - rater_means[None, :] + grand
    mse = np.sum(residual**2) / (n - 1)
    # ICC(A,1) = (MSR - MSE) / (MSR + MSE + 2*(MSC-MSE)/n)
    denom = msr + mse + 2.0 * (msc - mse) / n
    if denom == 0:
        return float("nan")
    return float((msr - mse) / denom)


def summarize_agreement(reference: np.ndarray, prediction: np.ndarray) -> AgreementSummary:
    ref = np.asarray(reference, dtype=np.float64)
    pred = np.asarray(prediction, dtype=np.float64)
    n = int(len(ref))
    if n == 0:
        return AgreementSummary(
            n=0,
            pearson_r=float("nan"),
            pearson_p=float("nan"),
            spearman_rho=float("nan"),
            spearman_p=float("nan"),
            mae=float("nan"),
            bias=float("nan"),
            loa_low=float("nan"),
            loa_high=float("nan"),
            icc=float("nan"),
        )
    if n < 2 or np.allclose(ref, ref[0]) or np.allclose(pred, pred[0]):
        pearson_r = pearson_p = float("nan")
        spearman_rho = spearman_p = float("nan")
    else:
        pearson_r, pearson_p = stats.pearsonr(ref, pred)
        spearman_rho, spearman_p = stats.spearmanr(ref, pred)
    ba = bland_altman(ref, pred)
    return AgreementSummary(
        n=n,
        pearson_r=float(pearson_r),
        pearson_p=float(pearson_p),
        spearman_rho=float(spearman_rho),
        spearman_p=float(spearman_p),
        mae=float(np.mean(np.abs(pred - ref))),
        bias=ba.mean_diff,
        loa_low=ba.loa_low,
        loa_high=ba.loa_high,
        icc=icc_two_way_absolute(ref, pred),
    )
