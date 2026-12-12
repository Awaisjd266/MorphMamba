"""Explicit micro pixel counts, image macro geometry and oracle sweeps."""

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


def confusion(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    p, y = np.asarray(prediction, bool), np.asarray(truth, bool)
    if p.shape != y.shape:
        raise ValueError("Prediction/truth dimensions differ")
    return np.array([(p & y).sum(), (p & ~y).sum(), (~p & y).sum(), (~p & ~y).sum()], dtype=np.int64)


def count_metrics(counts: np.ndarray) -> dict[str, float]:
    tp, fp, fn, tn = (int(x) for x in counts)
    # Undefined denominators use 1 only for mutually empty foreground; otherwise 0.
    precision = tp / (tp + fp) if tp + fp else float(fn == 0)
    recall = tp / (tp + fn) if tp + fn else float(fp == 0)
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    foreground = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    background = tn / (tn + fp + fn) if tn + fp + fn else 1.0
    return {
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        "precision": precision,
        "recall": recall,
        "f1": dice,
        "foreground_iou": foreground,
        "background_iou": background,
        "miou": (foreground + background) / 2,
    }


def geometry_metrics(prediction: np.ndarray, truth: np.ndarray, tolerance: float = 2.0) -> dict:
    p, y = np.asarray(prediction, bool), np.asarray(truth, bool)
    if not p.any() or not y.any():
        equal = not p.any() and not y.any()
        return {
            "boundary_f1": float(equal),
            "cldice": float(equal),
            "hd95_pixels": 0.0 if equal else None,
            "hd95_undefined": not equal,
        }
    pb, yb = p ^ ndi.binary_erosion(p), y ^ ndi.binary_erosion(y)
    pd, yd = ndi.distance_transform_edt(~pb), ndi.distance_transform_edt(~yb)
    precision, recall = float((yd[pb] <= tolerance).mean()), float((pd[yb] <= tolerance).mean())
    ps, ys = skeletonize(p), skeletonize(y)
    tprec, tsens = float(y[ps].mean()), float(p[ys].mean())
    return {
        "boundary_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "cldice": 2 * tprec * tsens / max(tprec + tsens, 1e-12),
        "hd95_pixels": float(np.percentile(np.concatenate((yd[pb], pd[yb])), 95)),
        "hd95_undefined": False,
    }


class Sweep:
    """101-bin threshold sweep; PR area uses trapezoids on this declared grid."""

    def __init__(self) -> None:
        self.thresholds = np.linspace(0, 1, 101)
        self.counts: np.ndarray = np.zeros((101, 4), dtype=np.int64)
        self.ois: list[float] = []

    def update(self, probability: np.ndarray, truth: np.ndarray) -> None:
        probability, truth = np.asarray(probability), np.asarray(truth, bool)
        if probability.shape != truth.shape:
            raise ValueError("Probability/truth dimensions differ")
        # Each pixel contributes to all thresholds <= its value. Histogram once
        # instead of allocating 101 image-sized boolean comparisons.
        bins = np.searchsorted(self.thresholds, probability, side="right")
        bins = np.where(np.isnan(probability), 0, bins)
        positive = np.bincount(bins[truth].ravel(), minlength=102)
        negative = np.bincount(bins[~truth].ravel(), minlength=102)
        tp: np.ndarray = np.cumsum(positive[::-1], dtype=np.int64)[::-1][1:]
        fp: np.ndarray = np.cumsum(negative[::-1], dtype=np.int64)[::-1][1:]
        current = np.stack((tp, fp, truth.sum() - tp, (~truth).sum() - fp), axis=1)
        self.counts += current
        self.ois.append(max(count_metrics(c)["f1"] for c in current))

    def results(self, oracle: bool = False) -> dict:
        scores = [count_metrics(c) for c in self.counts]
        best = int(np.argmax([s["f1"] for s in scores]))
        recall = np.array([s["recall"] for s in scores])[::-1]
        precision = np.array([s["precision"] for s in scores])[::-1]
        # The sentinel above max probability has recall 0 and precision 1.
        recall, precision = np.r_[0.0, recall], np.r_[1.0, precision]
        return {
            "selected_threshold": float(self.thresholds[best]),
            "best_micro_f1": scores[best]["f1"],
            "pr_auc_101_threshold_trapezoid": float(np.trapezoid(precision, recall)),
            "ois_image_macro_f1": float(np.mean(self.ois)),
            "oracle": oracle,
            "thresholds": self.thresholds.tolist(),
            "scores": scores,
        }
