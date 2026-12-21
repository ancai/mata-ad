"""Anomaly-detection metrics implemented with numpy (scipy only for AUPRO).

Definitions follow the standard MVTec AD / anomaly-detection protocol:
- image_auroc: AUROC over test images (higher score = more anomalous)
- pixel_auroc: AUROC over all test pixels (masks flattened across images)
- pixel_ap:    average precision (area under PR curve) over all test pixels
- pixel_auprom: integral of PRO over FPR in [0, max_fpr], normalized by max_fpr.
  PRO (per-region overlap) assigns each ground-truth connected component the
  largest overlap with any single predicted component, then averages over
  ground-truth components (Bergmann et al., MVTec AD IJCV 2021).

Run `python src/metrics.py` for the built-in self-test.
"""

from __future__ import annotations

import numpy as np


def _as_1d(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(-1)


def auroc(scores, labels) -> float:
    """AUROC via the Mann-Whitney U statistic with average ranks for ties."""
    s = _as_1d(scores)
    y = _as_1d(labels).astype(np.int64)
    if s.shape != y.shape:
        raise ValueError(f"scores/labels shape mismatch: {s.shape} vs {y.shape}")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("labels must be binary 0/1")
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires at least one positive and one negative sample")

    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    # ranks are in sorted order; map back to original indices before summing
    orig_ranks = np.empty(s.size, dtype=np.float64)
    orig_ranks[order] = ranks
    u_pos = float(orig_ranks[y == 1].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(u_pos / (n_pos * n_neg))


def average_precision(scores, labels) -> float:
    """Tie-aware average precision over all pixels/samples (higher score = positive)."""
    s = _as_1d(scores)
    y = _as_1d(labels).astype(np.int64)
    if s.shape != y.shape:
        raise ValueError(f"scores/labels shape mismatch: {s.shape} vs {y.shape}")
    n_pos = int(y.sum())
    if n_pos == 0:
        raise ValueError("average precision requires at least one positive sample")

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    ap = 0.0
    tp = 0
    fp = 0
    prev_recall = 0.0
    i = 0
    n = s.size
    while i < n:
        j = i
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        group_pos = int(y_sorted[i:j].sum())
        group_n = j - i
        tp += group_pos
        fp += group_n - group_pos
        recall = tp / n_pos
        precision = tp / max(tp + fp, 1)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return float(ap)


def auprom(anomaly_maps, masks, max_fpr: float = 0.3, num_thresholds: int = 50) -> float:
    """AUPRO: area under the PRO curve for FPR in [0, max_fpr], / max_fpr.

    anomaly_maps/masks: arrays of shape (N, H, W); masks binary {0,1}.
    Thresholds are swept as a fixed linear grid over the pooled score range
    (no per-image tuning).
    """
    try:
        from scipy import ndimage
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("AUPRO requires scipy (pip install scipy)") from exc

    maps = np.asarray(anomaly_maps, dtype=np.float32)
    gts = (np.asarray(masks) > 0).astype(np.uint8)
    if maps.ndim != 3 or gts.shape != maps.shape:
        raise ValueError(f"expected matching (N,H,W) arrays, got {maps.shape} vs {gts.shape}")
    n, h, w = maps.shape
    normal_pixels = int((gts == 0).sum())
    if normal_pixels == 0:
        raise ValueError("AUPRO requires normal (mask==0) pixels")
    if int(gts.sum()) == 0:
        raise ValueError("AUPRO requires at least one anomaly pixel")

    # Ground-truth connected components (8-connectivity), stored per image.
    structure = np.ones((3, 3), dtype=np.uint8)
    gt_components: list[tuple[int, np.ndarray]] = []
    for idx in range(n):
        if not gts[idx].any():
            continue
        labels, count = ndimage.label(gts[idx], structure=structure)
        for comp_id in range(1, count + 1):
            comp = labels == comp_id
            if comp.any():
                gt_components.append((idx, comp))
    if not gt_components:
        raise ValueError("AUPRO: no ground-truth connected components found")

    lo = float(maps.min())
    hi = float(maps.max())
    thresholds = np.linspace(hi, lo, int(num_thresholds))
    points: list[tuple[float, float]] = []
    for thr in thresholds:
        pred = maps >= thr
        fpr = float((pred & (gts == 0)).sum()) / normal_pixels
        if fpr > max_fpr + 1e-12:
            continue
        pred_labels = []
        for idx in range(n):
            if pred[idx].any():
                lbl, _ = ndimage.label(pred[idx], structure=structure)
                pred_labels.append(lbl)
            else:
                pred_labels.append(None)
        overlaps = []
        for idx, comp in gt_components:
            lbl = pred_labels[idx]
            if lbl is None:
                overlaps.append(0.0)
                continue
            sizes = np.bincount(lbl[comp], minlength=int(lbl.max()) + 1)
            sizes[0] = 0
            overlaps.append(float(sizes.max()) / float(comp.sum()))
        pro = float(np.mean(overlaps))
        points.append((fpr, pro))

    if not points:
        return 0.0
    points.sort(key=lambda p: p[0])
    fprs = [0.0] + [p[0] for p in points]
    pros = [0.0] + [p[1] for p in points]
    if fprs[-1] < max_fpr:
        # Extrapolate the last PRO value up to max_fpr (conservative, common practice).
        fprs.append(max_fpr)
        pros.append(pros[-1])
    area = float(np.trapz(np.asarray(pros, dtype=np.float64), np.asarray(fprs, dtype=np.float64)))
    return float(np.clip(area / max_fpr, 0.0, 1.0))


def evaluate_category(
    image_scores,
    image_labels,
    anomaly_maps,
    masks,
    max_fpr: float = 0.3,
    num_thresholds: int = 50,
    with_prom: bool = True,
) -> dict:
    """Compute the metric dict for one category of one run."""
    scores = _as_1d(image_scores)
    labels = _as_1d(image_labels).astype(np.int64)
    maps = np.asarray(anomaly_maps, dtype=np.float32)
    gts = (np.asarray(masks) > 0).astype(np.uint8)
    if maps.shape != gts.shape:
        raise ValueError(f"anomaly_maps/masks shape mismatch: {maps.shape} vs {gts.shape}")
    if maps.shape[0] != scores.shape[0] or scores.shape[0] != labels.shape[0]:
        raise ValueError("image scores, labels and maps disagree on number of test images")

    out = {
        "image_auroc": auroc(scores, labels),
        "pixel_auroc": auroc(maps.reshape(-1), gts.reshape(-1)),
        "pixel_ap": average_precision(maps.reshape(-1), gts.reshape(-1)),
        "pixel_auprom": None,
    }
    if with_prom and gts.any():
        try:
            out["pixel_auprom"] = auprom(maps, gts, max_fpr=max_fpr, num_thresholds=num_thresholds)
        except RuntimeError:
            out["pixel_auprom"] = None
    return out


def _self_test() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert abs(auroc([0.1, 0.2, 0.3, 0.7, 0.8, 0.9], labels) - 1.0) < 1e-12
    assert abs(auroc([0.9, 0.8, 0.7, 0.3, 0.2, 0.1], labels) - 0.0) < 1e-12
    assert abs(auroc([0.5] * 6, labels) - 0.5) < 1e-12
    assert abs(auroc([0.2, 0.4, 0.1, 0.3, 0.5, 0.6], labels) - 8 / 9) < 1e-12
    assert abs(average_precision([0.1, 0.2, 0.3, 0.7, 0.8, 0.9], labels) - 1.0) < 1e-12
    bad = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]  # three negatives ranked before the three positives
    assert abs(average_precision(bad, labels) - (0.25 + 0.4 + 0.5) / 3) < 1e-9
    try:
        import scipy  # noqa: F401
        maps = np.zeros((2, 4, 4), dtype=np.float32)
        maps[1, 1:3, 1:3] = 1.0
        masks = (maps > 0.5).astype(np.uint8)
        v = auprom(maps, masks, max_fpr=0.3, num_thresholds=10)
        assert 0.0 <= v <= 1.0, v
        assert abs(v - 1.0) < 1e-6, v
    except ImportError:
        print("[self-test] scipy not installed; AUPRO skipped")
    print("[self-test] metrics ok")


if __name__ == "__main__":
    _self_test()
