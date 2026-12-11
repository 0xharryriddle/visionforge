"""Ground truth for measuring the matte: a chroma key of green-screen footage, and the metrics.

Used only by ``evaluate.py``. The demo never keys anything: its output always comes from the
segmentation model. A green-screen clip gives an exact reference: key it once to get the
person's alpha, put the person on another background with that alpha, and the alpha *is* the
correct matte of the new picture. The model then sees the composite, never the green screen.

Model-free, unit-tested in ``tests/test_background_replace.py``.
"""

from __future__ import annotations

import cv2
import numpy as np


def greenness(frame: np.ndarray) -> np.ndarray:
    """``G - max(R, B)`` per pixel (float32): high on a green screen, about 0 or below on skin,
    hair and most clothes."""
    b, g, r = (frame[..., i].astype(np.float32) for i in range(3))
    return g - np.maximum(r, b)


def chroma_key(frame: np.ndarray, low: float, high: float, min_area: int = 400) -> np.ndarray:
    """Alpha (float32, 1 = person) of a green-screen frame.

    Pixels with greenness at or below ``low`` are foreground, at or above ``high`` background,
    linear in between (soft hair and motion blur). Islands of foreground smaller than
    ``min_area`` px (specks in the screen) are removed, and holes smaller than ``min_area`` px
    inside the person (a green reflection) are filled.
    """
    if high <= low:
        raise ValueError("high must be greater than low")
    alpha = 1.0 - np.clip((greenness(frame) - low) / (high - low), 0.0, 1.0)
    return clean_alpha(alpha.astype(np.float32), min_area)


def clean_alpha(alpha: np.ndarray, min_area: int) -> np.ndarray:
    """Remove foreground islands and fill background holes smaller than ``min_area`` px."""
    alpha = alpha.copy()
    if min_area <= 0:
        return alpha
    for value, target in ((True, 0.0), (False, 1.0)):
        binary = ((alpha >= 0.5) == value).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        small = [k for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] < min_area]
        if not value:
            # a background region touching the frame edge is real background, whatever its size
            height, width = alpha.shape
            small = [k for k in small
                     if stats[k, cv2.CC_STAT_LEFT] > 0 and stats[k, cv2.CC_STAT_TOP] > 0
                     and stats[k, cv2.CC_STAT_LEFT] + stats[k, cv2.CC_STAT_WIDTH] < width
                     and stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT] < height]
        if small:
            alpha[np.isin(labels, small)] = target
    return alpha


def despill(frame: np.ndarray) -> np.ndarray:
    """Limit green to ``max(R, B)`` so the green screen's reflection on the person's edges
    does not show on the new background."""
    out = frame.copy()
    limit = np.maximum(frame[..., 0], frame[..., 2])
    out[..., 1] = np.minimum(frame[..., 1], limit)
    return out


def compose(frame: np.ndarray, alpha: np.ndarray, background: np.ndarray) -> np.ndarray:
    """``alpha x frame + (1 - alpha) x background`` as uint8 (the test picture)."""
    a = alpha.astype(np.float32)[..., None]
    out = frame.astype(np.float32) * a + background.astype(np.float32) * (1 - a)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# -- metrics ---------------------------------------------------------------------------------


def iou(gt: np.ndarray, pred: np.ndarray) -> float:
    """Mask IoU of two boolean masks (1.0 when both are empty)."""
    union = np.count_nonzero(gt | pred)
    return float(np.count_nonzero(gt & pred)) / union if union else 1.0


def inner_band(mask: np.ndarray, width: int) -> np.ndarray:
    """Mask pixels within ``width`` px of the mask's outline (inside the mask)."""
    m = mask.astype(np.uint8)
    if not m.any():
        return mask.astype(bool)
    distance = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return (distance > 0) & (distance <= width)


def boundary_iou(gt: np.ndarray, pred: np.ndarray, width: int = 5) -> float:
    """Boundary IoU (Cheng et al., CVPR 2021): the IoU of the two masks' inner bands of
    ``width`` px. Unlike mask IoU it does not get better just because the person is large:
    it only looks at the edges."""
    return iou(inner_band(gt, width), inner_band(pred, width))


def edge_band(gt: np.ndarray, width: int) -> np.ndarray:
    """Pixels within ``width`` px of the ground-truth outline, on either side."""
    m = gt.astype(np.uint8)
    inside = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform(1 - m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return ((m > 0) & (inside <= width)) | ((m == 0) & (outside <= width))


def band_error(gt_alpha: np.ndarray, pred_alpha: np.ndarray, width: int = 10) -> float:
    """Mean absolute alpha error (0-1) in the band of ``width`` px around the true outline:
    halo, fringe, cut-off edges and missing hair all show up here."""
    band = edge_band(gt_alpha >= 0.5, width)
    if not band.any():
        return 0.0
    return float(np.abs(gt_alpha[band] - pred_alpha[band]).mean())


def edge_distance(gt: np.ndarray, pred: np.ndarray) -> float:
    """Mean distance in px between the two outlines (symmetric: each outline pixel's distance
    to the other outline, averaged over both). ``nan`` when either mask is empty."""
    def outline(mask: np.ndarray) -> np.ndarray:
        m = mask.astype(np.uint8)
        return (m - cv2.erode(m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE)) > 0

    a, b = outline(gt), outline(pred)
    if not a.any() or not b.any():
        return float("nan")
    to_b = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    to_a = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return float((to_b[a].sum() + to_a[b].sum()) / (a.sum() + b.sum()))
