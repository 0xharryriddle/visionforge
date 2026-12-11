"""Keep the platform geometry on the platform when the camera moves a little.

The geometry (edge, safety line, zones) is drawn once, on a reference frame. A camera on a pole
or a tripod stays put and needs nothing more; a hand-held camera - like the one that filmed the
sample - drifts by tens of pixels over a minute, which is more than the width of the danger
strip. :class:`CameraMotion` estimates, for every frame, the similarity transform (shift,
rotation, uniform scale) that maps the reference frame onto it, from ORB features matched on the
static scene (people and trains are masked out, they move on their own), and moves the geometry
with it. It also gives the transform between consecutive frames, so frame differencing can
compare a frame with the previous one warped into place.

Model-free and unit-tested on synthetic, shifted images (``tests/test_platform_safety.py``).
"""

from __future__ import annotations

import cv2
import numpy as np

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def to_3x3(affine: np.ndarray) -> np.ndarray:
    return np.vstack([np.asarray(affine, dtype=float), [0.0, 0.0, 1.0]])


def apply(affine: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform ``(N, 2)`` points with a 2x3 affine matrix."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    return points @ np.asarray(affine, dtype=float)[:, :2].T + np.asarray(affine)[:, 2]


def relative(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """2x3 transform from the previous frame to the current one, both given as
    reference -> frame transforms."""
    return (to_3x3(current) @ np.linalg.inv(to_3x3(previous)))[:2]


class CameraMotion:
    """Similarity transform from the reference frame to each new frame.

    Args:
        features: ORB features per frame.
        min_inliers: Fewer RANSAC inliers than this and the previous transform is kept
            (a frame filled by a passing train has few static features left).
        max_shift: A transform that moves the frame centre by more than this fraction of the
            frame width away from the previous one is rejected the same way (a bad match).
        mask_dilate: Pixels by which the masks of moving objects are grown before features are
            taken from what is left.
        scale: Features are found on the frame resized by this factor (0.5: a quarter of the
            pixels, about twice as fast, slightly less exact); the transform is returned in
            full-size pixels.
    """

    def __init__(self, *, features: int = 1500, min_inliers: int = 40, max_shift: float = 0.08,
                 mask_dilate: int = 15, scale: float = 1.0) -> None:
        if not 0 < scale <= 1:
            raise ValueError("scale must be in (0, 1]")
        self.orb = cv2.ORB_create(features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.min_inliers = min_inliers
        self.max_shift = max_shift
        self.kernel = np.ones((mask_dilate, mask_dilate), np.uint8) if mask_dilate > 0 else None
        self.scale = scale
        self.reference: tuple | None = None
        self.transform = IDENTITY.copy()
        self.inliers = 0
        self.kept_previous = 0
        """Frames on which the estimate was rejected and the previous transform kept."""

    def _static(self, shape: tuple[int, int], moving: np.ndarray | None) -> np.ndarray:
        static = np.full(shape, 255, np.uint8)
        if moving is not None and np.any(moving):
            moving = moving.astype(np.uint8)
            if self.kernel is not None:
                moving = cv2.dilate(moving, self.kernel)
            static[moving > 0] = 0
        return static

    def update(self, gray: np.ndarray, moving: np.ndarray | None = None) -> np.ndarray:
        """Feed one grey frame (and a boolean mask of moving objects); return the 2x3
        reference -> frame transform. The first frame becomes the reference."""
        small, small_moving = gray, moving
        if self.scale < 1:
            size = (max(1, round(gray.shape[1] * self.scale)),
                    max(1, round(gray.shape[0] * self.scale)))
            small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            if moving is not None:
                small_moving = cv2.resize(moving.astype(np.uint8), size,
                                          interpolation=cv2.INTER_NEAREST) > 0
        keypoints, descriptors = self.orb.detectAndCompute(small, self._static(small.shape,
                                                                                small_moving))
        if self.reference is None:
            self.reference = (keypoints, descriptors)
            self.transform, self.inliers = IDENTITY.copy(), len(keypoints)
            return self.transform
        estimate, inliers = self._estimate(keypoints, descriptors)
        width = gray.shape[1]
        centre = np.array([[gray.shape[1] / 2, gray.shape[0] / 2]])
        if (estimate is None or inliers < self.min_inliers
                or np.linalg.norm(apply(estimate, centre) - apply(self.transform, centre))
                > self.max_shift * width):
            self.kept_previous += 1
            self.inliers = inliers
            return self.transform
        self.transform, self.inliers = estimate, inliers
        return self.transform

    def _estimate(self, keypoints, descriptors) -> tuple[np.ndarray | None, int]:
        ref_points, ref_descriptors = self.reference
        if descriptors is None or ref_descriptors is None or len(keypoints) < 3:
            return None, 0
        pairs = [m[0] for m in self.matcher.knnMatch(ref_descriptors, descriptors, k=2)
                 if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(pairs) < 3:
            return None, len(pairs)
        source = np.float32([ref_points[m.queryIdx].pt for m in pairs]) / self.scale
        target = np.float32([keypoints[m.trainIdx].pt for m in pairs]) / self.scale
        estimate, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                                         ransacReprojThreshold=3.0)
        return estimate, 0 if inliers is None else int(inliers.sum())
