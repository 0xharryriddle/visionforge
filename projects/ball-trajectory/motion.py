"""Camera motion from the floor and the walls, frame to frame, with the people left out.

The sample's camera is on a drone or a crane: it tilts and zooms slowly while the rally goes on.
A ball path drawn in image coordinates would then bend with the camera, and the linker would
take camera motion for ball motion. :class:`CameraMotion` therefore estimates, for every frame,
the homography that maps it onto the first frame of its *shot* (the reference): corners are
found on the previous frame outside the people's boxes (players move on their own), followed
into the current frame with pyramidal Lucas-Kanade optical flow and fitted with RANSAC. The
chain of frame-to-frame homographies gives frame -> reference.

A hard cut (two clips joined, a broadcast switching cameras) breaks the chain: few corners can
be followed and the warped previous frame no longer looks like the current one. Then a new shot
starts with its own reference, and everything downstream (linking, flights) resets there.

Plain OpenCV and numpy, no model: the unit tests run it on synthetic images.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

IDENTITY = np.eye(3)


@dataclass(frozen=True)
class MotionStep:
    """Result of :meth:`CameraMotion.update` for one frame."""

    to_ref: np.ndarray
    """3x3 homography from this frame's pixels to the shot's reference frame (its first)."""
    shot: int
    """0 for the first shot; +1 at every detected cut."""
    cut: bool
    """True on the first frame of a new shot (not on the very first frame)."""
    tracked: int
    """Corners followed from the previous frame (0 on a shot's first frame)."""
    inliers: int
    """Corners that agree with the fitted homography."""
    residual: float
    """Mean absolute grey-level difference (0-255) between this frame and the previous one
    warped by the fitted homography, over the area outside the people."""


def people_mask(shape: tuple[int, int], boxes: np.ndarray, scale: float,
                grow: float = 0.15) -> np.ndarray:
    """A uint8 mask, 255 where corners may be taken: everywhere except the (grown) boxes.

    ``boxes`` are ``(N, 4)`` xyxy in full-resolution pixels; ``scale`` maps them onto the
    ``shape`` (rows, cols) of the small working image; ``grow`` enlarges each box by that
    fraction of its size on every side (arms and the ball in the hands stick out of a box).
    """
    mask = np.full(shape, 255, dtype=np.uint8)
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=float).reshape(-1, 4):
        dx, dy = (x2 - x1) * grow, (y2 - y1) * grow
        cv2.rectangle(mask, (int((x1 - dx) * scale), int((y1 - dy) * scale)),
                      (int(np.ceil((x2 + dx) * scale)), int(np.ceil((y2 + dy) * scale))), 0, -1)
    return mask


def apply_h(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a homography to ``(N, 2)`` points (returns ``(N, 2)`` floats)."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) == 0:
        return points
    ones = np.ones((len(points), 1))
    mapped = np.hstack([points, ones]) @ np.asarray(h, dtype=float).T
    return mapped[:, :2] / mapped[:, 2:3]


class CameraMotion:
    """Frame -> shot-reference homographies, with cut detection.

    Args:
        width: Width of the grey working image (the estimate is made at this size).
        max_corners / min_distance: corner detection on the previous frame.
        ransac_px: RANSAC reprojection threshold in working-image pixels.
        min_inliers: fewer agreeing corners than this = a cut.
        cut_residual: a mean grey-level difference after warping above this = a cut.
        exclude_grow: how much the people's boxes are enlarged before their area is excluded.
    """

    def __init__(self, width: int = 640, max_corners: int = 400, min_distance: int = 8,
                 ransac_px: float = 2.0, min_inliers: int = 30, cut_residual: float = 30.0,
                 exclude_grow: float = 0.15) -> None:
        self.width = width
        self.max_corners = max_corners
        self.min_distance = min_distance
        self.ransac_px = ransac_px
        self.min_inliers = min_inliers
        self.cut_residual = cut_residual
        self.exclude_grow = exclude_grow
        self.reset()

    def reset(self) -> None:
        self._previous: np.ndarray | None = None
        self._previous_boxes = np.empty((0, 4))
        self._to_ref = IDENTITY.copy()
        self.shot = 0

    def _small(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = min(1.0, self.width / grey.shape[1])
        if scale < 1.0:
            size = (round(grey.shape[1] * scale), round(grey.shape[0] * scale))
            grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
        return grey, scale

    def estimate(self, previous: np.ndarray, current: np.ndarray, mask: np.ndarray,
                 ) -> tuple[np.ndarray | None, int, int, float]:
        """Homography current -> previous on the small images, with its support:
        ``(h or None, corners tracked, inliers, residual)``."""
        corners = cv2.goodFeaturesToTrack(previous, self.max_corners, 0.01, self.min_distance,
                                          mask=mask)
        if corners is None or len(corners) < 4:
            return None, 0, 0, 255.0
        moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None)
        good = status.ravel() == 1
        if good.sum() < 4:
            return None, int(good.sum()), 0, 255.0
        h, inlier = cv2.findHomography(moved[good], corners[good], cv2.RANSAC, self.ransac_px)
        if h is None:
            return None, int(good.sum()), 0, 255.0
        # How well the fit explains the picture: warp the previous frame onto the current one.
        warped = cv2.warpPerspective(previous, np.linalg.inv(h), previous.shape[::-1],
                                     flags=cv2.INTER_LINEAR, borderValue=0)
        valid = cv2.warpPerspective(mask, np.linalg.inv(h), previous.shape[::-1],
                                    flags=cv2.INTER_NEAREST, borderValue=0) > 0
        diff = cv2.absdiff(warped, current)
        residual = float(diff[valid].mean()) if valid.any() else 255.0
        return h, int(good.sum()), int(inlier.sum()), residual

    def update(self, frame: np.ndarray, people_boxes: np.ndarray | None = None) -> MotionStep:
        """Add the next frame (BGR or grey) and the people's boxes on it (xyxy, pixels)."""
        boxes = np.empty((0, 4)) if people_boxes is None else np.asarray(people_boxes, float)
        current, scale = self._small(frame)
        previous, self._previous = self._previous, current
        previous_boxes, self._previous_boxes = self._previous_boxes, boxes.reshape(-1, 4)
        if previous is None or previous.shape != current.shape:
            self._to_ref = IDENTITY.copy()
            return MotionStep(self._to_ref.copy(), self.shot, False, 0, 0, 0.0)

        mask = people_mask(previous.shape, previous_boxes, scale, self.exclude_grow)
        h, tracked, inliers, residual = self.estimate(previous, current, mask)
        if h is None or inliers < self.min_inliers or residual > self.cut_residual:
            self.shot += 1
            self._to_ref = IDENTITY.copy()
            return MotionStep(self._to_ref.copy(), self.shot, True, tracked, inliers, residual)
        # Back to full resolution: S^-1 h S, with S scaling full -> small.
        s = np.diag([scale, scale, 1.0])
        h_full = np.linalg.inv(s) @ h @ s
        self._to_ref = self._to_ref @ h_full
        self._to_ref /= self._to_ref[2, 2]
        return MotionStep(self._to_ref.copy(), self.shot, False, tracked, inliers, residual)
