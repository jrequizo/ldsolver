from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from solver.models import FrameData


@dataclass
class MosaicResult:
    board: np.ndarray
    source: str
    transforms: list[np.ndarray]
    diagnostics: dict


def build_mosaic(frames: list[FrameData], config: dict) -> MosaicResult:
    if len(frames) == 1 or not config["enabled"]:
        frame = max(frames, key=lambda item: item.blur_score)
        frame.transform_to_world = np.eye(3, dtype=np.float32)
        return MosaicResult(
            board=frame.clean_image.copy(),
            source="single_frame",
            transforms=[frame.transform_to_world],
            diagnostics={
                "frames_used": 1,
                "accepted_pairs": 0,
                "rejected_pairs": max(len(frames) - 1, 0),
                "avg_inliers": 0.0,
                "mosaic_source_frame_index": frame.index,
            },
        )

    orb = cv2.ORB_create(int(config["max_features"]))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    transforms = [np.eye(3, dtype=np.float32)]
    inlier_counts: list[int] = []
    rejected_pairs = 0

    for prev, curr in zip(frames, frames[1:]):
        prev_gray = cv2.cvtColor(prev.clean_image, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr.clean_image, cv2.COLOR_BGR2GRAY)
        prev_kp, prev_des = orb.detectAndCompute(prev_gray, prev.valid_mask)
        curr_kp, curr_des = orb.detectAndCompute(curr_gray, curr.valid_mask)

        if prev_des is None or curr_des is None or len(prev_kp) < 8 or len(curr_kp) < 8:
            transforms.append(transforms[-1].copy())
            rejected_pairs += 1
            continue

        matches = matcher.match(curr_des, prev_des)
        matches = sorted(matches, key=lambda match: match.distance)[:200]

        if len(matches) < 8:
            transforms.append(transforms[-1].copy())
            rejected_pairs += 1
            continue

        curr_pts = np.float32([curr_kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        prev_pts = np.float32([prev_kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        affine, inliers = cv2.estimateAffinePartial2D(
            curr_pts,
            prev_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=float(config["ransac_threshold"]),
        )
        if affine is None or inliers is None:
            transforms.append(transforms[-1].copy())
            rejected_pairs += 1
            continue

        inlier_count = int(inliers.sum())
        if inlier_count < int(config["min_inliers"]):
            transforms.append(transforms[-1].copy())
            rejected_pairs += 1
            continue

        affine3 = np.vstack([affine, [0.0, 0.0, 1.0]]).astype(np.float32)
        transforms.append(transforms[-1] @ affine3)
        inlier_counts.append(inlier_count)

    for frame, transform in zip(frames, transforms):
        frame.transform_to_world = transform

    board = _render_mosaic(frames)
    return MosaicResult(
        board=board,
        source="stitched",
        transforms=transforms,
        diagnostics={
            "frames_used": len(frames),
            "accepted_pairs": len(inlier_counts),
            "rejected_pairs": rejected_pairs,
            "avg_inliers": float(np.mean(inlier_counts)) if inlier_counts else 0.0,
        },
    )


def _render_mosaic(frames: list[FrameData]) -> np.ndarray:
    corners_per_frame = []
    for frame in frames:
        h, w = frame.clean_image.shape[:2]
        corners = np.array(
            [[0, 0], [w, 0], [w, h], [0, h]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(corners, frame.transform_to_world)
        corners_per_frame.append(warped.reshape(-1, 2))

    all_corners = np.vstack(corners_per_frame)
    min_xy = np.floor(all_corners.min(axis=0)).astype(int)
    max_xy = np.ceil(all_corners.max(axis=0)).astype(int)

    width = int(max_xy[0] - min_xy[0] + 1)
    height = int(max_xy[1] - min_xy[1] + 1)
    translate = np.array(
        [[1.0, 0.0, -min_xy[0]], [0.0, 1.0, -min_xy[1]], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )

    accum = np.zeros((height, width, 3), dtype=np.float32)
    counts = np.zeros((height, width, 1), dtype=np.float32)

    for frame in frames:
        transform = translate @ frame.transform_to_world
        warped = cv2.warpPerspective(frame.clean_image, transform, (width, height))
        warped_mask = cv2.warpPerspective(frame.valid_mask, transform, (width, height))
        warped_mask = (warped_mask > 0).astype(np.float32)[..., None]
        accum += warped.astype(np.float32) * warped_mask
        counts += warped_mask

    counts = np.maximum(counts, 1.0)
    board = (accum / counts).astype(np.uint8)
    return board
