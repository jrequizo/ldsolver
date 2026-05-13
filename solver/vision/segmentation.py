from __future__ import annotations

import cv2
import numpy as np

from solver.models import PuzzleObject


def detect_objects(board: np.ndarray, config: dict) -> tuple[list[PuzzleObject], dict, np.ndarray]:
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blur = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    sharpened = cv2.addWeighted(enhanced, 1.6, blur, -0.6, 0)

    edges = cv2.Canny(sharpened, 60, 160)
    adaptive_dark = cv2.adaptiveThreshold(
        sharpened,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        5,
    )
    blackhat = cv2.morphologyEx(sharpened, cv2.MORPH_BLACKHAT, np.ones((9, 9), dtype=np.uint8))
    tophat = cv2.morphologyEx(sharpened, cv2.MORPH_TOPHAT, np.ones((9, 9), dtype=np.uint8))
    _, blackhat_mask = cv2.threshold(blackhat, 18, 255, cv2.THRESH_BINARY)
    _, tophat_mask = cv2.threshold(tophat, 18, 255, cv2.THRESH_BINARY)
    grad_x = cv2.Sobel(sharpened, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(sharpened, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(grad_x, grad_y)
    grad = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, grad_mask = cv2.threshold(grad, 30, 255, cv2.THRESH_BINARY)

    candidate_mask = cv2.bitwise_or(edges, adaptive_dark)
    candidate_mask = cv2.bitwise_or(candidate_mask, blackhat_mask)
    candidate_mask = cv2.bitwise_or(candidate_mask, tophat_mask)
    candidate_mask = cv2.bitwise_or(candidate_mask, grad_mask)
    kernel = np.ones((3, 3), dtype=np.uint8)
    candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    if float(candidate_mask.mean()) > 127.0:
        candidate_mask = cv2.bitwise_not(candidate_mask)

    contours, _ = cv2.findContours(candidate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = float(config["min_area"])
    max_area = float(config["max_area"])

    raw_objects: list[PuzzleObject] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        bbox_area = max(w * h, 1)
        fill_ratio = area / bbox_area
        hull = cv2.convexHull(contour)
        hull_area = max(float(cv2.contourArea(hull)), 1.0)
        solidity = area / hull_area

        if solidity < float(config["min_solidity"]) or fill_ratio < float(config["min_fill_ratio"]) * 0.25:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue

        center = (
            float(moments["m10"] / moments["m00"]),
            float(moments["m01"] / moments["m00"]),
        )
        patch_mask = np.zeros((h, w), dtype=np.uint8)
        shifted = contour.copy()
        shifted[:, 0, 0] -= x
        shifted[:, 0, 1] -= y
        cv2.drawContours(patch_mask, [shifted], -1, 255, thickness=cv2.FILLED)
        confidence = min(1.0, max(0.05, 0.5 * solidity + 0.5 * fill_ratio))

        raw_objects.append(
            PuzzleObject(
                id=len(raw_objects),
                center=center,
                contour=contour,
                bbox=(x, y, w, h),
                area=area,
                mask=patch_mask,
                detection_confidence=confidence,
            )
        )

    merged_objects = _merge_objects(raw_objects, config)
    for index, obj in enumerate(merged_objects):
        obj.id = index

    diagnostics = {
        "raw_candidates": len(raw_objects),
        "merged_objects": len(merged_objects),
        "median_area": float(np.median([obj.area for obj in merged_objects])) if merged_objects else 0.0,
        "median_spacing": _estimate_median_spacing(merged_objects),
    }
    return merged_objects, diagnostics, candidate_mask


def _merge_objects(objects: list[PuzzleObject], config: dict) -> list[PuzzleObject]:
    if not objects:
        return []
    sizes = [max(obj.bbox[2], obj.bbox[3]) for obj in objects]
    median_size = float(np.median(sizes)) if sizes else 0.0
    max_distance = median_size * float(config["merge_center_distance_factor"])

    kept: list[PuzzleObject] = []
    for obj in sorted(objects, key=lambda item: item.detection_confidence, reverse=True):
        if any(_distance(obj.center, other.center) < max_distance for other in kept):
            continue
        kept.append(obj)
    return kept


def _estimate_median_spacing(objects: list[PuzzleObject]) -> float:
    if len(objects) < 2:
        return 1.0
    distances = []
    for obj in objects:
        nearest = min(
            _distance(obj.center, other.center)
            for other in objects
            if other.id != obj.id
        )
        distances.append(nearest)
    return float(np.median(distances)) if distances else 1.0


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    ax, ay = a
    bx, by = b
    return float(np.hypot(ax - bx, ay - by))
