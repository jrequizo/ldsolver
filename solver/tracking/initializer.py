from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from solver.vision.segmentation import detect_objects


@dataclass
class TargetTemplate:
    contour: np.ndarray
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    area: float
    gray_patch: np.ndarray
    edge_patch: np.ndarray
    grad_patch: np.ndarray
    mask_patch: np.ndarray
    annulus_patch: np.ndarray


def initialize_target(image: np.ndarray, segmentation_config: dict) -> TargetTemplate:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(gray, 40, 120)
    grad_patch_full = _gradient_magnitude(gray)

    contour = _find_initial_white_target(hsv)
    if contour is None:
        contour = _fallback_target_contour(image, segmentation_config)
    if contour is None:
        raise RuntimeError("Could not initialize target from frame 0")

    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        raise RuntimeError("Target contour had zero area during initialization")

    center = (
        float(moments["m10"] / moments["m00"]),
        float(moments["m01"] / moments["m00"]),
    )
    area = float(cv2.contourArea(contour))
    x, y, w, h = cv2.boundingRect(contour)
    frame_h, frame_w = gray.shape
    pad = max(10, int(round(max(w, h) * 0.6)))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(frame_w, x + w + pad)
    y1 = min(frame_h, y + h + pad)

    patch_gray = gray[y0:y1, x0:x1].copy()
    patch_edges = edges[y0:y1, x0:x1].copy()
    patch_grad = grad_patch_full[y0:y1, x0:x1].copy()

    patch_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    shifted = contour.copy()
    shifted[:, 0, 0] -= x0
    shifted[:, 0, 1] -= y0
    cv2.drawContours(patch_mask, [shifted], -1, 255, thickness=cv2.FILLED)

    outline_width = max(3, int(round(max(w, h) * 0.14)))
    dilated = cv2.dilate(
        patch_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outline_width * 2 + 1, outline_width * 2 + 1)),
    )
    eroded = cv2.erode(
        patch_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outline_width * 2 + 1, outline_width * 2 + 1)),
    )
    annulus = cv2.subtract(dilated, eroded)

    return TargetTemplate(
        contour=contour,
        bbox=(x, y, w, h),
        center=center,
        area=area,
        gray_patch=patch_gray,
        edge_patch=patch_edges,
        grad_patch=patch_grad,
        mask_patch=patch_mask,
        annulus_patch=annulus,
    )


def _find_initial_white_target(hsv: np.ndarray) -> np.ndarray | None:
    white_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 210], dtype=np.uint8),
        np.array([180, 45, 255], dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    frame_h, frame_w = hsv.shape[:2]
    frame_center = np.array([frame_w / 2.0, frame_h / 2.0], dtype=np.float32)
    best_contour = None
    best_score = None
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < 200.0:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        center = np.array(
            [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]],
            dtype=np.float32,
        )
        x, y, w, h = cv2.boundingRect(contour)
        distance = float(np.linalg.norm(center - frame_center))
        aspect = w / max(h, 1)
        score = area - 3.0 * distance - 25.0 * abs(aspect - 1.0)
        if best_score is None or score > best_score:
            best_score = score
            best_contour = contour
    return best_contour


def _fallback_target_contour(image: np.ndarray, segmentation_config: dict) -> np.ndarray | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    objects, _, _ = detect_objects(image, segmentation_config)
    if not objects:
        return None

    frame_h, frame_w = gray.shape
    frame_center = np.array([frame_w / 2.0, frame_h / 2.0], dtype=np.float32)
    best = None
    best_score = None
    for obj in objects:
        contour = obj.contour
        center = np.array([obj.center[0], obj.center[1]], dtype=np.float32)
        distance = float(np.linalg.norm(center - frame_center))
        x, y, w, h = obj.bbox
        local_mask = np.zeros((h, w), dtype=np.uint8)
        shifted = contour.copy()
        shifted[:, 0, 0] -= x
        shifted[:, 0, 1] -= y
        cv2.drawContours(local_mask, [shifted], -1, 255, thickness=cv2.FILLED)
        patch = gray[y : y + h, x : x + w]
        brightness = float(cv2.mean(patch, mask=local_mask)[0]) / 255.0
        score = obj.detection_confidence * 2.0 + brightness - 0.05 * distance
        if best_score is None or score > best_score:
            best_score = score
            best = contour
    return best


def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(grad_x, grad_y)
    return cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
