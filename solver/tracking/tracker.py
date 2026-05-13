from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from solver.models import FrameData
from solver.tracking.initializer import TargetTemplate
from solver.vision.segmentation import detect_objects


@dataclass
class TrackEstimate:
    frame_index: int
    position: tuple[float, float]
    confidence: float
    visible_mode: str
    found: bool


@dataclass
class TrackingResult:
    estimates: list[TrackEstimate]
    initial_bbox: tuple[int, int, int, int]


@dataclass
class OnlineTrackerState:
    template: TargetTemplate
    previous_position: np.ndarray
    previous_confidence: float
    anchor_position: np.ndarray
    frame_index: int


class OnlineTargetTracker:
    def __init__(self, template: TargetTemplate, segmentation_config: dict):
        self.segmentation_config = segmentation_config
        self.state = OnlineTrackerState(
            template=template,
            previous_position=np.array(template.center, dtype=np.float32),
            previous_confidence=1.0,
            anchor_position=np.array(template.center, dtype=np.float32),
            frame_index=0,
        )

    def initial_estimate(self) -> TrackEstimate:
        return TrackEstimate(
            frame_index=0,
            position=self.state.template.center,
            confidence=1.0,
            visible_mode="solid",
            found=True,
        )

    def update(self, image: np.ndarray, frame_index: int) -> TrackEstimate:
        estimate = _track_frame(
            image=image,
            template=self.state.template,
            previous_position=self.state.previous_position,
            previous_confidence=self.state.previous_confidence,
            anchor_position=self.state.anchor_position,
            segmentation_config=self.segmentation_config,
        )
        self.state.previous_position = np.array(estimate["position"], dtype=np.float32)
        self.state.previous_confidence = float(estimate["confidence"])
        self.state.frame_index = int(frame_index)
        return TrackEstimate(frame_index=frame_index, **estimate)


def track_target(frames: list[FrameData], template: TargetTemplate, segmentation_config: dict) -> TrackingResult:
    tracker = OnlineTargetTracker(template, segmentation_config)
    estimates: list[TrackEstimate] = [tracker.initial_estimate()]

    for frame in frames[1:]:
        estimates.append(tracker.update(frame.clean_image, frame.index))

    return TrackingResult(estimates=estimates, initial_bbox=template.bbox)


def _track_frame(
    image: np.ndarray,
    template: TargetTemplate,
    previous_position: np.ndarray,
    previous_confidence: float,
    anchor_position: np.ndarray,
    segmentation_config: dict,
) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 140)
    objects, _, _ = detect_objects(image, segmentation_config)
    search_radius = max(int(max(template.bbox[2], template.bbox[3]) * 3), 42)
    anchor_radius = max(int(max(template.bbox[2], template.bbox[3]) * 1.5), 26)

    best_candidate = None
    best_score = None
    for obj in objects:
        contour = obj.contour
        area = float(obj.area)
        if area < max(12.0, template.area * 0.2) or area > template.area * 3.5:
            continue

        global_center = np.array([obj.center[0], obj.center[1]], dtype=np.float32)
        x, y, w, h = obj.bbox
        local_mask = np.zeros((h, w), dtype=np.uint8)
        shifted = contour.copy()
        shifted[:, 0, 0] -= x
        shifted[:, 0, 1] -= y
        cv2.drawContours(local_mask, [shifted], -1, 255, thickness=cv2.FILLED)
        patch_gray = gray[y : y + h, x : x + w]
        patch_edges = edges[y : y + h, x : x + w]

        shape_cost = cv2.matchShapes(template.contour, contour, cv2.CONTOURS_MATCH_I1, 0.0)
        distance = float(np.linalg.norm(global_center - previous_position))
        anchor_distance = float(np.linalg.norm(global_center - anchor_position))
        if distance > search_radius * 0.9:
            continue
        if anchor_distance > anchor_radius:
            continue
        area_ratio = area / max(template.area, 1.0)
        brightness = float(cv2.mean(patch_gray, mask=local_mask)[0]) / 255.0
        edge_strength = float(cv2.mean(patch_edges, mask=local_mask)[0]) / 255.0
        template_similarity = _template_similarity(patch_gray, patch_edges, local_mask, template)
        score = (
            1.8 * obj.detection_confidence
            + 2.2 * template_similarity
            + 1.4 * edge_strength
            + 0.8 * brightness
            - 0.020 * distance
            - 0.035 * anchor_distance
            - 1.2 * abs(area_ratio - 1.0)
            - 0.9 * shape_cost
        )
        if best_score is None or score > best_score:
            best_score = score
            best_candidate = {
                "position": (float(global_center[0]), float(global_center[1])),
                "brightness": brightness,
                "edge_strength": edge_strength,
                "confidence": _confidence_from_score(score, previous_confidence),
                "found": True,
            }

    fallback = _local_evidence(gray, edges, template, previous_position)
    if best_candidate is None:
        return {
            "position": (float(previous_position[0]), float(previous_position[1])),
            "confidence": max(0.05, min(previous_confidence, fallback["confidence"])),
            "visible_mode": fallback["visible_mode"],
            "found": fallback["found"],
        }

    if fallback["confidence"] > best_candidate["confidence"] + 0.08:
        return {
            "position": (float(previous_position[0]), float(previous_position[1])),
            "confidence": fallback["confidence"],
            "visible_mode": fallback["visible_mode"],
            "found": fallback["found"],
        }

    visible_mode = _visible_mode(best_candidate["brightness"], best_candidate["edge_strength"])
    return {
        "position": best_candidate["position"],
        "confidence": best_candidate["confidence"],
        "visible_mode": visible_mode,
        "found": True,
    }
def _template_similarity(
    patch_gray: np.ndarray,
    patch_edges: np.ndarray,
    patch_mask: np.ndarray,
    template: TargetTemplate,
) -> float:
    target_h, target_w = template.gray_patch.shape
    resized_gray = cv2.resize(patch_gray, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    resized_edges = cv2.resize(patch_edges, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    resized_mask = cv2.resize(patch_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    mask = (template.mask_patch > 0).astype(np.float32) * (resized_mask > 0).astype(np.float32)
    if float(mask.sum()) < 10.0:
        return 0.0
    gray_a = resized_gray.astype(np.float32) / 255.0
    gray_b = template.gray_patch.astype(np.float32) / 255.0
    edge_a = resized_edges.astype(np.float32) / 255.0
    edge_b = template.edge_patch.astype(np.float32) / 255.0
    gray_score = _masked_correlation(gray_a, gray_b, mask)
    edge_score = _masked_correlation(edge_a, edge_b, mask)
    return max(0.0, 0.6 * gray_score + 0.4 * edge_score)


def _masked_correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    weight = float(mask.sum())
    if weight <= 1.0:
        return 0.0
    a_vals = a[mask > 0]
    b_vals = b[mask > 0]
    a_std = float(a_vals.std())
    b_std = float(b_vals.std())
    if a_std < 1e-6 or b_std < 1e-6:
        return 0.0
    corr = float(np.corrcoef(a_vals, b_vals)[0, 1])
    return max(-1.0, min(1.0, corr))


def _confidence_from_score(score: float, previous_confidence: float) -> float:
    raw = 1.0 / (1.0 + np.exp(-score))
    return float(max(0.05, min(1.0, 0.6 * raw + 0.4 * previous_confidence)))


def _visible_mode(brightness: float, edge_strength: float) -> str:
    if brightness >= 0.62:
        return "solid"
    if brightness >= 0.25 or edge_strength >= 0.28:
        return "faded"
    return "outline_only"


def _local_evidence(
    gray: np.ndarray,
    edges: np.ndarray,
    template: TargetTemplate,
    previous_position: np.ndarray,
) -> dict:
    patch_h, patch_w = template.gray_patch.shape
    x0 = max(0, int(round(previous_position[0] - patch_w / 2.0)))
    y0 = max(0, int(round(previous_position[1] - patch_h / 2.0)))
    x1 = min(gray.shape[1], x0 + patch_w)
    y1 = min(gray.shape[0], y0 + patch_h)
    patch_gray = gray[y0:y1, x0:x1]
    patch_edges = edges[y0:y1, x0:x1]
    if patch_gray.size == 0 or patch_edges.size == 0:
        return {"confidence": 0.05, "visible_mode": "outline_only", "found": False}

    mask = template.mask_patch[: patch_gray.shape[0], : patch_gray.shape[1]]
    if float(mask.sum()) < 10.0:
        return {"confidence": 0.05, "visible_mode": "outline_only", "found": False}

    brightness = float(cv2.mean(patch_gray, mask=mask)[0]) / 255.0
    edge_strength = float(cv2.mean(patch_edges, mask=mask)[0]) / 255.0
    similarity = _template_similarity(patch_gray, patch_edges, mask, template)
    confidence = max(0.05, min(1.0, 0.55 * max(similarity, 0.0) + 0.25 * edge_strength + 0.20 * brightness))
    found = similarity > 0.08 or edge_strength > 0.10
    return {
        "confidence": confidence,
        "visible_mode": _visible_mode(brightness, edge_strength),
        "found": found,
    }
