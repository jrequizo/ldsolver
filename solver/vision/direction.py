from __future__ import annotations

import math

import cv2
import numpy as np

from solver.models import DirectionCandidate, PuzzleObject


def infer_directions(objects: list[PuzzleObject], config: dict) -> list[PuzzleObject]:
    for obj in objects:
        hypotheses: list[DirectionCandidate] = []
        farthest = _farthest_point_direction(obj.contour)
        if farthest is not None:
            hypotheses.append(DirectionCandidate(farthest[0], farthest[1], "farthest_point"))

        for theta, confidence in _pca_axis_directions(obj.contour):
            hypotheses.append(DirectionCandidate(theta, confidence, "pca_axis"))

        sharp = _sharpest_tip_direction(obj.contour)
        if sharp is not None:
            hypotheses.append(DirectionCandidate(sharp[0], sharp[1], "sharpness"))

        obj.angle_candidates = _cluster_hypotheses(hypotheses, float(config["angle_cluster_degrees"]))
        if not obj.angle_candidates and hypotheses:
            best = max(hypotheses, key=lambda item: item.probability)
            obj.angle_candidates = [best]
    return objects


def _farthest_point_direction(contour: np.ndarray) -> tuple[float, float] | None:
    pts = contour[:, 0, :].astype(np.float32)
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None
    center = np.array(
        [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]],
        dtype=np.float32,
    )
    dists = np.linalg.norm(pts - center, axis=1)
    tip = pts[int(np.argmax(dists))]
    vec = tip - center
    theta = float(math.atan2(vec[1], vec[0]))

    mean_dist = float(np.mean(dists)) if len(dists) else 1.0
    confidence = max(0.05, min(1.0, (float(np.max(dists)) - mean_dist) / max(mean_dist, 1.0)))
    return theta, confidence


def _pca_axis_directions(contour: np.ndarray) -> list[tuple[float, float]]:
    pts = contour[:, 0, :].astype(np.float32)
    if len(pts) < 2:
        return []
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered.T)
    values, vectors = np.linalg.eigh(cov)
    order = int(np.argmax(values))
    major = vectors[:, order]
    theta = float(math.atan2(major[1], major[0]))
    elongation = float(values.max() / max(values.min(), 1e-6))
    confidence = max(0.05, min(0.8, (elongation - 1.0) / max(elongation, 1.0)))
    return [(theta, confidence), (_wrap_angle(theta + math.pi), confidence)]


def _sharpest_tip_direction(contour: np.ndarray, offset: int = 5) -> tuple[float, float] | None:
    pts = contour[:, 0, :].astype(np.float32)
    if len(pts) < (offset * 2 + 1):
        return None
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None
    center = np.array(
        [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]],
        dtype=np.float32,
    )

    best_idx = None
    best_angle = None
    for idx in range(len(pts)):
        p = pts[idx]
        a = pts[(idx - offset) % len(pts)]
        b = pts[(idx + offset) % len(pts)]
        va = a - p
        vb = b - p
        denom = np.linalg.norm(va) * np.linalg.norm(vb) + 1e-6
        angle = math.acos(float(np.clip(np.dot(va, vb) / denom, -1.0, 1.0)))
        if best_angle is None or angle < best_angle:
            best_angle = angle
            best_idx = idx

    if best_idx is None or best_angle is None:
        return None

    tip = pts[best_idx]
    vec = tip - center
    theta = float(math.atan2(vec[1], vec[0]))
    confidence = max(0.05, min(1.0, (math.pi - best_angle) / math.pi))
    return theta, confidence


def _cluster_hypotheses(hypotheses: list[DirectionCandidate], cluster_degrees: float) -> list[DirectionCandidate]:
    if not hypotheses:
        return []

    cluster_radius = math.radians(cluster_degrees)
    clusters: list[list[DirectionCandidate]] = []
    for hypothesis in sorted(hypotheses, key=lambda item: item.probability, reverse=True):
        target_cluster = None
        for cluster in clusters:
            center = _weighted_angle(cluster)
            if _angular_distance(center, hypothesis.theta) <= cluster_radius:
                target_cluster = cluster
                break
        if target_cluster is None:
            clusters.append([hypothesis])
        else:
            target_cluster.append(hypothesis)

    totals = [sum(item.probability for item in cluster) for cluster in clusters]
    total_weight = max(sum(totals), 1e-6)
    result = []
    for cluster, weight in sorted(zip(clusters, totals), key=lambda item: item[1], reverse=True):
        probability = weight / total_weight
        if probability < 0.02:
            continue
        result.append(
            DirectionCandidate(
                theta=_weighted_angle(cluster),
                probability=probability,
                source="+".join(sorted({item.source for item in cluster})),
            )
        )
    return result


def _weighted_angle(candidates: list[DirectionCandidate]) -> float:
    sin_total = sum(math.sin(item.theta) * item.probability for item in candidates)
    cos_total = sum(math.cos(item.theta) * item.probability for item in candidates)
    return float(math.atan2(sin_total, cos_total))


def _angular_distance(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def _wrap_angle(theta: float) -> float:
    return float((theta + math.pi) % (2 * math.pi) - math.pi)
