from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class FrameData:
    index: int
    image: np.ndarray
    clean_image: np.ndarray
    valid_mask: np.ndarray
    blur_score: float
    difference_score: float
    transform_to_world: np.ndarray | None = None


@dataclass
class DirectionCandidate:
    theta: float
    probability: float
    source: str


@dataclass
class PuzzleObject:
    id: int
    center: tuple[float, float]
    contour: Any
    bbox: tuple[int, int, int, int]
    area: float
    mask: np.ndarray
    detection_confidence: float
    angle_candidates: list[DirectionCandidate] = field(default_factory=list)


@dataclass
class Edge:
    from_id: int
    to_id: int
    theta: float
    score: float
    forward_distance: float
    side_distance: float
    direction_probability: float


@dataclass
class StartSpec:
    position: tuple[float, float]
    theta: float


@dataclass
class ViewportSpec:
    width: int
    height: int
    crop_x: int = 0
    crop_y: int = 0


@dataclass
class PathResult:
    node_ids: list[int]
    score: float
    terminated: bool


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
