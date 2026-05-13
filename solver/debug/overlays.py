from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from solver.models import PathResult, PuzzleObject, StartSpec


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def draw_objects(board: np.ndarray, objects: list[PuzzleObject]) -> np.ndarray:
    canvas = board.copy()
    for obj in objects:
        x, y, w, h = obj.bbox
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 200, 255), 1)
        cv2.circle(canvas, _pt(obj.center), 3, (0, 255, 0), -1)
        cv2.putText(
            canvas,
            f"{obj.id}:{obj.detection_confidence:.2f}",
            (x, max(0, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def draw_directions(board: np.ndarray, objects: list[PuzzleObject]) -> np.ndarray:
    canvas = draw_objects(board, objects)
    for obj in objects:
        length = max(obj.bbox[2], obj.bbox[3], 16)
        for idx, direction in enumerate(obj.angle_candidates[:3]):
            scale = (1.0 - 0.25 * idx) * direction.probability
            end = (
                obj.center[0] + math.cos(direction.theta) * length * (1.0 + scale),
                obj.center[1] + math.sin(direction.theta) * length * (1.0 + scale),
            )
            color = (50, int(255 * max(0.2, direction.probability)), 255 - 60 * idx)
            cv2.arrowedLine(canvas, _pt(obj.center), _pt(end), color, 2, tipLength=0.25)
    return canvas


def draw_graph(board: np.ndarray, objects: list[PuzzleObject], graph: dict[int, list]) -> np.ndarray:
    canvas = draw_objects(board, objects)
    by_id = {obj.id: obj for obj in objects}
    for edges in graph.values():
        for edge in edges:
            start = by_id[edge.from_id].center
            end = by_id[edge.to_id].center
            color = (0, 180, 255) if edge.score > -3.0 else (120, 120, 255)
            cv2.arrowedLine(canvas, _pt(start), _pt(end), color, 1, tipLength=0.18)
    return canvas


def draw_path(board: np.ndarray, objects: list[PuzzleObject], path: PathResult, start: StartSpec | None = None) -> np.ndarray:
    canvas = draw_objects(board, objects)
    by_id = {obj.id: obj for obj in objects}
    if start is not None:
        cv2.circle(canvas, _pt(start.position), 5, (255, 255, 0), -1)
        arrow_end = (
            start.position[0] + math.cos(start.theta) * 40,
            start.position[1] + math.sin(start.theta) * 40,
        )
        cv2.arrowedLine(canvas, _pt(start.position), _pt(arrow_end), (255, 255, 0), 2, tipLength=0.2)

    for idx, node_id in enumerate(path.node_ids):
        center = by_id[node_id].center
        cv2.putText(
            canvas,
            str(idx + 1),
            (int(center[0]) + 4, int(center[1]) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        if idx > 0:
            prev_center = by_id[path.node_ids[idx - 1]].center
            cv2.arrowedLine(canvas, _pt(prev_center), _pt(center), (0, 0, 255), 2, tipLength=0.22)
    cv2.putText(
        canvas,
        f"score={path.score:.2f} len={len(path.node_ids)}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _pt(point: tuple[float, float]) -> tuple[int, int]:
    return int(round(point[0])), int(round(point[1]))
