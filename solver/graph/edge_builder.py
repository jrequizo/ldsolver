from __future__ import annotations

import math

import numpy as np

from solver.models import Edge, PuzzleObject


def build_graph(objects: list[PuzzleObject], median_spacing: float, config: dict) -> dict[int, list[Edge]]:
    max_side = max(5.0, median_spacing * float(config["max_side_distance_factor"]))
    max_forward = max(20.0, median_spacing * float(config["median_spacing_factor"]) * 4.0)
    max_edges = int(config["max_edges_per_node"])

    graph: dict[int, list[Edge]] = {}
    for obj in objects:
        edges: list[Edge] = []
        for direction in obj.angle_candidates:
            vx = math.cos(direction.theta)
            vy = math.sin(direction.theta)
            for other in objects:
                if other.id == obj.id:
                    continue
                dx = other.center[0] - obj.center[0]
                dy = other.center[1] - obj.center[1]
                forward = dx * vx + dy * vy
                if forward <= 0 or forward > max_forward:
                    continue
                side = abs(-dy * vx + dx * vy)
                if side > max_side:
                    continue

                distance_penalty = forward / max(median_spacing, 1.0)
                side_penalty = side / max(max_side, 1.0)
                score = (
                    math.log(direction.probability + 1e-6)
                    + math.log(other.detection_confidence + 1e-6)
                    - 0.9 * distance_penalty
                    - 1.7 * side_penalty
                )
                edges.append(
                    Edge(
                        from_id=obj.id,
                        to_id=other.id,
                        theta=direction.theta,
                        score=float(score),
                        forward_distance=float(forward),
                        side_distance=float(side),
                        direction_probability=float(direction.probability),
                    )
                )
        edges.sort(key=lambda item: item.score, reverse=True)
        graph[obj.id] = _dedupe_edges(edges[: max_edges * 3], max_edges)
    return graph


def first_object_candidates(
    origin: tuple[float, float],
    theta: float,
    objects: list[PuzzleObject],
    median_spacing: float,
) -> list[tuple[int, float]]:
    vx = math.cos(theta)
    vy = math.sin(theta)
    max_side = max(5.0, median_spacing * 0.5)
    candidates = []
    for obj in objects:
        dx = obj.center[0] - origin[0]
        dy = obj.center[1] - origin[1]
        forward = dx * vx + dy * vy
        if forward <= 0:
            continue
        side = abs(-dy * vx + dx * vy)
        if side > max_side:
            continue
        score = math.log(obj.detection_confidence + 1e-6) - forward / max(median_spacing, 1.0) - side / max(max_side, 1.0)
        candidates.append((obj.id, float(score)))
    return sorted(candidates, key=lambda item: item[1], reverse=True)


def _dedupe_edges(edges: list[Edge], max_edges: int) -> list[Edge]:
    best_by_target: dict[int, Edge] = {}
    for edge in edges:
        current = best_by_target.get(edge.to_id)
        if current is None or edge.score > current.score:
            best_by_target[edge.to_id] = edge
    deduped = sorted(best_by_target.values(), key=lambda item: item.score, reverse=True)
    return deduped[:max_edges]
