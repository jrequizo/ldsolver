from __future__ import annotations

from dataclasses import dataclass

from solver.models import PathResult


@dataclass
class BeamState:
    path: list[int]
    visited: set[int]
    score: float


def beam_search(
    initial_candidates: list[tuple[int, float]],
    graph: dict[int, list],
    beam_width: int,
    max_steps: int,
    loop_penalty: float,
) -> list[PathResult]:
    beam = [
        BeamState(path=[node_id], visited={node_id}, score=score)
        for node_id, score in initial_candidates[:beam_width]
    ]
    completed: list[PathResult] = []

    if not beam:
        return completed

    for _ in range(max_steps):
        next_beam: list[BeamState] = []
        for state in beam:
            last = state.path[-1]
            edges = graph.get(last, [])
            if not edges:
                completed.append(PathResult(node_ids=state.path, score=state.score, terminated=True))
                continue
            for edge in edges:
                penalty = loop_penalty if edge.to_id in state.visited else 0.0
                new_path = state.path + [edge.to_id]
                new_visited = set(state.visited)
                new_visited.add(edge.to_id)
                next_beam.append(
                    BeamState(
                        path=new_path,
                        visited=new_visited,
                        score=state.score + edge.score - penalty,
                    )
                )

        if not next_beam:
            break
        next_beam.sort(key=lambda item: item.score, reverse=True)
        beam = next_beam[:beam_width]

    completed.extend(PathResult(node_ids=state.path, score=state.score, terminated=False) for state in beam)
    completed.sort(key=lambda item: item.score, reverse=True)
    return completed
