from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from solver.models import FrameData, TrackingResult


TRACK_COLOR = (255, 0, 255)


def render_tracking_artifacts(
    frames: list[FrameData],
    tracking: TrackingResult,
    output_dir: Path,
    fps: float,
) -> dict:
    debug_dir = output_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    by_index = {estimate.frame_index: estimate for estimate in tracking.estimates}
    trail_canvas = frames[-1].image.copy()
    init_overlay = frames[0].image.copy()
    x, y, w, h = tracking.initial_bbox
    cv2.rectangle(init_overlay, (x, y), (x + w, y + h), TRACK_COLOR, 2, cv2.LINE_AA)

    video_path = output_dir / "tracked_overlay.mp4"
    height, width = frames[0].image.shape[:2]
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(float(fps), 1.0),
        (width, height),
    )

    trail_points = []
    for frame in frames:
        estimate = by_index[frame.index]
        point = (int(round(estimate.position[0])), int(round(estimate.position[1])))
        trail_points.append(point)
        overlay = frame.image.copy()
        cv2.circle(overlay, point, 14, TRACK_COLOR, 3, cv2.LINE_AA)
        cv2.circle(overlay, point, 4, TRACK_COLOR, -1, cv2.LINE_AA)
        cv2.putText(
            overlay,
            f"{estimate.visible_mode} {estimate.confidence:.2f}",
            (max(8, point[0] + 18), max(24, point[1] - 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            TRACK_COLOR,
            2,
            cv2.LINE_AA,
        )
        writer.write(overlay)

    writer.release()

    for idx in range(1, len(trail_points)):
        cv2.line(trail_canvas, trail_points[idx - 1], trail_points[idx], TRACK_COLOR, 2, cv2.LINE_AA)
    if trail_points:
        cv2.circle(trail_canvas, trail_points[-1], 14, TRACK_COLOR, 3, cv2.LINE_AA)
        cv2.circle(trail_canvas, trail_points[0], 8, (0, 255, 255), 2, cv2.LINE_AA)

    last_overlay = frames[-1].image.copy()
    if trail_points:
        cv2.circle(last_overlay, trail_points[-1], 14, TRACK_COLOR, 3, cv2.LINE_AA)
        cv2.circle(last_overlay, trail_points[-1], 4, TRACK_COLOR, -1, cv2.LINE_AA)

    init_path = debug_dir / "init_overlay.png"
    trail_path = debug_dir / "tracking_trail.png"
    last_path = debug_dir / "tracked_last_frame.png"
    cv2.imwrite(str(init_path), init_overlay)
    cv2.imwrite(str(trail_path), trail_canvas)
    cv2.imwrite(str(last_path), last_overlay)

    return {
        "overlay_video": str(video_path),
        "init_overlay": str(init_path),
        "tracking_trail": str(trail_path),
        "tracked_last_frame": str(last_path),
    }
