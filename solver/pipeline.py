from __future__ import annotations

import json
from pathlib import Path

from solver.input.video_reader import read_input_frames
from solver.models import StartSpec, ViewportSpec
from solver.tracking.initializer import initialize_target
from solver.tracking.render import render_tracking_artifacts
from solver.tracking.tracker import track_target
from solver.vision.ui_mask import build_ui_mask, clean_frame


class PuzzleSolver:
    def __init__(self, config: dict):
        self.config = config

    def solve(
        self,
        input_path: str,
        output_dir: str,
        start: StartSpec | None = None,
        stitch: bool | None = None,
        viewport: ViewportSpec | None = None,
    ) -> dict:
        del start
        del stitch

        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)

        frames = read_input_frames(
            input_path,
            target_fps=0.0,
            max_frames=int(self.config["frame_extraction"]["max_frames"]),
        )
        for frame in frames:
            ui_mask = build_ui_mask(frame.image, self.config["ui_mask"])
            frame.clean_image, frame.valid_mask = clean_frame(frame.image, ui_mask)

        template = initialize_target(frames[0].clean_image, self.config["segmentation"])
        tracking = track_target(frames, template, self.config["segmentation"])
        artifacts = render_tracking_artifacts(
            frames=frames,
            tracking=tracking,
            output_dir=output_root,
            fps=float(self.config["frame_extraction"]["fps"]),
        )

        first_estimate = tracking.estimates[0]
        last_estimate = tracking.estimates[-1]
        report = {
            "input_path": str(input_path),
            "mode": "online_tracker",
            "frames_total": len(frames),
            "viewport": None if viewport is None else {
                "width": int(viewport.width),
                "height": int(viewport.height),
                "crop_x": int(viewport.crop_x),
                "crop_y": int(viewport.crop_y),
            },
            "initial_target": self._serialize_estimate(first_estimate, viewport),
            "current_target": self._serialize_estimate(last_estimate, viewport),
            "tracking_summary": {
                "mean_confidence": float(sum(item.confidence for item in tracking.estimates) / max(len(tracking.estimates), 1)),
                "min_confidence": float(min(item.confidence for item in tracking.estimates)),
                "max_confidence": float(max(item.confidence for item in tracking.estimates)),
                "lost_frames": int(sum(1 for item in tracking.estimates if not item.found)),
                "initial_bbox": {
                    "x": int(template.bbox[0]),
                    "y": int(template.bbox[1]),
                    "w": int(template.bbox[2]),
                    "h": int(template.bbox[3]),
                },
            },
            "artifacts": artifacts,
            "tracks": [self._serialize_estimate(item, viewport) for item in tracking.estimates],
        }
        with (output_root / "report.json").open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        return report

    def _serialize_estimate(self, estimate, viewport):
        screen_x = float(estimate.position[0] + (viewport.crop_x if viewport is not None else 0))
        screen_y = float(estimate.position[1] + (viewport.crop_y if viewport is not None else 0))
        result = {
            "frame_index": int(estimate.frame_index),
            "crop_position": {
                "x": float(estimate.position[0]),
                "y": float(estimate.position[1]),
            },
            "confidence": float(estimate.confidence),
            "visible_mode": estimate.visible_mode,
            "found": bool(estimate.found),
        }
        if viewport is not None:
            result["screen_position"] = {
                "x": screen_x,
                "y": screen_y,
                "viewport_width": int(viewport.width),
                "viewport_height": int(viewport.height),
                "in_bounds": 0.0 <= screen_x < viewport.width and 0.0 <= screen_y < viewport.height,
            }
        return result
