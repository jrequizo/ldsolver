from __future__ import annotations

import argparse
import math
from pathlib import Path

from solver.config import load_config
from solver.models import StartSpec, ViewportSpec
from solver.pipeline import PuzzleSolver


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prototype visual puzzle solver")
    parser.add_argument("input", help="Video file, screenshot, or directory of screenshots")
    parser.add_argument("--output-dir", default="output", help="Directory for reports and debug images")
    parser.add_argument("--config", help="Optional YAML config override")
    parser.add_argument("--start-x", type=float, help="Manual start X coordinate in board space")
    parser.add_argument("--start-y", type=float, help="Manual start Y coordinate in board space")
    parser.add_argument("--start-theta-deg", type=float, help="Manual start direction in degrees")
    parser.add_argument("--no-stitch", action="store_true", help="Disable mosaic stitching and use the best frame")
    parser.add_argument("--viewport-width", type=int, default=1366, help="Full screen width for mapped output coordinates")
    parser.add_argument("--viewport-height", type=int, default=768, help="Full screen height for mapped output coordinates")
    parser.add_argument("--crop-x", type=int, default=310, help="Crop X offset inside the full viewport")
    parser.add_argument("--crop-y", type=int, default=113, help="Crop Y offset inside the full viewport")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    config = load_config(args.config)
    solver = PuzzleSolver(config)

    start = None
    if args.start_x is not None or args.start_y is not None or args.start_theta_deg is not None:
        if args.start_x is None or args.start_y is None or args.start_theta_deg is None:
            parser.error("--start-x, --start-y, and --start-theta-deg must be provided together")
        start = StartSpec(
            position=(float(args.start_x), float(args.start_y)),
            theta=math.radians(float(args.start_theta_deg)),
        )

    output_dir = Path(args.output_dir)
    viewport = ViewportSpec(
        width=int(args.viewport_width),
        height=int(args.viewport_height),
        crop_x=int(args.crop_x),
        crop_y=int(args.crop_y),
    )
    solver.solve(
        input_path=args.input,
        output_dir=str(output_dir),
        start=start,
        stitch=not args.no_stitch,
        viewport=viewport,
    )
    return 0
