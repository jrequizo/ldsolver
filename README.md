# Visual Puzzle Solver Prototype

This repository now contains a first working prototype for online tracking of the puzzle object that starts at the viewport center.

Current scope:

- video, screenshot, or screenshot-directory input
- UI masking for reticle and bright overlays
- frame-0 target initialization near the viewport center
- sequential per-frame tracking of the same physical object
- confidence and visibility-mode output for every processed frame
- tracked overlay video plus debug images and JSON report

## Install

```bash
python -m pip install -r requirements.txt
```

## Run

Tracking run:

```bash
python main.py s12.mp4 --output-dir output_s12_tracking
```

Sample app:

```bash
streamlit run sample_app.py
```

## Outputs

The tracker writes:

- `report.json`
- `tracked_overlay.mp4`
- `debug/init_overlay.png`
- `debug/tracking_trail.png`
- `debug/tracked_last_frame.png`
- `tracks` in `report.json`, one estimate per processed frame

## Notes

- The active execution path is now an online tracker rather than a board solver.
- The tracker initializes from frame 0 and does not use future-frame reconstruction.
- The target model currently relies on brightness, contour shape, edge strength, and local template similarity.
