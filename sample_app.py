from __future__ import annotations

import json
import time
from pathlib import Path
from uuid import uuid4

import cv2
import streamlit as st

from solver.config import load_config
from solver.tracking.initializer import initialize_target
from solver.tracking.tracker import OnlineTargetTracker
from solver.vision.ui_mask import build_ui_mask, clean_frame


APP_VERSION = "tracker-live-v1"
ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "sample_app_runs"
UPLOADS_DIR = RUNS_DIR / "uploads"
TRACK_COLOR = (255, 0, 255)
START_COLOR = (0, 255, 255)


def ensure_dirs() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def list_sample_videos() -> list[Path]:
    return sorted(path for path in ROOT.glob("s*.mp4") if path.is_file())


def persist_upload(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    target = UPLOADS_DIR / f"{Path(uploaded_file.name).stem}_{uuid4().hex[:8]}{suffix}"
    target.write_bytes(uploaded_file.getbuffer())
    return target


def open_capture(input_path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")
    return capture


def make_overlay(frame, estimate, initial_point):
    overlay = frame.copy()
    point = (
        int(round(estimate.position[0])),
        int(round(estimate.position[1])),
    )
    cv2.circle(overlay, point, 14, TRACK_COLOR, 3, cv2.LINE_AA)
    cv2.circle(overlay, point, 4, TRACK_COLOR, -1, cv2.LINE_AA)
    cv2.circle(overlay, initial_point, 8, START_COLOR, 2, cv2.LINE_AA)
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
    return overlay


def track_stream(input_path: Path, playback_fps: float):
    config = load_config(None)
    capture = open_capture(input_path)
    source_fps = capture.get(cv2.CAP_PROP_FPS) or playback_fps or 30.0
    effective_fps = float(playback_fps) if playback_fps > 0 else float(source_fps)
    sleep_seconds = 0.0 if effective_fps <= 0 else 1.0 / effective_fps

    ok, first_frame = capture.read()
    if not ok or first_frame is None:
        capture.release()
        raise RuntimeError(f"No frames decoded from video: {input_path}")

    ui_mask = build_ui_mask(first_frame, config["ui_mask"])
    first_clean, _ = clean_frame(first_frame, ui_mask)
    template = initialize_target(first_clean, config["segmentation"])
    tracker = OnlineTargetTracker(template, config["segmentation"])
    first_estimate = tracker.initial_estimate()
    initial_point = (
        int(round(first_estimate.position[0])),
        int(round(first_estimate.position[1])),
    )

    frame_index = 0
    tracks = []
    lost_frames = 0
    confidence_sum = 0.0
    min_confidence = first_estimate.confidence
    max_confidence = first_estimate.confidence

    current_estimate = first_estimate
    current_frame = first_frame
    while True:
        overlay = make_overlay(current_frame, current_estimate, initial_point)
        tracks.append(
            {
                "frame_index": int(frame_index),
                "crop_position": {
                    "x": float(current_estimate.position[0]),
                    "y": float(current_estimate.position[1]),
                },
                "confidence": float(current_estimate.confidence),
                "visible_mode": current_estimate.visible_mode,
                "found": bool(current_estimate.found),
            }
        )
        confidence_sum += float(current_estimate.confidence)
        min_confidence = min(min_confidence, float(current_estimate.confidence))
        max_confidence = max(max_confidence, float(current_estimate.confidence))
        if not current_estimate.found:
            lost_frames += 1

        yield {
            "frame_index": int(frame_index),
            "overlay": overlay,
            "estimate": tracks[-1],
            "source_fps": float(source_fps),
        }

        ok, next_frame = capture.read()
        if not ok or next_frame is None:
            break

        frame_index += 1
        ui_mask = build_ui_mask(next_frame, config["ui_mask"])
        clean, _ = clean_frame(next_frame, ui_mask)
        current_estimate = tracker.update(clean, frame_index)
        current_frame = next_frame

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    capture.release()
    total_frames = len(tracks)
    yield {
        "complete": True,
        "report": {
            "app_version": APP_VERSION,
            "input_path": str(input_path),
            "mode": "online_tracker_stream",
            "frames_total": int(total_frames),
            "initial_target": tracks[0],
            "current_target": tracks[-1],
            "tracking_summary": {
                "mean_confidence": float(confidence_sum / max(total_frames, 1)),
                "min_confidence": float(min_confidence),
                "max_confidence": float(max_confidence),
                "lost_frames": int(lost_frames),
                "source_fps": float(source_fps),
                "playback_fps": float(effective_fps),
                "initial_bbox": {
                    "x": int(template.bbox[0]),
                    "y": int(template.bbox[1]),
                    "w": int(template.bbox[2]),
                    "h": int(template.bbox[3]),
                },
            },
            "tracks": tracks,
        },
    }


def render_report(report: dict) -> None:
    st.subheader("Run Summary")
    summary = report["tracking_summary"]
    current = report["current_target"]
    initial = report["initial_target"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Frames", int(report["frames_total"]))
    col2.metric("Lost Frames", int(summary["lost_frames"]))
    col3.metric("Mean Confidence", f"{summary['mean_confidence']:.2f}")
    col4.metric("Current Mode", current["visible_mode"])

    st.write(
        f"Initial target: `({initial['crop_position']['x']:.1f}, {initial['crop_position']['y']:.1f})`"
        f"  Current target: `({current['crop_position']['x']:.1f}, {current['crop_position']['y']:.1f})`"
        f"  Confidence: `{current['confidence']:.2f}`"
    )
    st.code(json.dumps(report, indent=2), language="json")


def main() -> None:
    st.set_page_config(page_title="Live Tracker", layout="wide")
    ensure_dirs()

    st.title("Live Tracking Sample App")
    st.caption(APP_VERSION)
    st.write("This app tracks the centered target frame-by-frame and emits coordinates as each observation arrives.")

    sample_videos = list_sample_videos()
    if not sample_videos:
        st.error("No sample videos matching `s*.mp4` were found in the workspace root.")
        return

    default_index = next((idx for idx, path in enumerate(sample_videos) if path.name == "s12.mp4"), 0)

    with st.sidebar:
        st.subheader("Input")
        selected_sample = st.selectbox(
            "Sample clip",
            options=sample_videos,
            index=default_index,
            format_func=lambda path: path.name,
        )
        uploaded = st.file_uploader("Optional uploaded MP4", type=["mp4"])
        playback_fps = st.slider("Playback FPS", min_value=1, max_value=60, value=12, step=1)
        run_clicked = st.button("Start live tracking", type="primary", use_container_width=True)

    frame_placeholder = st.empty()
    metrics_placeholder = st.empty()
    estimate_placeholder = st.empty()
    progress_placeholder = st.empty()
    summary_placeholder = st.empty()

    if not run_clicked:
        st.info("Select a clip and start live tracking.")
        return

    input_path = persist_upload(uploaded) if uploaded is not None else selected_sample
    completed_report = None

    try:
        for event in track_stream(input_path, playback_fps):
            if event.get("complete"):
                completed_report = event["report"]
                break

            estimate = event["estimate"]
            frame_placeholder.image(
                event["overlay"],
                channels="BGR",
                caption=f"{input_path.name} frame {event['frame_index']}",
                use_container_width=True,
            )

            col1, col2, col3, col4 = metrics_placeholder.columns(4)
            col1.metric("Frame", int(event["frame_index"]))
            col2.metric("X", f"{estimate['crop_position']['x']:.1f}")
            col3.metric("Y", f"{estimate['crop_position']['y']:.1f}")
            col4.metric("Confidence", f"{estimate['confidence']:.2f}")

            estimate_placeholder.code(
                json.dumps(
                    {
                        "frame_index": estimate["frame_index"],
                        "crop_position": estimate["crop_position"],
                        "confidence": estimate["confidence"],
                        "visible_mode": estimate["visible_mode"],
                        "found": estimate["found"],
                    },
                    indent=2,
                ),
                language="json",
            )

            progress_placeholder.write(
                f"Streaming observations from `{input_path.name}` at `{event['source_fps']:.2f}` source FPS."
            )
    except Exception as exc:
        st.error(str(exc))
        return

    if completed_report is not None:
        summary_placeholder.success("Tracking run completed.")
        render_report(completed_report)


if __name__ == "__main__":
    main()
