from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from solver.models import FrameData


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def variance_of_laplacian(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def mean_absolute_difference(current: np.ndarray, previous: np.ndarray) -> float:
    diff = cv2.absdiff(current, previous)
    return float(np.mean(diff))


def read_input_frames(
    input_path: str,
    target_fps: float,
    max_frames: int,
) -> list[FrameData]:
    path = Path(input_path)
    if path.is_dir():
        return _read_image_directory(path, max_frames)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {input_path}")
        return [
            FrameData(
                index=0,
                image=image,
                clean_image=image.copy(),
                valid_mask=np.full(image.shape[:2], 255, dtype=np.uint8),
                blur_score=variance_of_laplacian(image),
                difference_score=0.0,
            )
        ]
    return _read_video(path, target_fps, max_frames)


def _read_image_directory(path: Path, max_frames: int) -> list[FrameData]:
    frames: list[FrameData] = []
    for index, file_path in enumerate(sorted(path.iterdir())):
        if file_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        image = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        frames.append(
            FrameData(
                index=index,
                image=image,
                clean_image=image.copy(),
                valid_mask=np.full(image.shape[:2], 255, dtype=np.uint8),
                blur_score=variance_of_laplacian(image),
                difference_score=0.0 if not frames else mean_absolute_difference(image, frames[-1].image),
            )
        )
        if len(frames) >= max_frames:
            break
    if not frames:
        raise FileNotFoundError(f"No image frames found in directory: {path}")
    return frames


def _read_video(path: Path, target_fps: float, max_frames: int) -> list[FrameData]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")

    source_fps = capture.get(cv2.CAP_PROP_FPS) or target_fps or 1.0
    stride = 1 if target_fps <= 0 else max(int(round(source_fps / max(target_fps, 0.1))), 1)
    frames: list[FrameData] = []
    previous_image: np.ndarray | None = None
    raw_index = 0

    while len(frames) < max_frames:
        ok, image = capture.read()
        if not ok:
            break
        if raw_index % stride != 0:
            raw_index += 1
            continue

        blur_score = variance_of_laplacian(image)
        difference_score = (
            0.0 if previous_image is None else mean_absolute_difference(image, previous_image)
        )
        frames.append(
            FrameData(
                index=raw_index,
                image=image,
                clean_image=image.copy(),
                valid_mask=np.full(image.shape[:2], 255, dtype=np.uint8),
                blur_score=blur_score,
                difference_score=difference_score,
            )
        )
        previous_image = image
        raw_index += 1

    capture.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from video: {path}")
    return frames
