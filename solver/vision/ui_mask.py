from __future__ import annotations

import cv2
import numpy as np


def build_ui_mask(image: np.ndarray, config: dict) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(
        hsv,
        np.array(config["green_hsv_low"], dtype=np.uint8),
        np.array(config["green_hsv_high"], dtype=np.uint8),
    )
    white_mask = cv2.inRange(
        hsv,
        np.array(config["white_hsv_low"], dtype=np.uint8),
        np.array(config["white_hsv_high"], dtype=np.uint8),
    )
    cyan_mask = cv2.inRange(
        hsv,
        np.array(config["cyan_hsv_low"], dtype=np.uint8),
        np.array(config["cyan_hsv_high"], dtype=np.uint8),
    )

    ui_mask = cv2.bitwise_or(green_mask, white_mask)
    ui_mask = cv2.bitwise_or(ui_mask, cyan_mask)

    size = int(config["dilation_size"])
    kernel = np.ones((size, size), dtype=np.uint8)
    ui_mask = cv2.dilate(ui_mask, kernel, iterations=int(config["dilation_iterations"]))
    return ui_mask


def clean_frame(image: np.ndarray, ui_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    clean = cv2.inpaint(image, ui_mask, 3, cv2.INPAINT_TELEA)
    valid_mask = cv2.bitwise_not(ui_mask)
    return clean, valid_mask
