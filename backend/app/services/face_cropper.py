from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def detect_face_box(frame_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        return None

    faces = sorted(faces, key=lambda box: box[2] * box[3], reverse=True)
    x, y, w, h = faces[0]
    return int(x), int(y), int(w), int(h)


def scale_face_box(face_box: Tuple[int, int, int, int], frame_shape, scale: float = 1.2):
    x, y, w, h = face_box
    center_x = x + w / 2
    center_y = y + h / 2
    half_w = (w * scale) / 2
    half_h = (h * scale) / 2

    x1 = int(max(center_x - half_w, 0))
    y1 = int(max(center_y - half_h, 0))
    x2 = int(min(center_x + half_w, frame_shape[1]))
    y2 = int(min(center_y + half_h, frame_shape[0]))
    return x1, y1, x2, y2


def crop_to_face(frame_bgr: np.ndarray, scale: float = 1.2) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    face_box = detect_face_box(frame_bgr)
    if face_box is None:
        return frame_bgr, None

    x1, y1, x2, y2 = scale_face_box(face_box, frame_bgr.shape, scale=scale)
    return frame_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)


def crop_frames_to_faces(
    frame_paths: list[Path],
    output_dir: Path,
    scale: float = 1.2,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cropped_paths: list[Path] = []

    for frame_path in frame_paths:
        frame = cv2.imread(str(frame_path))
        if frame is None:
            cropped_paths.append(frame_path)
            continue

        cropped, _bbox = crop_to_face(frame, scale=scale)
        out_path = output_dir / frame_path.name
        cv2.imwrite(str(out_path), cropped)
        cropped_paths.append(out_path)

    return cropped_paths
