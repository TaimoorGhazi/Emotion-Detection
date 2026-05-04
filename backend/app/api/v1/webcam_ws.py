"""WebSocket endpoint for real-time webcam emotion analysis.

The frontend captures webcam frames via getUserMedia(), encodes them as
base64 JPEG, and sends them over the WebSocket.  The backend runs
DeepFace (macro) + micro model + SmartWeightedConflictResolver on each
received frame and sends the result back as JSON.

Protocol
--------
Client → Server:  base64-encoded JPEG bytes  (text message)
Server → Client:  JSON with analysis results  (text message)
"""

from __future__ import annotations

import base64
import io
import json
import logging
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from deepface import DeepFace

from app.services.factory import build_micro_analyzer, build_conflict_resolver
from app.services.pipeline import rescore_prediction, map_micro_to_macro
from app.models.schemas import ModelPrediction
from app.core.settings import settings
from app.services.label_policy import LabelStabilizer
from app.services.face_cropper import crop_to_face

logger = logging.getLogger(__name__)
router = APIRouter()

# ── Micro-model singleton (loaded once, reused across connections) ────
_micro_analyzer = None


def _get_micro():
    global _micro_analyzer
    if _micro_analyzer is None:
        _micro_analyzer = build_micro_analyzer()
    return _micro_analyzer


def _decode_frame(data: str) -> np.ndarray:
    """Decode a base64-encoded JPEG/PNG into a BGR numpy array."""
    # Strip optional data-URI prefix  (e.g. "data:image/jpeg;base64,")
    if "," in data[:80]:
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image")
    return img


def _apply_macro_overrides(emotions: Dict[str, float]) -> Dict[str, float]:
    if not emotions:
        base = {label: 0.0 for label in settings.macro_labels} if settings.macro_show_all_labels else {}
        return base

    updated = {k: float(v) for k, v in emotions.items()}
    if "sadness" in updated and "sad" not in updated:
        updated["sad"] = updated.pop("sadness")
    if settings.macro_drop_sad:
        updated.pop("sad", None)
        updated.pop("sadness", None)
    if settings.macro_sad_weight_enabled:
        if "sad" in updated:
            updated["sad"] = updated["sad"] * float(settings.macro_sad_weight)
        if "sadness" in updated:
            updated["sadness"] = updated["sadness"] * float(settings.macro_sad_weight)
    if settings.macro_neutral_weight_enabled and "neutral" in updated:
        updated["neutral"] = updated["neutral"] * float(settings.macro_neutral_weight)
    if settings.macro_show_all_labels:
        for label in settings.macro_labels:
            updated.setdefault(label, 0.0)
    return updated


def _map_micro_scores(micro_scores: Dict[str, float], macro_emotions: Dict[str, float]) -> Dict[str, float]:
    mapped: Dict[str, float] = {}
    for micro_label, score in micro_scores.items():
        macro_label = map_micro_to_macro(micro_label, macro_emotions)
        mapped[macro_label] = mapped.get(macro_label, 0.0) + float(score)
    return mapped


@router.websocket("/ws/webcam")
async def webcam_ws(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket webcam connection accepted")

    # Pre-build the DeepFace emotion model once to avoid cold-start lag
    try:
        DeepFace.build_model(task="facial_attribute", model_name="Emotion")
    except Exception:
        pass

    micro = _get_micro()
    resolver = build_conflict_resolver()
    stabilizer = LabelStabilizer(
        window=settings.switch_window,
        switch_streak=settings.switch_streak,
        switch_ratio=settings.switch_ratio,
    )

    # Smoothing buffer – sliding window of recent emotion dicts
    SMOOTHING_WINDOW = 5
    emotion_buffer: deque[dict[str, float]] = deque(maxlen=SMOOTHING_WINDOW)

    try:
        while True:
            # Receive base64 frame from client
            raw_msg = await websocket.receive_text()

            t0 = time.perf_counter()
            try:
                frame = _decode_frame(raw_msg)
            except Exception as exc:
                await websocket.send_json({"error": f"decode failed: {exc}"})
                continue

            # ── MACRO: DeepFace on the full frame ──────────────────
            macro_emotions: Dict[str, float] = {}
            macro_dominant = "unknown"
            macro_confidence = 0.0
            face_box: Optional[Dict[str, int]] = None

            try:
                results = DeepFace.analyze(
                    img_path=frame,
                    actions=["emotion"],
                    detector_backend="opencv",
                    enforce_detection=False,
                    silent=True,
                )
                if isinstance(results, list) and results:
                    dem = results[0]
                elif isinstance(results, dict):
                    dem = results
                else:
                    dem = {}

                macro_emotions = _apply_macro_overrides(dem.get("emotion", {}) or {})
                if macro_emotions:
                    macro_dominant = max(macro_emotions, key=lambda k: macro_emotions[k])
                    macro_confidence = float(macro_emotions.get(macro_dominant, 0.0))
                else:
                    macro_dominant = "unknown"
                    macro_confidence = 0.0

                # Extract face bounding box
                region = dem.get("region", {})
                if region:
                    face_box = {
                        "x": int(region.get("x", 0)),
                        "y": int(region.get("y", 0)),
                        "w": int(region.get("w", 0)),
                        "h": int(region.get("h", 0)),
                    }
            except Exception as exc:
                logger.warning("DeepFace analysis error: %s", exc)

            # ── MICRO: micro model on the same frame ───────────────
            micro_label = "unknown"
            micro_confidence = 0.0
            micro_scores: Dict[str, float] = {}
            micro_provider = "unknown"

            try:
                # Save frame to a temp file for the micro analyzer
                tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
                micro_frame = frame
                if settings.micro_face_only_webcam:
                    micro_frame, _bbox = crop_to_face(frame, scale=settings.micro_face_scale)
                cv2.imwrite(tmp.name, micro_frame)
                tmp.close()

                micro_result = micro.analyze_frames([Path(tmp.name)])
                if micro_result.status == "ok":
                    micro_result = rescore_prediction(
                        micro_result,
                        {
                            "negative": settings.micro_negative_scale,
                            "positive": settings.micro_positive_scale,
                        },
                    )
                    micro_label = micro_result.label
                    micro_confidence = micro_result.confidence
                    micro_scores = dict(micro_result.scores)
                    micro_provider = micro_result.provider
                else:
                    error_msg = micro_result.message if micro_result.message else "unknown"
                    micro_label = f"error: {error_msg}"

                if micro_scores:
                    micro_label = max(micro_scores, key=lambda k: micro_scores[k])
                    micro_confidence = micro_scores[micro_label]

                Path(tmp.name).unlink(missing_ok=True)
            except Exception as exc:
                logger.warning("Micro analysis error: %s", exc)
                micro_label = f"error: {exc}"

            macro_pred = ModelPrediction(
                label=macro_dominant,
                confidence=macro_confidence,
                scores=macro_emotions,
                status="ok" if macro_dominant != "unknown" else "unavailable",
                provider="deepface",
            )
            
            # ── Resolve Conflicts ───────────────
            resolution = resolver.resolve(macro_pred, micro_result if 'micro_result' in locals() else ModelPrediction(label="unknown", confidence=0.0, scores={}, status="unavailable", provider="unknown"))
            raw_label = resolution.final_label
            final_label = stabilizer.update(raw_label)
            strategy = resolution.strategy
            reason = f"raw={raw_label} stable={final_label}"

            # ── Combined probabilities (macro + micro weighted blend) ──
            macro_w = settings.macro_weight
            micro_w = settings.micro_weight

            mapped_micro = _map_micro_scores(micro_scores, macro_emotions) if micro_scores else {}
            combined: Dict[str, float] = {}
            for label in set(macro_emotions.keys()) | set(mapped_micro.keys()):
                combined[label] = (macro_emotions.get(label, 0.0) * macro_w) + (
                    mapped_micro.get(label, 0.0) * micro_w
                )

            # ── Smoothing over combined probabilities ──────────────
            if combined:
                emotion_buffer.append(combined)

            smoothed: Dict[str, float] = {}
            if emotion_buffer:
                for buf_entry in emotion_buffer:
                    for k, v in buf_entry.items():
                        smoothed[k] = smoothed.get(k, 0.0) + v
                for k in smoothed:
                    smoothed[k] = round(smoothed[k] / len(emotion_buffer), 2)

            if settings.macro_show_all_labels:
                for label in settings.macro_labels:
                    smoothed.setdefault(label, 0.0)

            elapsed = round((time.perf_counter() - t0) * 1000, 1)

            payload: Dict[str, Any] = {
                "macro": {
                    "label": macro_dominant,
                    "confidence": round(float(macro_confidence), 2),
                    "emotions": {k: round(float(v), 2) for k, v in macro_emotions.items()},
                    "provider": "deepface",
                },
                "micro": {
                    "label": micro_label or "unknown",
                    "confidence": round(float(micro_confidence), 2),
                    "scores": {k: round(float(v), 2) for k, v in micro_scores.items()}
                    if micro_scores
                    else {},
                    "provider": micro_provider,
                },
                "final": {
                    "label": final_label,
                    "strategy": strategy,
                    "reason": reason,
                },
                "smoothed_emotions": {k: round(float(v), 2) for k, v in smoothed.items()},
                "face_box": face_box,
                "latency_ms": float(elapsed),
            }

            # Use json.dumps to avoid numpy float32 serialization issues
            await websocket.send_text(json.dumps(payload, default=lambda o: float(o) if isinstance(o, (np.floating,)) else str(o)))

    except WebSocketDisconnect:
        logger.info("WebSocket webcam connection closed")
    except Exception as exc:
        logger.error("WebSocket error: %s", exc, exc_info=True)
        try:
            await websocket.close(code=1011)
        except Exception:
            pass
