from typing import Any
from pydantic import BaseModel


class FrameEmotionResult(BaseModel):
    frame_index: int
    timestamp_sec: float
    dominant_emotion: str
    confidence: float
    emotions: dict[str, float]
    face_detected: bool
    frame_path: str
    macro_emotion: str = "unknown"
    micro_emotion: str = "unknown"


class EmotionSummary(BaseModel):
    dominant_emotion: str
    emotion_distribution: dict[str, int]
    average_confidence: float
    total_frames: int
    analyzed_frames: int


class ModelPrediction(BaseModel):
    label: str
    confidence: float
    scores: dict[str, float]
    status: str
    provider: str
    message: str | None = None


class MicroPredictResponse(BaseModel):
    """Lightweight response for single-image micro-model inference."""
    image_name: str
    prediction: str
    confidence: float
    scores: dict[str, float]
    provider: str


class ConflictResolutionResult(BaseModel):
    final_label: str
    strategy: str
    reason: str
    macro_label: str
    micro_label: str
    macro_confidence: float
    micro_confidence: float


class VideoAnalysisResponse(BaseModel):
    video_name: str
    fps_used: float
    results: list[FrameEmotionResult]
    summary: EmotionSummary
    macro: ModelPrediction
    micro: ModelPrediction
    resolution: ConflictResolutionResult
    metadata: dict[str, Any]


class ImageAnalysisResponse(BaseModel):
    image_name: str
    frame: FrameEmotionResult
    macro: ModelPrediction
    micro: ModelPrediction
    resolution: ConflictResolutionResult
    metadata: dict[str, Any]
