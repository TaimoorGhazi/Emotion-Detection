from pathlib import Path
from collections import Counter

from deepface import DeepFace

from app.models.schemas import FrameEmotionResult, EmotionSummary, ModelPrediction
from app.services.contracts import MacroAnalyzerContract
from app.core.settings import settings


def _apply_macro_overrides(emotions: dict[str, float]) -> dict[str, float]:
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


class NullMacroAnalyzer(MacroAnalyzerContract):
    def __init__(self, reason: str = "Macro analyzer disabled"):
        self.reason = reason

    def analyze_frames(
        self,
        frame_paths: list[Path],
        effective_fps: float,
        frame_output_dir_name: str,
    ) -> tuple[list[FrameEmotionResult], EmotionSummary, ModelPrediction]:
        results = [
            FrameEmotionResult(
                frame_index=index,
                timestamp_sec=round(index / effective_fps, 3),
                dominant_emotion="unknown",
                confidence=0.0,
                emotions={},
                face_detected=False,
                frame_path=f"/frames/{frame_output_dir_name}/{frame_path.name}",
            )
            for index, frame_path in enumerate(frame_paths)
        ]

        summary = EmotionSummary(
            dominant_emotion="unknown",
            emotion_distribution={},
            average_confidence=0.0,
            total_frames=len(frame_paths),
            analyzed_frames=0,
        )

        prediction = ModelPrediction(
            label="unknown",
            confidence=0.0,
            scores={},
            status="unavailable",
            provider="none",
            message=self.reason,
        )
        return results, summary, prediction


class DeepFaceMacroAnalyzer(MacroAnalyzerContract):
    def __init__(self, detector_backend: str = "opencv", enforce_detection: bool = False):
        self.detector_backend = detector_backend
        self.enforce_detection = enforce_detection

    def analyze_frame(self, frame_path: Path) -> dict:
        analysis = DeepFace.analyze(
            img_path=str(frame_path),
            actions=["emotion"],
            detector_backend=self.detector_backend,
            enforce_detection=self.enforce_detection,
            silent=True,
        )

        if isinstance(analysis, list) and analysis:
            return analysis[0]
        if isinstance(analysis, dict):
            return analysis
        return {}

    def analyze_frames(
        self,
        frame_paths: list[Path],
        effective_fps: float,
        frame_output_dir_name: str,
    ) -> tuple[list[FrameEmotionResult], EmotionSummary, ModelPrediction]:
        results: list[FrameEmotionResult] = []
        confidence_values: list[float] = []
        dominant_list: list[str] = []

        for index, frame_path in enumerate(frame_paths):
            try:
                analyzed = self.analyze_frame(frame_path)
                emotions = _apply_macro_overrides(analyzed.get("emotion", {}) or {})
                if emotions:
                    dominant = max(emotions, key=lambda k: emotions[k])
                    confidence = float(emotions.get(dominant, 0.0))
                    face_detected = True
                else:
                    dominant = "unknown"
                    confidence = 0.0
                    face_detected = False
            except Exception:
                emotions = {}
                dominant = "unknown"
                confidence = 0.0
                face_detected = False

            if face_detected:
                dominant_list.append(dominant)
                confidence_values.append(confidence)

            results.append(
                FrameEmotionResult(
                    frame_index=index,
                    timestamp_sec=round(index / effective_fps, 3),
                    dominant_emotion=dominant,
                    confidence=round(confidence, 3),
                    emotions={k: round(float(v), 3) for k, v in emotions.items()},
                    face_detected=face_detected,
                    frame_path=f"/frames/{frame_output_dir_name}/{frame_path.name}",
                    macro_emotion=dominant,
                )
            )

        dist = Counter(dominant_list)
        dominant_emotion = dist.most_common(1)[0][0] if dist else "unknown"

        summary = EmotionSummary(
            dominant_emotion=dominant_emotion,
            emotion_distribution=dict(dist),
            average_confidence=round(sum(confidence_values) / len(confidence_values), 3)
            if confidence_values
            else 0.0,
            total_frames=len(frame_paths),
            analyzed_frames=len(dominant_list),
        )

        total = sum(dist.values())
        macro_scores = (
            {label: round((count / total) * 100.0, 3) for label, count in dist.items()} if total > 0 else {}
        )
        macro_prediction = ModelPrediction(
            label=dominant_emotion,
            confidence=summary.average_confidence,
            scores=macro_scores,
            status="ok" if summary.analyzed_frames > 0 else "unavailable",
            provider="deepface",
            message=f"Analyzed {summary.analyzed_frames}/{summary.total_frames} frames",
        )

        return results, summary, macro_prediction


MacroEmotionAnalyzer = DeepFaceMacroAnalyzer
