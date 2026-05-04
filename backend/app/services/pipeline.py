from collections import Counter
from pathlib import Path
import tempfile

from app.models.schemas import FrameEmotionResult, EmotionSummary, VideoAnalysisResponse, ImageAnalysisResponse
from app.services.contracts import (
    MacroAnalyzerContract,
    MicroAnalyzerContract,
    ConflictResolverContract,
)
from app.services.emotion_analyzer import NullMacroAnalyzer
from app.services.video_processor import VideoProcessor
from app.services.preprocessor import FramePreprocessor
from app.services.label_policy import LabelStabilizer
from app.services.face_cropper import crop_frames_to_faces
from app.core.settings import settings
from app.models.schemas import ModelPrediction

# ── Utility helpers ─────────────────────────────────

def _negative_macro_emotions() -> set[str]:
    emotions = {"angry", "disgust", "fear", "sad", "sadness"}
    if settings.macro_drop_sad:
        emotions.discard("sad")
        emotions.discard("sadness")
    return emotions

def rescore_prediction(
    prediction: ModelPrediction,
    scale_map: dict[str, float],
) -> ModelPrediction:
    if not prediction.scores or prediction.status != "ok":
        return prediction

    rescaled = {
        k: v * scale_map.get(k, 1.0) for k, v in prediction.scores.items()
    }
    total = sum(rescaled.values()) or 1.0
    rescaled = {k: (v / total) * 100.0 for k, v in rescaled.items()}
    best_label = max(rescaled, key=lambda k: rescaled[k])

    return ModelPrediction(
        label=best_label,
        confidence=round(rescaled[best_label], 3),
        scores={k: round(v, 3) for k, v in rescaled.items()},
        status=prediction.status,
        provider=prediction.provider,
        message=prediction.message,
    )

def apply_micro_neutral_mode(micro_label: str, mode: str) -> str | None:
    mode = (mode or "all").lower()
    if mode == "none":
        return None
    if mode == "non_neutral" and micro_label.lower() == "neutral":
        return None
    return micro_label

def map_micro_to_macro(micro_label: str, macro_emotions: dict[str, float]) -> str:
    lbl = micro_label.lower()
    if lbl == "positive":
        return "happy"
    if lbl == "surprise":
        return "surprise"
    if lbl == "neutral":
        return "neutral"
    neg_scores = {
        k: v for k, v in macro_emotions.items()
        if k.lower() in _negative_macro_emotions()
    }
    if neg_scores:
        return max(neg_scores, key=lambda k: neg_scores[k])
    return "neutral"
class VideoEmotionPipeline:
    def __init__(
        self,
        video_processor: VideoProcessor,
        preprocessor: FramePreprocessor,
        macro_analyzer: MacroAnalyzerContract,
        micro_analyzer: MicroAnalyzerContract,
        conflict_resolver: ConflictResolverContract,
    ):
        self.video_processor = video_processor
        self.preprocessor = preprocessor
        self.macro_analyzer = macro_analyzer
        self.micro_analyzer = micro_analyzer
        self.conflict_resolver = conflict_resolver

    def run(
        self,
        video_name: str,
        video_path: Path,
        frame_output_dir: Path,
        sampling_fps: float,
        max_frames: int,
    ) -> VideoAnalysisResponse:
        frame_paths, source_fps, effective_fps = self.video_processor.extract_frames(
            video_path=video_path,
            output_dir=frame_output_dir,
            sampling_fps=sampling_fps,
            max_frames=max_frames,
        )

        processed_frames = self.preprocessor.preprocess(frame_paths)

        results, summary, macro_prediction = self.macro_analyzer.analyze_frames(
            frame_paths=processed_frames,
            effective_fps=effective_fps,
            frame_output_dir_name=frame_output_dir.name,
        )
        # Feed raw colour frames to micro — the preprocessor converts to
        # grayscale for DeepFace, but ResNet/CNN micro models need colour.
        micro_frame_paths = frame_paths
        temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if settings.micro_face_only_video:
            temp_dir = tempfile.TemporaryDirectory(prefix="micro_faces_")
            micro_frame_paths = crop_frames_to_faces(
                frame_paths,
                Path(temp_dir.name),
                scale=settings.micro_face_scale,
            )

        micro_prediction = self.micro_analyzer.analyze_frames(micro_frame_paths)
        if temp_dir is not None:
            temp_dir.cleanup()

            # Removed score scaling for macro and micro predictions

        # Set micro_emotion for each frame, filling gaps with nearest neighbor
        per_frame_micro = getattr(self.micro_analyzer, "_per_frame_data", {})
        
        if per_frame_micro:
            # First pass: set micro_emotion for analyzed frames
            for i, result in enumerate(results):
                micro_data = per_frame_micro.get(i)
                if micro_data:
                    micro_emotion = micro_data["label"]
                    results[i] = FrameEmotionResult(
                        frame_index=result.frame_index,
                        timestamp_sec=result.timestamp_sec,
                        dominant_emotion=result.dominant_emotion,
                        confidence=result.confidence,
                        emotions=result.emotions,
                        face_detected=result.face_detected,
                        frame_path=result.frame_path,
                        macro_emotion=getattr(result, 'macro_emotion', 'unknown'),
                        micro_emotion=micro_emotion,
                    )
            
            # Second pass: fill gaps with nearest neighbor micro prediction
            analyzed_indices = sorted(per_frame_micro.keys())
            if analyzed_indices:
                for i, result in enumerate(results):
                    if i not in per_frame_micro:
                        nearest = min(analyzed_indices, key=lambda x: abs(x - i))
                        pf = per_frame_micro[nearest]
                        micro_emotion = pf["label"]
                        results[i] = FrameEmotionResult(
                            frame_index=result.frame_index,
                            timestamp_sec=result.timestamp_sec,
                            dominant_emotion=result.dominant_emotion,
                            confidence=result.confidence,
                            emotions=result.emotions,
                            face_detected=result.face_detected,
                            frame_path=result.frame_path,
                            macro_emotion=getattr(result, 'macro_emotion', 'unknown'),
                            micro_emotion=micro_emotion,
                        )
        elif micro_prediction.status == "ok":
            # Fallback: if no per-frame data is available (e.g. ViT or HSTA), use overall prediction
            for i, result in enumerate(results):
                results[i] = FrameEmotionResult(
                    frame_index=result.frame_index,
                    timestamp_sec=result.timestamp_sec,
                    dominant_emotion=result.dominant_emotion,
                    confidence=result.confidence,
                    emotions=result.emotions,
                    face_detected=result.face_detected,
                    frame_path=result.frame_path,
                    macro_emotion=getattr(result, 'macro_emotion', 'unknown'),
                    micro_emotion=micro_prediction.label,
                )
        else:
            # Fallback for errors: display the error message in the UI so the user knows what failed
            error_msg = micro_prediction.message if micro_prediction.message else "unknown"
            for i, result in enumerate(results):
                results[i] = FrameEmotionResult(
                    frame_index=result.frame_index,
                    timestamp_sec=result.timestamp_sec,
                    dominant_emotion=result.dominant_emotion,
                    confidence=result.confidence,
                    emotions=result.emotions,
                    face_detected=result.face_detected,
                    frame_path=result.frame_path,
                    macro_emotion=getattr(result, 'macro_emotion', 'unknown'),
                    micro_emotion=f"error: {error_msg}",
                )

        # --- When macro is disabled, overlay micro per-frame predictions ---
        per_frame_data = getattr(self.micro_analyzer, "_per_frame_data", None)
        if isinstance(self.macro_analyzer, NullMacroAnalyzer) and per_frame_data:
            # Apply direct micro predictions
            for i, result in enumerate(results):
                if i in per_frame_data:
                    pf = per_frame_data[i]
                    results[i] = FrameEmotionResult(
                        frame_index=result.frame_index,
                        timestamp_sec=result.timestamp_sec,
                        dominant_emotion=pf["label"],
                        confidence=pf["confidence"],
                        emotions=pf["scores"],
                        face_detected=True,
                        frame_path=result.frame_path,
                        macro_emotion="unknown",
                        micro_emotion=pf["label"],
                    )

            # Fill gaps: assign each unanalyzed frame the prediction of its
            # nearest analyzed neighbour so no frames stay "unknown".
            analyzed_indices = sorted(per_frame_data.keys())
            if analyzed_indices:
                for i, result in enumerate(results):
                    if i not in per_frame_data:
                        nearest = min(analyzed_indices, key=lambda x: abs(x - i))
                        pf = per_frame_data[nearest]
                        results[i] = FrameEmotionResult(
                            frame_index=result.frame_index,
                            timestamp_sec=result.timestamp_sec,
                            dominant_emotion=pf["label"],
                            confidence=pf["confidence"],
                            emotions=pf["scores"],
                            face_detected=True,
                            frame_path=result.frame_path,
                            macro_emotion="unknown",
                            micro_emotion=pf["label"],
                        )

            # Recompute summary from updated per-frame results
            analyzed = [r for r in results if r.dominant_emotion != "unknown"]
            if analyzed:
                emotion_counts = Counter(r.dominant_emotion for r in analyzed)
                dominant = emotion_counts.most_common(1)[0][0]
                avg_conf = sum(r.confidence for r in analyzed) / len(analyzed)
                summary = EmotionSummary(
                    dominant_emotion=dominant,
                    emotion_distribution=dict(emotion_counts),
                    average_confidence=round(avg_conf, 2),
                    total_frames=len(results),
                    analyzed_frames=len(analyzed),
                )

        # --- Override neutral frames with micro predictions ---
            # Removed neutral frame overrides

        # --- Stabilize per-frame labels (raw vs stable) ---
        stabilizer = LabelStabilizer(
            window=settings.switch_window,
            switch_streak=settings.switch_streak,
            switch_ratio=settings.switch_ratio,
        )
        stable_changed = False
        for idx, result in enumerate(results):
            stable_label = stabilizer.update(result.dominant_emotion)
            if stable_label != result.dominant_emotion:
                results[idx] = FrameEmotionResult(
                    frame_index=result.frame_index,
                    timestamp_sec=result.timestamp_sec,
                    dominant_emotion=stable_label,
                    confidence=result.confidence,
                    emotions=result.emotions,
                    face_detected=result.face_detected,
                    frame_path=result.frame_path,
                    macro_emotion=result.macro_emotion,
                    micro_emotion=result.micro_emotion,
                )
                stable_changed = True

        if stable_changed:
            analyzed = [r for r in results if r.dominant_emotion != "unknown"]
            if analyzed:
                emotion_counts = Counter(r.dominant_emotion for r in analyzed)
                dominant = emotion_counts.most_common(1)[0][0]
                avg_conf = sum(r.confidence for r in analyzed) / len(analyzed)
                summary = EmotionSummary(
                    dominant_emotion=dominant,
                    emotion_distribution=dict(emotion_counts),
                    average_confidence=round(avg_conf, 2),
                    total_frames=len(results),
                    analyzed_frames=len(analyzed),
                )

        resolution = self.conflict_resolver.resolve(macro_prediction, micro_prediction)

        return VideoAnalysisResponse(
            video_name=video_name,
            fps_used=round(effective_fps, 3),
            results=results,
            summary=summary,
            macro=macro_prediction,
            micro=micro_prediction,
            resolution=resolution,
            metadata={
                "source_fps": round(source_fps, 3),
                "sampled_frames": len(frame_paths),
                "processed_frames": len(processed_frames),
                "final_label": resolution.final_label,
            },
        )

    def run_image(
        self,
        image_name: str,
        image_path: Path,
        frame_output_dir: Path,
    ) -> ImageAnalysisResponse:
        """Analyse a single uploaded image (no video extraction)."""
        import shutil

        # Copy image into the frames directory so it's served via /frames
        dest = frame_output_dir / image_path.name
        shutil.copy2(str(image_path), str(dest))
        frame_paths = [dest]
        processed_frames = self.preprocessor.preprocess(frame_paths)
        if not processed_frames:
            raise RuntimeError("Failed to preprocess the uploaded image")

        results, _summary, macro_prediction = self.macro_analyzer.analyze_frames(
            frame_paths=processed_frames,
            effective_fps=1.0,
            frame_output_dir_name=frame_output_dir.name,
        )
        # Feed raw colour frame to micro (preprocessor grayscale hurts CNNs)
        micro_frame_paths = frame_paths
        temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if settings.micro_face_only_video:
            temp_dir = tempfile.TemporaryDirectory(prefix="micro_faces_")
            micro_frame_paths = crop_frames_to_faces(
                frame_paths,
                Path(temp_dir.name),
                scale=settings.micro_face_scale,
            )

        micro_prediction = self.micro_analyzer.analyze_frames(micro_frame_paths)
        if temp_dir is not None:
            temp_dir.cleanup()

        if macro_prediction.status == "ok":
            macro_prediction = rescore_prediction(
                macro_prediction,
                {"sad": settings.macro_sad_scale},
            )
        if micro_prediction.status == "ok":
            micro_prediction = rescore_prediction(
                micro_prediction,
                {
                    "negative": settings.micro_negative_scale,
                    "positive": settings.micro_positive_scale,
                },
            )

        # --- When macro is disabled, overlay micro prediction ---
        per_frame_data = getattr(self.micro_analyzer, "_per_frame_data", None)
        if isinstance(self.macro_analyzer, NullMacroAnalyzer) and per_frame_data and 0 in per_frame_data:
            pf = per_frame_data[0]
            results[0] = FrameEmotionResult(
                frame_index=results[0].frame_index,
                timestamp_sec=results[0].timestamp_sec,
                dominant_emotion=pf["label"],
                confidence=pf["confidence"],
                emotions=pf["scores"],
                face_detected=True,
                frame_path=results[0].frame_path,
                macro_emotion="unknown",
                micro_emotion=pf["label"],
            )
        elif isinstance(self.macro_analyzer, NullMacroAnalyzer) and micro_prediction.status == "ok":
            results[0] = FrameEmotionResult(
                frame_index=results[0].frame_index,
                timestamp_sec=results[0].timestamp_sec,
                dominant_emotion=micro_prediction.label,
                confidence=micro_prediction.confidence,
                emotions=micro_prediction.scores,
                face_detected=True,
                frame_path=results[0].frame_path,
                macro_emotion="unknown",
                micro_emotion=micro_prediction.label,
            )

        # --- Set micro_emotion if not set ---
        if results and results[0].micro_emotion == "unknown" and micro_prediction.status == "ok":
            # Extract from per-frame data if available
            if per_frame_data and 0 in per_frame_data:
                results[0].micro_emotion = per_frame_data[0]["label"]
            else:
                results[0].micro_emotion = micro_prediction.label

        # --- Stabilize per-frame labels (not really needed for T=1, but keeps logic consistent) ---
        if not isinstance(self.macro_analyzer, NullMacroAnalyzer) and per_frame_data and 0 in per_frame_data:
            if results[0].dominant_emotion.lower() == "neutral":
                pf = per_frame_data[0]
                micro_lbl = apply_micro_neutral_mode(pf["label"], settings.micro_neutral_mode)
                if micro_lbl is not None:
                    mapped = map_micro_to_macro(micro_lbl, results[0].emotions)
                    results[0] = FrameEmotionResult(
                        frame_index=0,
                        timestamp_sec=0.0,
                        dominant_emotion=mapped,
                        confidence=pf["confidence"],
                        emotions=results[0].emotions,
                        face_detected=results[0].face_detected,
                        frame_path=results[0].frame_path,
                        macro_emotion=results[0].macro_emotion,
                        micro_emotion=micro_lbl,
                    )

        resolution = self.conflict_resolver.resolve(macro_prediction, micro_prediction)

        frame_result = results[0] if results else FrameEmotionResult(
            frame_index=0,
            timestamp_sec=0.0,
            dominant_emotion="unknown",
            confidence=0.0,
            emotions={},
            face_detected=False,
            frame_path="",
        )

        return ImageAnalysisResponse(
            image_name=image_name,
            frame=frame_result,
            macro=macro_prediction,
            micro=micro_prediction,
            resolution=resolution,
            metadata={
                "processed": len(processed_frames),
                "final_label": resolution.final_label,
            },
        )
