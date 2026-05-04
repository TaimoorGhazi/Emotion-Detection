from abc import ABC, abstractmethod
from pathlib import Path

from app.models.schemas import FrameEmotionResult, EmotionSummary, ModelPrediction, ConflictResolutionResult


class MacroAnalyzerContract(ABC):
    @abstractmethod
    def analyze_frames(
        self,
        frame_paths: list[Path],
        effective_fps: float,
        frame_output_dir_name: str,
    ) -> tuple[list[FrameEmotionResult], EmotionSummary, ModelPrediction]:
        raise NotImplementedError


class MicroAnalyzerContract(ABC):
    @abstractmethod
    def analyze_frames(self, frame_paths: list[Path]) -> ModelPrediction:
        raise NotImplementedError


class ConflictResolverContract(ABC):
    @abstractmethod
    def resolve(self, macro: ModelPrediction, micro: ModelPrediction) -> ConflictResolutionResult:
        raise NotImplementedError
