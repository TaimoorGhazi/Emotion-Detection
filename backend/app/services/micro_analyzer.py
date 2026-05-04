from pathlib import Path
import hashlib
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn

from app.models.schemas import ModelPrediction
from app.services.contracts import MicroAnalyzerContract


def _compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_checkpoint_securely(model_path: Path, allow_unsafe_pickle: bool):
    try:
        return torch.load(str(model_path), map_location="cpu", weights_only=True)
    except TypeError:
        if not allow_unsafe_pickle:
            raise RuntimeError(
                "This torch version does not support weights_only loading. "
                "Set MICRO_ALLOW_UNSAFE_PICKLE=true only for trusted checkpoints."
            )
        return torch.load(str(model_path), map_location="cpu")
    except Exception as exc:
        if not allow_unsafe_pickle:
            raise RuntimeError(
                "Safe checkpoint loading failed. "
                "Set MICRO_ALLOW_UNSAFE_PICKLE=true only for trusted checkpoints. "
                f"Original error: {exc}"
            )
        return torch.load(str(model_path), map_location="cpu")


def _verify_checkpoint_hash(model_path: Path, expected_sha256: str | None) -> None:
    if expected_sha256 is None or expected_sha256.strip() == "":
        return

    expected = expected_sha256.strip().lower()
    actual = _compute_sha256(model_path)
    if actual != expected:
        raise RuntimeError(
            "Checkpoint SHA256 mismatch. "
            f"expected={expected} actual={actual}"
        )


class NullMicroAnalyzer(MicroAnalyzerContract):
    def __init__(self, reason: str = "Micro model disabled"):
        self.reason = reason

    def analyze_frames(self, frame_paths: list[Path]) -> ModelPrediction:
        return ModelPrediction(
            label="unknown",
            confidence=0.0,
            scores={},
            status="unavailable",
            provider="none",
            message=self.reason,
        )


class _Resnet50SentimentModel(nn.Module):
    """ResNet-50 encoder + 2-layer MLP classifier, matching the checkpoint_epoch_85 architecture.

    state_dict key prefix: encoder.* (ResNet-50)  +  classifier.* (MLP head)
    Head: Linear(2048→512) → ReLU → Dropout → Linear(512→num_classes)
    """

    def __init__(self, num_classes: int = 3):
        super().__init__()
        from torchvision.models import resnet50

        backbone = resnet50(weights=None)
        # Remove the original fc layer; we use our own classifier
        self.encoder = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
            backbone.avgpool,
            nn.Flatten(),
        )
        # Mirror the checkpoint's naming: encoder.conv1, encoder.bn1, encoder.layer1, ...
        # We need to re-expose the original named children for state_dict compatibility
        del self.encoder
        self.encoder = backbone
        self.encoder.fc = nn.Identity()  # disable built-in fc

        self.classifier = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.classifier(features)


class _FrameEncoderTemporalPool(nn.Module):
    def __init__(self, encoder_name: str, num_classes: int, pretrained: bool = False) -> None:
        super().__init__()
        import timm

        self.encoder = timm.create_model(encoder_name, pretrained=pretrained, num_classes=0)
        if not hasattr(self.encoder, "num_features"):
            raise ValueError(f"Encoder '{encoder_name}' does not expose num_features.")

        self.classifier = nn.Linear(self.encoder.num_features, num_classes)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        # video: [B, T, C, H, W]
        b, t, c, h, w = video.shape
        x = video.view(b * t, c, h, w)
        feats = self.encoder(x)
        feats = feats.view(b, t, -1).mean(1)
        logits = self.classifier(feats)
        return logits


class Resnet50SentimentMicroAnalyzer(MicroAnalyzerContract):
    """Micro analyzer for a ResNet-50 model trained on 3-class sentiment
    (positive / negative / neutral) using checkpoint_epoch_85 format.

    The checkpoint is expected to have keys:
        model_state_dict  — the state dict
        epoch             — training epoch
    """

    def __init__(
        self,
        model_path: str,
        labels: list[str],
        expected_sha256: str | None = None,
        allow_unsafe_pickle: bool = False,
        input_size: int = 224,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        max_frames: int = 24,
    ):
        self.model_path = Path(model_path)
        self.labels = labels
        self.input_size = input_size
        self.expected_sha256 = expected_sha256
        self.allow_unsafe_pickle = allow_unsafe_pickle
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.max_frames = max_frames

        self._ready = False
        self._error: str | None = None
        self._torch = None
        self._model = None

        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from torchvision.models import resnet50

            if not self.model_path.exists():
                self._error = f"Model file not found: {self.model_path}"
                return

            _verify_checkpoint_hash(self.model_path, self.expected_sha256)
            checkpoint = _load_checkpoint_securely(self.model_path, self.allow_unsafe_pickle)

            if not isinstance(checkpoint, dict):
                self._error = "Unsupported checkpoint format. Expected dict with model_state_dict"
                return

            # Support both key conventions
            state_dict = checkpoint.get("model_state_dict",
                         checkpoint.get("state_dict", checkpoint))

            model = _Resnet50SentimentModel(num_classes=len(self.labels))

            # Try loading; if classifier shape mismatches, drop classifier keys
            try:
                model.load_state_dict(state_dict, strict=True)
            except RuntimeError:
                # Classifier head size mismatch — load backbone, skip classifier
                filtered = {k: v for k, v in state_dict.items()
                            if not k.startswith("classifier.")}
                model.load_state_dict(filtered, strict=False)

            model.eval()
            self._torch = torch
            self._model = model
            self._ready = True
        except Exception as exc:
            self._error = str(exc)

    def _to_tensor(self, image_bgr: np.ndarray):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        chw = np.transpose(normalized, (2, 0, 1))
        return chw

    def analyze_frames(self, frame_paths: list[Path]) -> ModelPrediction:
        if not self._ready or self._model is None or self._torch is None:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="resnet50_sentiment",
                message=self._error or "Model not ready",
            )

        if not frame_paths:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="resnet50_sentiment",
                message="No frames available for micro analysis",
            )

        selected = frame_paths
        selected_indices = list(range(len(frame_paths)))
        if len(selected) > self.max_frames:
            step = max(len(selected) // self.max_frames, 1)
            selected_indices = list(range(0, len(frame_paths), step))[: self.max_frames]
            selected = [frame_paths[i] for i in selected_indices]

        batch_np = []
        valid_indices: list[int] = []
        for orig_idx, frame_path in zip(selected_indices, selected):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            batch_np.append(self._to_tensor(frame))
            valid_indices.append(orig_idx)

        if not batch_np:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="resnet50_sentiment",
                message="Failed to decode sampled frames",
            )

        torch = self._torch
        batch = torch.tensor(np.stack(batch_np), dtype=torch.float32)

        with torch.no_grad():
            logits = self._model(batch)
            probs = torch.softmax(logits, dim=1)
            avg_probs = probs.mean(dim=0).cpu().numpy()

        # ---- Store per-frame predictions for pipeline to use ----
        self._per_frame_data = {}
        for i, orig_idx in enumerate(valid_indices):
            frame_probs = probs[i].cpu().numpy()
            best = int(np.argmax(frame_probs))
            self._per_frame_data[orig_idx] = {
                "label": self.labels[best],
                "confidence": round(float(frame_probs[best] * 100.0), 3),
                "scores": {
                    label: round(float(frame_probs[j] * 100.0), 3)
                    for j, label in enumerate(self.labels)
                },
            }

        scores = {label: round(float(avg_probs[idx] * 100.0), 3) for idx, label in enumerate(self.labels)}
        best_idx = int(np.argmax(avg_probs))
        best_label = self.labels[best_idx]

        return ModelPrediction(
            label=best_label,
            confidence=round(float(avg_probs[best_idx] * 100.0), 3),
            scores=scores,
            status="ok",
            provider="resnet50_sentiment",
            message=f"Used {len(batch_np)} sampled frames",
        )


class StudentResnetMicroAnalyzer(MicroAnalyzerContract):
    def __init__(
        self,
        model_path: str,
        labels: list[str],
        expected_sha256: str | None = None,
        allow_unsafe_pickle: bool = False,
        input_size: int = 224,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        max_frames: int = 24,
        provider_name: str = "student_resnet18",
    ):
        self.model_path = Path(model_path)
        self.labels = labels
        self.input_size = input_size
        self.expected_sha256 = expected_sha256
        self.allow_unsafe_pickle = allow_unsafe_pickle
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.max_frames = max_frames
        self.provider_name = provider_name

        self._ready = False
        self._error: str | None = None
        self._torch = None
        self._model = None
        self._per_frame_data: dict = {}

        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from torchvision.models import resnet18

            if not self.model_path.exists():
                self._error = f"Model file not found: {self.model_path}"
                return

            _verify_checkpoint_hash(self.model_path, self.expected_sha256)
            checkpoint = _load_checkpoint_securely(self.model_path, self.allow_unsafe_pickle)
            if not isinstance(checkpoint, dict):
                self._error = "Unsupported checkpoint format. Expected state_dict dictionary"
                return

            state_dict = checkpoint.get("state_dict", checkpoint)

            model = resnet18(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, len(self.labels))
            model.load_state_dict(state_dict, strict=False)
            model.eval()

            self._torch = torch
            self._model = model
            self._ready = True
        except Exception as exc:
            self._error = str(exc)

    def _to_tensor(self, image_bgr: np.ndarray):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        chw = np.transpose(normalized, (2, 0, 1))
        return chw

    def analyze_frames(self, frame_paths: list[Path]) -> ModelPrediction:
        if not self._ready or self._model is None or self._torch is None:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider=self.provider_name,
                message=self._error or "Model not ready",
            )

        if not frame_paths:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider=self.provider_name,
                message="No frames available for micro analysis",
            )

        selected = frame_paths
        selected_indices = list(range(len(frame_paths)))
        if len(selected) > self.max_frames:
            step = max(len(selected) // self.max_frames, 1)
            selected_indices = list(range(0, len(frame_paths), step))[: self.max_frames]
            selected = [frame_paths[i] for i in selected_indices]

        batch_np = []
        valid_indices: list[int] = []
        for orig_idx, frame_path in zip(selected_indices, selected):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            batch_np.append(self._to_tensor(frame))
            valid_indices.append(orig_idx)

        if not batch_np:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider=self.provider_name,
                message="Failed to decode sampled frames",
            )

        torch = self._torch
        batch = torch.tensor(np.stack(batch_np), dtype=torch.float32)

        with torch.no_grad():
            logits = self._model(batch)
            probs = torch.softmax(logits, dim=1)
            avg_probs = probs.mean(dim=0).cpu().numpy()

        # ---- Store per-frame predictions for pipeline to use ----
        self._per_frame_data = {}
        for i, orig_idx in enumerate(valid_indices):
            frame_probs = probs[i].cpu().numpy()
            best = int(np.argmax(frame_probs))
            self._per_frame_data[orig_idx] = {
                "label": self.labels[best],
                "confidence": round(float(frame_probs[best] * 100.0), 3),
                "scores": {
                    label: round(float(frame_probs[j] * 100.0), 3)
                    for j, label in enumerate(self.labels)
                },
            }

        scores = {label: round(float(avg_probs[idx] * 100.0), 3) for idx, label in enumerate(self.labels)}
        best_idx = int(np.argmax(avg_probs))
        best_label = self.labels[best_idx]

        return ModelPrediction(
            label=best_label,
            confidence=round(float(avg_probs[best_idx] * 100.0), 3),
            scores=scores,
            status="ok",
            provider=self.provider_name,
            message=f"Used {len(batch_np)} sampled frames",
        )


class StudentMobileNetV3MicroAnalyzer(MicroAnalyzerContract):
    def __init__(
        self,
        model_path: str,
        labels: list[str],
        expected_sha256: str | None = None,
        allow_unsafe_pickle: bool = False,
        input_size: int = 224,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        max_frames: int = 24,
        encoder_name: str = "mobilenetv3_small_100",
        provider_name: str = "student_mobilenetv3",
    ):
        self.model_path = Path(model_path)
        self.labels = labels
        self.input_size = input_size
        self.expected_sha256 = expected_sha256
        self.allow_unsafe_pickle = allow_unsafe_pickle
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.max_frames = max_frames
        self.encoder_name = encoder_name
        self.provider_name = provider_name

        self._ready = False
        self._error: str | None = None
        self._torch = None
        self._model = None
        self._per_frame_data: dict = {}

        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch

            if not self.model_path.exists():
                self._error = f"Model file not found: {self.model_path}"
                return

            _verify_checkpoint_hash(self.model_path, self.expected_sha256)
            checkpoint = _load_checkpoint_securely(self.model_path, self.allow_unsafe_pickle)
            if not isinstance(checkpoint, dict):
                self._error = "Unsupported checkpoint format. Expected dict with model state"
                return

            state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
            if not isinstance(state_dict, dict):
                self._error = "Unsupported checkpoint format. Missing model state dict"
                return

            model = _FrameEncoderTemporalPool(self.encoder_name, num_classes=len(self.labels), pretrained=False)
            model.load_state_dict(state_dict, strict=True)
            model.eval()

            self._torch = torch
            self._model = model
            self._ready = True
        except Exception as exc:
            self._error = str(exc)

    def _to_tensor(self, image_bgr: np.ndarray):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        chw = np.transpose(normalized, (2, 0, 1))
        return chw

    def analyze_frames(self, frame_paths: list[Path]) -> ModelPrediction:
        if not self._ready or self._model is None or self._torch is None:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider=self.provider_name,
                message=self._error or "Model not ready",
            )

        if not frame_paths:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider=self.provider_name,
                message="No frames available for micro analysis",
            )

        selected = frame_paths
        selected_indices = list(range(len(frame_paths)))
        if len(selected) > self.max_frames:
            step = max(len(selected) // self.max_frames, 1)
            selected_indices = list(range(0, len(frame_paths), step))[: self.max_frames]
            selected = [frame_paths[i] for i in selected_indices]

        batch_np = []
        valid_indices: list[int] = []
        for orig_idx, frame_path in zip(selected_indices, selected):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            batch_np.append(self._to_tensor(frame))
            valid_indices.append(orig_idx)

        if not batch_np:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider=self.provider_name,
                message="Failed to decode sampled frames",
            )

        torch = self._torch
        # Overall prediction: treat all frames as a single video
        video = torch.tensor(np.stack(batch_np), dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            logits = self._model(video)
            probs = torch.softmax(logits, dim=1)
            avg_probs = probs.squeeze(0).cpu().numpy()

        # Per-frame predictions (T=1) for neutral overrides
        self._per_frame_data = {}
        with torch.no_grad():
            for i, orig_idx in enumerate(valid_indices):
                frame_tensor = torch.tensor(batch_np[i], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                frame_logits = self._model(frame_tensor)
                frame_probs = torch.softmax(frame_logits, dim=1).squeeze(0).cpu().numpy()
                best = int(np.argmax(frame_probs))
                self._per_frame_data[orig_idx] = {
                    "label": self.labels[best],
                    "confidence": round(float(frame_probs[best] * 100.0), 3),
                    "scores": {
                        label: round(float(frame_probs[j] * 100.0), 3)
                        for j, label in enumerate(self.labels)
                    },
                }

        scores = {label: round(float(avg_probs[idx] * 100.0), 3) for idx, label in enumerate(self.labels)}
        best_idx = int(np.argmax(avg_probs))
        best_label = self.labels[best_idx]

        return ModelPrediction(
            label=best_label,
            confidence=round(float(avg_probs[best_idx] * 100.0), 3),
            scores=scores,
            status="ok",
            provider=self.provider_name,
            message=f"Used {len(batch_np)} sampled frames",
        )


class _MerCnnModel(nn.Module):
    def __init__(self, num_classes: int, input_size: int = 48):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )

    def forward(self, xb):
        xb = self.features(xb)
        return self.classifier(xb)


class MerCnnMicroAnalyzer(MicroAnalyzerContract):
    def __init__(
        self,
        model_path: str,
        labels: list[str],
        expected_sha256: str | None = None,
        allow_unsafe_pickle: bool = False,
        input_size: int = 48,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        max_frames: int = 36,
    ):
        self.model_path = Path(model_path)
        self.labels = labels
        self.input_size = input_size
        self.expected_sha256 = expected_sha256
        self.allow_unsafe_pickle = allow_unsafe_pickle
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.max_frames = max_frames

        self._ready = False
        self._error: str | None = None
        self._torch = None
        self._model = None
        self._per_frame_data: dict = {}

        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch

            if not self.model_path.exists():
                self._error = f"Model file not found: {self.model_path}"
                return

            _verify_checkpoint_hash(self.model_path, self.expected_sha256)
            checkpoint = _load_checkpoint_securely(self.model_path, self.allow_unsafe_pickle)
            if not isinstance(checkpoint, dict):
                self._error = "Unsupported checkpoint format. Expected state_dict dictionary"
                return

            state_dict = checkpoint.get("state_dict", checkpoint)
            model = _MerCnnModel(num_classes=len(self.labels), input_size=self.input_size)
            model.load_state_dict(state_dict, strict=False)
            model.eval()

            self._torch = torch
            self._model = model
            self._ready = True
        except Exception as exc:
            self._error = str(exc)

    def _to_tensor(self, image_bgr: np.ndarray):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        chw = np.transpose(normalized, (2, 0, 1))
        return chw

    def analyze_frames(self, frame_paths: list[Path]) -> ModelPrediction:
        if not self._ready or self._model is None or self._torch is None:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="mercnn",
                message=self._error or "Model not ready",
            )

        if not frame_paths:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="mercnn",
                message="No frames available for micro analysis",
            )

        selected = frame_paths
        selected_indices = list(range(len(frame_paths)))
        if len(selected) > self.max_frames:
            step = max(len(selected) // self.max_frames, 1)
            selected_indices = list(range(0, len(frame_paths), step))[: self.max_frames]
            selected = [frame_paths[i] for i in selected_indices]

        batch_np = []
        valid_indices: list[int] = []
        for orig_idx, frame_path in zip(selected_indices, selected):
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            batch_np.append(self._to_tensor(frame))
            valid_indices.append(orig_idx)

        if not batch_np:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="mercnn",
                message="Failed to decode sampled frames",
            )

        torch = self._torch
        batch = torch.tensor(np.stack(batch_np), dtype=torch.float32)

        with torch.no_grad():
            logits = self._model(batch)
            probs = torch.softmax(logits, dim=1)
            avg_probs = probs.mean(dim=0).cpu().numpy()

        # ---- Store per-frame predictions for pipeline to use ----
        self._per_frame_data = {}
        for i, orig_idx in enumerate(valid_indices):
            frame_probs = probs[i].cpu().numpy()
            best = int(np.argmax(frame_probs))
            self._per_frame_data[orig_idx] = {
                "label": self.labels[best],
                "confidence": round(float(frame_probs[best] * 100.0), 3),
                "scores": {
                    label: round(float(frame_probs[j] * 100.0), 3)
                    for j, label in enumerate(self.labels)
                },
            }

        scores = {label: round(float(avg_probs[idx] * 100.0), 3) for idx, label in enumerate(self.labels)}
        best_idx = int(np.argmax(avg_probs))
        best_label = self.labels[best_idx]

        return ModelPrediction(
            label=best_label,
            confidence=round(float(avg_probs[best_idx] * 100.0), 3),
            scores=scores,
            status="ok",
            provider="mercnn",
            message=f"Used {len(batch_np)} sampled frames",
        )


class HstaMicroAnalyzer(MicroAnalyzerContract):
    def __init__(
        self,
        model_path: str,
        labels: list[str],
        repo_path: str,
        expected_sha256: str | None = None,
        allow_unsafe_pickle: bool = False,
        model_name: str = "cross_uni_hsta_base_224",
        input_size: int = 224,
        num_frames: int = 6,
        model_header_mode: int = 2,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        max_frames: int = 24,
    ):
        self.model_path = Path(model_path)
        self.labels = labels
        self.repo_path = Path(repo_path)
        self.expected_sha256 = expected_sha256
        self.allow_unsafe_pickle = allow_unsafe_pickle
        self.model_name = model_name
        self.input_size = input_size
        self.num_frames = num_frames
        self.model_header_mode = model_header_mode
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.max_frames = max_frames

        self._ready = False
        self._error: str | None = None
        self._torch = None
        self._model = None

        self._load_model()

    def _extract_state_dict(self, checkpoint: dict) -> dict:
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return checkpoint["state_dict"]
        if "model" in checkpoint and isinstance(checkpoint["model"], dict):
            return checkpoint["model"]
        if "module" in checkpoint and isinstance(checkpoint["module"], dict):
            return checkpoint["module"]
        return checkpoint

    def _load_model(self) -> None:
        try:
            import torch

            # Resolve repo_path: if empty/missing, fall back to the bundled hsta_repo
            repo = self.repo_path
            if not repo or not repo.exists() or not repo.is_dir():
                bundled = Path(__file__).resolve().parents[3] / "models" / "hsta_repo"
                if bundled.exists() and bundled.is_dir():
                    repo = bundled
                else:
                    self._error = (
                        f"HSTA repo path not found: {self.repo_path}  "
                        f"(bundled fallback also missing: {bundled})"
                    )
                    return

            if not self.model_path.exists():
                self._error = f"Model file not found: {self.model_path}"
                return

            _verify_checkpoint_hash(self.model_path, self.expected_sha256)

            if str(repo) not in sys.path:
                sys.path.insert(0, str(repo))

            import importlib

            importlib.import_module("_model_hsta")
            timm_models = importlib.import_module("timm.models")
            create_model = getattr(timm_models, "create_model")

            args = SimpleNamespace(
                model_header_mode=self.model_header_mode,
                debug_or_run="run",
                num_frames=self.num_frames,
            )

            model = create_model(
                self.model_name,
                pretrained=False,
                num_classes=len(self.labels),
                depth=[[1, 4, 0], [1, 4, 0], [1, 4, 0]],
                all_frames=(2, self.num_frames),
                args=args,
            )

            checkpoint = _load_checkpoint_securely(self.model_path, self.allow_unsafe_pickle)
            if not isinstance(checkpoint, dict):
                self._error = "Unsupported checkpoint format. Expected dictionary checkpoint"
                return

            state_dict = self._extract_state_dict(checkpoint)

            if "head.weight" in state_dict and state_dict["head.weight"].shape[0] != len(self.labels):
                state_dict.pop("head.weight", None)
                state_dict.pop("head.bias", None)

            model.load_state_dict(state_dict, strict=False)
            model.eval()

            self._torch = torch
            self._model = model
            self._ready = True
        except Exception as exc:
            self._error = str(exc)

    def _preprocess_frame(self, image_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        chw = np.transpose(normalized, (2, 0, 1))
        return chw

    def _build_video_tensor(self, frame_paths: list[Path]):
        target_len = max(self.num_frames + 2, 8)
        selected_paths = frame_paths
        if len(selected_paths) > self.max_frames:
            step = max(len(selected_paths) // self.max_frames, 1)
            selected_paths = selected_paths[::step][: self.max_frames]

        if len(selected_paths) >= target_len:
            idx = np.linspace(0, len(selected_paths) - 1, target_len, dtype=np.int32)
            selected_paths = [selected_paths[int(i)] for i in idx]

        frames_chw: list[np.ndarray] = []
        for path in selected_paths:
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            frames_chw.append(self._preprocess_frame(frame))

        if not frames_chw:
            return None

        while len(frames_chw) < target_len:
            frames_chw.append(frames_chw[-1])

        frames_chw = frames_chw[:target_len]
        tensor_cthw = np.stack(frames_chw, axis=1)
        return tensor_cthw

    def analyze_frames(self, frame_paths: list[Path]) -> ModelPrediction:
        if not self._ready or self._model is None or self._torch is None:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="hsta",
                message=self._error or "Model not ready",
            )

        if not frame_paths:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="hsta",
                message="No frames available for micro analysis",
            )

        video_cthw = self._build_video_tensor(frame_paths)
        if video_cthw is None:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="hsta",
                message="Failed to decode sampled frames",
            )

        torch = self._torch
        batch = torch.tensor(video_cthw[None, ...], dtype=torch.float32)

        with torch.no_grad():
            logits = self._model(batch)
            probs = torch.softmax(logits, dim=1)
            avg_probs = probs[0].cpu().numpy()

        scores = {label: round(float(avg_probs[idx] * 100.0), 3) for idx, label in enumerate(self.labels)}
        best_idx = int(np.argmax(avg_probs))
        best_label = self.labels[best_idx]

        return ModelPrediction(
            label=best_label,
            confidence=round(float(avg_probs[best_idx] * 100.0), 3),
            scores=scores,
            status="ok",
            provider="hsta",
            message=f"HSTA inference with {video_cthw.shape[1]} frames",
        )


class VitMicroAnalyzer(MicroAnalyzerContract):
    """Frame-level ViT emotion classifier using timm's pretrained ViT models.

    Each frame is processed independently through a Vision Transformer,
    and predictions are averaged across all sampled frames.
    """

    def __init__(
        self,
        model_path: str,
        labels: list[str],
        expected_sha256: str | None = None,
        allow_unsafe_pickle: bool = False,
        vit_model_name: str = "vit_base_patch16_224",
        input_size: int = 224,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        max_frames: int = 24,
    ):
        self.model_path = Path(model_path)
        self.labels = labels
        self.expected_sha256 = expected_sha256
        self.allow_unsafe_pickle = allow_unsafe_pickle
        self.vit_model_name = vit_model_name
        self.input_size = input_size
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.max_frames = max_frames

        self._ready = False
        self._error: str | None = None
        self._torch = None
        self._model = None

        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            import timm

            if not self.model_path.exists():
                self._error = f"Model file not found: {self.model_path}"
                return

            _verify_checkpoint_hash(self.model_path, self.expected_sha256)

            # Build the ViT architecture via timm
            model = timm.create_model(
                self.vit_model_name,
                pretrained=False,
                num_classes=len(self.labels),
            )

            checkpoint = _load_checkpoint_securely(self.model_path, self.allow_unsafe_pickle)
            if not isinstance(checkpoint, dict):
                self._error = "Unsupported checkpoint format. Expected state_dict dictionary"
                return

            state_dict = checkpoint.get("state_dict", checkpoint)
            state_dict = checkpoint.get("model", state_dict)

            # Drop head weights if num_classes mismatch
            for key in ("head.weight", "head.bias"):
                if key in state_dict and state_dict[key].shape[0] != len(self.labels):
                    state_dict.pop(key, None)

            model.load_state_dict(state_dict, strict=False)
            model.eval()

            self._torch = torch
            self._model = model
            self._ready = True
        except Exception as exc:
            self._error = str(exc)

    def _to_tensor(self, image_bgr: np.ndarray):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        chw = np.transpose(normalized, (2, 0, 1))
        return chw

    def analyze_frames(self, frame_paths: list[Path]) -> ModelPrediction:
        if not self._ready or self._model is None or self._torch is None:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="vit",
                message=self._error or "Model not ready",
            )

        if not frame_paths:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="vit",
                message="No frames available for micro analysis",
            )

        selected = frame_paths
        if len(selected) > self.max_frames:
            step = max(len(selected) // self.max_frames, 1)
            selected = selected[::step][: self.max_frames]

        batch_np = []
        for frame_path in selected:
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            batch_np.append(self._to_tensor(frame))

        if not batch_np:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="vit",
                message="Failed to decode sampled frames",
            )

        torch = self._torch
        batch = torch.tensor(np.stack(batch_np), dtype=torch.float32)

        with torch.no_grad():
            logits = self._model(batch)
            probs = torch.softmax(logits, dim=1)
            avg_probs = probs.mean(dim=0).cpu().numpy()

        scores = {label: round(float(avg_probs[idx] * 100.0), 3) for idx, label in enumerate(self.labels)}
        best_idx = int(np.argmax(avg_probs))
        best_label = self.labels[best_idx]

        return ModelPrediction(
            label=best_label,
            confidence=round(float(avg_probs[best_idx] * 100.0), 3),
            scores=scores,
            status="ok",
            provider="vit",
            message=f"ViT ({self.vit_model_name}) used {len(batch_np)} sampled frames",
        )


class MicronBertMicroAnalyzer(MicroAnalyzerContract):
    """Micro analyzer using Micron-BERT (CVPR 2023) two-frame architecture.

    Micron-BERT compares pairs of frames (onset vs apex) through cross-attention
    to detect micro-expression differences.  During inference in the pipeline,
    the first frame is used as the onset (neutral baseline) and each subsequent
    frame is compared against it.

    Expected checkpoint keys (produced by ``train_micron_bert_colab.py``):
        model_state_dict — full MicronBERTClassifier state dict
        labels           — list[str] of class names
        embed_dim, num_classes, img_size, patch_size, depth, num_heads
    """

    def __init__(
        self,
        model_path: str,
        labels: list[str],
        expected_sha256: str | None = None,
        allow_unsafe_pickle: bool = False,
        input_size: int = 224,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        max_frames: int = 24,
    ):
        self.model_path = Path(model_path)
        self.labels = labels
        self.input_size = input_size
        self.expected_sha256 = expected_sha256
        self.allow_unsafe_pickle = allow_unsafe_pickle
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.max_frames = max_frames

        self._ready = False
        self._error: str | None = None
        self._torch = None
        self._model = None
        self._per_frame_data: dict = {}

        self._load_model()

    # ── model loading ──────────────────────────────────────────────────

    def _load_model(self) -> None:
        try:
            import torch

            # Allow the bundled architecture package to be imported
            models_dir = Path(__file__).resolve().parents[3] / "models"
            if str(models_dir) not in sys.path:
                sys.path.insert(0, str(models_dir))

            from micron_bert.architecture import build_micron_bert_classifier

            if not self.model_path.exists():
                self._error = f"Model file not found: {self.model_path}"
                return

            _verify_checkpoint_hash(self.model_path, self.expected_sha256)
            checkpoint = _load_checkpoint_securely(
                self.model_path, self.allow_unsafe_pickle
            )

            if not isinstance(checkpoint, dict):
                self._error = (
                    "Unsupported checkpoint format.  "
                    "Expected dict with model_state_dict"
                )
                return

            # Read architecture config from checkpoint (fallback to defaults)
            ckpt_cfg = {
                "img_size": checkpoint.get("img_size", 224),
                "patch_size": checkpoint.get("patch_size", 8),
                "embed_dim": checkpoint.get("embed_dim", 512),
                "depth": checkpoint.get("depth", 4),
                "num_heads": checkpoint.get("num_heads", 4),
                "num_classes": checkpoint.get("num_classes", len(self.labels)),
            }

            model = build_micron_bert_classifier(**ckpt_cfg)

            state_dict = checkpoint.get(
                "model_state_dict",
                checkpoint.get("state_dict", checkpoint),
            )

            # Strip "module." prefix if trained with DataParallel
            cleaned: dict[str, torch.Tensor] = {}
            for k, v in state_dict.items():
                cleaned[k.replace("module.", "")] = v

            model.load_state_dict(cleaned, strict=False)
            model.eval()

            self._torch = torch
            self._model = model
            self._ready = True
        except Exception as exc:
            self._error = str(exc)

    # ── preprocessing ──────────────────────────────────────────────────

    def _to_tensor(self, image_bgr: np.ndarray):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb, (self.input_size, self.input_size),
            interpolation=cv2.INTER_AREA,
        )
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        chw = np.transpose(normalized, (2, 0, 1))
        return chw

    # ── inference ──────────────────────────────────────────────────────

    def analyze_frames(self, frame_paths: list[Path]) -> ModelPrediction:
        if not self._ready or self._model is None or self._torch is None:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="micron_bert",
                message=self._error or "Model not ready",
            )

        if not frame_paths or len(frame_paths) < 2:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="micron_bert",
                message="Micron-BERT needs ≥2 frames (onset + apex)",
            )

        # ── subsample ──────────────────────────────────────────────────
        selected_indices = list(range(len(frame_paths)))
        if len(selected_indices) > self.max_frames:
            step = max(len(selected_indices) // self.max_frames, 1)
            selected_indices = list(range(0, len(frame_paths), step))[: self.max_frames]
            # Always include frame 0 as onset
            if 0 not in selected_indices:
                selected_indices = [0] + selected_indices

        # ── load frames ────────────────────────────────────────────────
        loaded: dict[int, np.ndarray] = {}
        for idx in selected_indices:
            frame = cv2.imread(str(frame_paths[idx]))
            if frame is not None:
                loaded[idx] = self._to_tensor(frame)

        if len(loaded) < 2:
            return ModelPrediction(
                label="unknown",
                confidence=0.0,
                scores={},
                status="unavailable",
                provider="micron_bert",
                message="Failed to decode enough frames",
            )

        torch = self._torch

        # Use first available frame as onset (neutral baseline)
        onset_idx = min(loaded.keys())
        onset_np = loaded[onset_idx]
        onset_tensor = torch.tensor(onset_np[None, ...], dtype=torch.float32)

        # Compare every other frame against the onset
        apex_indices = [i for i in sorted(loaded.keys()) if i != onset_idx]
        if not apex_indices:
            apex_indices = [onset_idx]  # degenerate single-frame case

        all_probs = []
        self._per_frame_data = {}

        with torch.no_grad():
            for a_idx in apex_indices:
                apex_np = loaded[a_idx]
                apex_tensor = torch.tensor(
                    apex_np[None, ...], dtype=torch.float32
                )
                logits = self._model(onset_tensor, apex_tensor)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                all_probs.append(probs)

                # Store per-frame prediction
                best = int(np.argmax(probs))
                self._per_frame_data[a_idx] = {
                    "label": self.labels[best],
                    "confidence": round(float(probs[best] * 100.0), 3),
                    "scores": {
                        lbl: round(float(probs[j] * 100.0), 3)
                        for j, lbl in enumerate(self.labels)
                    },
                }

        # Also tag onset frame with neutral / lowest-confidence prediction
        if all_probs:
            avg_onset = all_probs[0]  # Use first apex comparison for onset
            best_o = int(np.argmax(avg_onset))
            self._per_frame_data[onset_idx] = {
                "label": self.labels[best_o],
                "confidence": round(float(avg_onset[best_o] * 100.0), 3),
                "scores": {
                    lbl: round(float(avg_onset[j] * 100.0), 3)
                    for j, lbl in enumerate(self.labels)
                },
            }

        # ── aggregate across all frame pairs ───────────────────────────
        avg_probs = np.mean(all_probs, axis=0)
        scores = {
            label: round(float(avg_probs[idx] * 100.0), 3)
            for idx, label in enumerate(self.labels)
        }
        best_idx = int(np.argmax(avg_probs))
        best_label = self.labels[best_idx]

        return ModelPrediction(
            label=best_label,
            confidence=round(float(avg_probs[best_idx] * 100.0), 3),
            scores=scores,
            status="ok",
            provider="micron_bert",
            message=(
                f"Micron-BERT compared {len(apex_indices)} frames "
                f"against onset (frame {onset_idx})"
            ),
        )
