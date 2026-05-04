from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

_BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "Emotion Detection API"
    api_prefix: str = "/api/v1"

    upload_dir: Path = Path("/tmp/emotion/uploads")
    frames_dir: Path = Path("/tmp/emotion/frames")
    max_frames: int = 120
    frame_sampling_fps: float = 4.0

    deepface_local_path: str | None = None
    detector_backend: str = "opencv"
    enforce_detection: bool = False

    macro_provider: str = "deepface"
    macro_drop_sad: bool = False
    macro_neutral_weight_enabled: bool = False
    macro_neutral_weight: float = 0.7
    macro_sad_weight_enabled: bool = False
    macro_sad_weight: float = 1.0
    macro_show_all_labels: bool = False
    macro_labels: tuple[str, ...] = (
        "angry",
        "disgust",
        "fear",
        "happy",
        "neutral",
        "sad",
        "surprise",
    )
    micro_enabled: bool = True
    micro_provider: str = "student_mobilenetv3"
    micro_model_path: str = "d:/Code/FYP - Copy/output/stage_d_student_finetune/best.pt"
    micro_checkpoint_sha256: str = ""
    micro_allow_unsafe_pickle: bool = False
    micro_input_size: int = 224
    micro_hsta_repo_path: str = ""
    micro_hsta_model_name: str = "cross_uni_hsta_base_224"
    micro_hsta_num_frames: int = 6
    micro_hsta_header_mode: int = 2
    micro_vit_model_name: str = "vit_base_patch16_224"
    micro_labels: tuple[str, ...] = (
        "anger",
        "disgust",
        "fear",
        "happiness",
        "neutral",
        "sadness",
        "surprise",
    )
    micro_norm_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    micro_norm_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    micro_max_frames: int = 24
    micro_face_only_video: bool = True
    micro_face_only_webcam: bool = False
    micro_face_scale: float = 1.2

    conflict_strategy: str = "weighted"
    macro_weight: float = 0.6
    micro_weight: float = 0.4

    macro_sad_scale: float = 1.0
    micro_negative_scale: float = 0.50
    micro_positive_scale: float = 1.80
    micro_neutral_mode: str = "all"

    switch_streak: int = 3
    switch_window: int = 5
    switch_ratio: float = 0.6

    model_config = SettingsConfigDict(
        env_file=_BASE_DIR / ".env",
        env_file_encoding="utf-8",
    )


settings = Settings()